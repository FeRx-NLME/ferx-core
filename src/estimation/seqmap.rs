//! Sequential-MAP forecasting estimation (`method = seqmap`).
//!
//! The estimator behind [`EstimationMethod::SeqMap`](crate::types::EstimationMethod::SeqMap).
//! It replays each subject's data the way model-informed precision dosing uses it: the
//! observations are split into ordered groups ([`seqmap_groups`]), and group `k` is
//! scored on the forecast made from the MAP estimate `η̂_<k` fitted to groups `1…k−1`
//! alone (`η̂ = 0` for the first group, i.e. the a-priori prediction):
//!
//! `OFV = Σᵢ Σₖ Σ_{j∈k} [ ln Rᵢⱼ(yᵢⱼ) + (yᵢⱼ − fᵢⱼ(η̂ᵢ,<k))² / Rᵢⱼ(yᵢⱼ) ]`
//!
//! with the residual variance `R` evaluated at the **observation** `y` by default, so the
//! forecast cannot move its own yardstick ([`forecast_terms`] says why;
//! `seqmap_variance = forecast` scores at `R(f)` instead, and `midpoint`, `average` and `transform`
//! make the squared-error part symmetric in over- and under-prediction). The MAP fits themselves
//! use the usual `R(f)`. There is no `η` prior and no `log|H|` term: every
//! observation is scored out of sample, so an `Ω` too large over-fits the earlier groups
//! and forecasts worse, and one too small ignores them — the forecast error alone pins
//! the shrinkage. It does **not** pin `Ω` and `σ` separately; see the type's docs.
//! `seqmap_predictive_variance` adds each forecast's own variance `J·Σ_<k·Jᵀ` to `R`
//! ([`predictive_variance`]), which turns the `forecast` score into the chain-rule
//! factorisation of the marginal likelihood under linearization.
//!
//! The objective is not a likelihood and needs one MAP solve per (subject, DV group) per
//! evaluation, so it has its own derivative-free outer driver ([`run_seqmap`], NLopt
//! BOBYQA over the free packed coordinates) rather than going through
//! `optimize_population`, whose objective holds one EBE per subject and whose `auto`
//! optimizer would hand it the FOCE analytic gradient.

use std::borrow::Cow;

use ferx_model::internal::{CompiledModelInternal, EngineErrorInternal};
use ferx_model::types::same_instant;
use nalgebra::{DMatrix, DVector};
use rayon::prelude::*;

use crate::estimation::inner_optimizer::{
    ebe_h_matrix_of, find_ebe_for_stage, run_inner_loop_warm_seeded, InnerHessianSeed, PrevEtas,
};
use crate::estimation::outer_optimizer::{
    bobyqa_initial_step, final_inner_solve, gate_converged_on_objective, pop_nll_opts, OuterResult,
};
use crate::estimation::parameterization::{
    clamp_to_bounds, compute_mu_k, coordinate_kinds, coordinate_names, pack_params,
    pack_with_bounds, unpack_params, PackedCoordKind, PackedStart,
};
use crate::stats::likelihood::{
    conditional_obs_neg2ll_terms, iov_linearization, iov_occasion_groups, SUBJECT_SENTINEL_NLL,
};
use crate::stats::residual_error::MIN_VARIANCE;
use crate::types::{
    CompiledModel, FitOptions, ModelParameters, Population, SeqMapAssayError, SeqMapEstimate,
    SeqMapGroup, SeqMapResult, SeqMapVariance, Subject,
};

#[cfg(test)]
#[path = "seqmap_tests.rs"]
mod tests;

/// What a non-finite population objective is reported as to BOBYQA, so the trust region
/// steps away from it instead of NLopt aborting on a `NaN`.
const NONFINITE_OBJECTIVE: f64 = 1e20;

/// Relative tolerance under which two dose-interval keys (`obs_time − time_after_dose`)
/// name the same dose. The key is a difference of two floats, so two observations of
/// one interval can disagree in the last bits.
const DOSE_KEY_REL_TOL: f64 = 1e-9;

/// Split `subject`'s observations into the ordered groups SEQMAP forecasts one at a time.
///
/// Each group holds observation indices in ascending order; groups are ordered by their
/// earliest observation time (ties by index). Observations at one instant share a group
/// under every rule ([`same_instant`]): a sample cannot be forecast from its simultaneous
/// twin. `Err` names what is missing when a [`SeqMapGroup::Column`] is not in the data, and
/// refuses one whose value comes back after the column moved on: groups are keyed by
/// value, so the earlier group would grow a row from the later group's future.
pub(crate) fn seqmap_groups(
    subject: &Subject, rule: &SeqMapGroup,
) -> Result<Vec<Vec<usize>>, String> {
    let n = subject.obs_times.len();
    let mut order: Vec<usize> = (0..n).collect();
    order.sort_by(|&a, &b| subject.obs_times[a].total_cmp(&subject.obs_times[b]));
    let keys: Vec<f64> = match rule {
        SeqMapGroup::Obs => {
            // One key per instant: the running count of instants in time order.
            let mut keys = vec![0.0; n];
            let mut instant = 0.0;
            for (i, &j) in order.iter().enumerate() {
                if i > 0 && !same_instant(&subject.obs_times, order[i - 1], j) {
                    instant += 1.0;
                }
                keys[j] = instant;
            }
            keys
        }
        SeqMapGroup::Dose => {
            (0..n).map(|j| subject.obs_times[j] - subject.time_after_dose(j)).collect()
        }
        SeqMapGroup::Column(name) => (0..n)
            .map(|j| {
                subject
                    .obs_covariates
                    .get(j)
                    .and_then(|c| c.get(name))
                    .or_else(|| subject.covariates.get(name))
                    .copied()
                    .ok_or_else(|| {
                        format!(
                            "seqmap_group = {name}: subject {} has no `{name}` value on its \
                             observation at TIME {}",
                            subject.id, subject.obs_times[j]
                        )
                    })
            })
            .collect::<Result<_, _>>()?,
    };
    let same = |a: f64, b: f64| match rule {
        SeqMapGroup::Dose => (a - b).abs() <= DOSE_KEY_REL_TOL * a.abs().max(b.abs()).max(1.0),
        _ => a.to_bits() == b.to_bits(),
    };
    let mut groups: Vec<(f64, Vec<usize>)> = Vec::new();
    for j in order {
        let at = groups.iter().position(|(k, _)| same(*k, keys[j]));
        if let (SeqMapGroup::Column(name), Some(i)) = (rule, at) {
            if i + 1 != groups.len() {
                return Err(format!(
                    "seqmap_group = {name}: subject {} has `{name}` = {} again at TIME {} after \
                     the column moved to another value, so the earlier group would be \
                     forecast from a row recorded after a later group. Give each run of \
                     samples its own value, or use seqmap_group = dose or obs",
                    subject.id, keys[j], subject.obs_times[j]
                ));
            }
        }
        match at {
            Some(i) => groups[i].1.push(j),
            None => groups.push((keys[j], vec![j])),
        }
    }
    Ok(groups
        .into_iter()
        .map(|(_, mut g)| {
            g.sort_unstable();
            g
        })
        .collect())
}

/// `subject` with only the observations at `keep` (ascending indices). Every
/// per-observation `Vec` is sliced by the same indices — an optional one stays empty
/// when it was empty — and doses, pk-only records and resets are kept, so the MAP fit
/// on the copy sees the full dosing history up to and past its last sample.
pub(crate) fn subject_with_obs(subject: &Subject, keep: &[usize]) -> Subject {
    fn take<T: Clone>(v: &[T], keep: &[usize]) -> Vec<T> {
        if v.is_empty() {
            Vec::new()
        } else {
            keep.iter().map(|&j| v[j].clone()).collect()
        }
    }
    Subject {
        obs_times: take(&subject.obs_times, keep),
        obs_raw_times: take(&subject.obs_raw_times, keep),
        observations: take(&subject.observations, keep),
        obs_cmts: take(&subject.obs_cmts, keep),
        obs_rows: take(&subject.obs_rows, keep),
        obs_covariates: take(&subject.obs_covariates, keep),
        cens: take(&subject.cens, keep),
        occasions: take(&subject.occasions, keep),
        obs_l2: take(&subject.obs_l2, keep),
        obs_rgroup: take(&subject.obs_rgroup, keep),
        fremtype: take(&subject.fremtype, keep),
        ..subject.clone()
    }
}

/// `subject` with every time-varying covariate snapshot recorded after `t_cut` replaced
/// by the snapshot in force at `t_cut` (the latest record at or before it), so a
/// forecast made at `t_cut` cannot see covariate values a clinician would not yet have
/// had. A subject with no time-varying covariates is returned unchanged.
pub(crate) fn censor_covariates_after(subject: &Subject, t_cut: f64) -> Subject {
    // The snapshot in force at `t_cut`: the latest record at or before it. On a tie
    // `max_by` keeps the last candidate, so an observation beats a co-timed dose — both
    // carry the LOCF state at that row.
    let state = subject
        .doses
        .iter()
        .map(|d| d.time)
        .zip(&subject.dose_covariates)
        .chain(subject.obs_times.iter().copied().zip(&subject.obs_covariates))
        .chain(subject.pk_only_times.iter().copied().zip(&subject.pk_only_covariates))
        .chain(subject.reset_times.iter().copied().zip(&subject.reset_covariates))
        .filter(|(t, _)| *t <= t_cut)
        .max_by(|a, b| a.0.total_cmp(&b.0))
        .map_or_else(|| subject.covariates.clone(), |(_, c)| c.clone());

    fn censor(
        times: impl Iterator<Item = f64>, maps: &mut [Covariates], t_cut: f64, state: &Covariates,
    ) {
        for (t, m) in times.zip(maps.iter_mut()) {
            if t > t_cut {
                m.clone_from(state);
            }
        }
    }
    let mut out = subject.clone();
    censor(subject.doses.iter().map(|d| d.time), &mut out.dose_covariates, t_cut, &state);
    censor(subject.obs_times.iter().copied(), &mut out.obs_covariates, t_cut, &state);
    censor(subject.pk_only_times.iter().copied(), &mut out.pk_only_covariates, t_cut, &state);
    censor(subject.reset_times.iter().copied(), &mut out.reset_covariates, t_cut, &state);
    out
}

type Covariates = std::collections::HashMap<String, f64>;

/// One subject's SEQMAP evaluation: its objective contribution and, per observation,
/// the forecast it was scored on.
#[derive(Debug, Clone)]
pub(crate) struct SubjectEval {
    /// `Σ` of the scored rows' `ln R + (y − f)²/R`, or `SUBJECT_SENTINEL_NLL` when any row
    /// could not be scored.
    pub(crate) ofv: f64,
    /// Per observation: the forecast `f(η̂_<k)` of its group.
    pub(crate) forecast: Vec<f64>,
    /// Per observation: its `ln R + (y − f)²/R` term.
    pub(crate) terms: Vec<f64>,
    /// Per group: the `η̂_<k` it was forecast from (zeros for the first group).
    pub(crate) etas: Vec<DVector<f64>>,
    /// MAP solves that did not report convergence.
    pub(crate) unconverged: u32,
}

/// The time of the latest observation in `groups`, or `None` for no observations.
fn last_time(subject: &Subject, groups: &[Vec<usize>]) -> Option<f64> {
    groups.iter().flatten().map(|&j| subject.obs_times[j]).max_by(f64::total_cmp)
}

/// The earliest record (dose, observation, pk-only or reset) of `subject` — the cut-off
/// of the a-priori forecast, before any sample exists.
fn first_record_time(subject: &Subject) -> f64 {
    subject
        .doses
        .iter()
        .map(|d| d.time)
        .chain(subject.obs_times.iter().copied())
        .chain(subject.pk_only_times.iter().copied())
        .chain(subject.reset_times.iter().copied())
        .min_by(f64::total_cmp)
        .unwrap_or(0.0)
}

/// Each observation's SEQMAP score against forecast `ipreds`, by [`SeqMapVariance`]:
///
/// - `Observation` (default): `ln R(y) + (y − f)²/R(y)`;
/// - `Forecast`: `ln R(f) + (y − f)²/R(f)`, the FOCEI convention;
/// - `Midpoint`: `ln R(y) + (y − f)²/R((y + f)/2)`;
/// - `Average`: `ln R(y) + (y − f)²/[(R(y) + R(f))/2]`;
/// - `Transform`: `ln R(y) + d²`, `d = ∫_f^y dx/√R(x)` ([`transform_distance`]).
///
/// Scoring at `R(f)` lets the forecast move its own yardstick: under a proportional or
/// combined error, over-predicting a sample that will be missed anyway inflates `R(f)`
/// and shrinks the penalty, so an optimizer can lower the objective by biasing forecasts
/// upward (measured on the infliximab TDM data: bias +56% against FOCEI's +37% at a
/// better objective). `R(y)` is fixed by the data, but it is lopsided the other way: in
/// ratio terms its penalty is `(1 − f/y)²/σ_p²`, which a forecast far *below* the
/// observation can never push past `1/σ_p²` — under-predicting peaks is cheap (−46% bias
/// at ≥ 30 mg/L on held-out infliximab patients). `Midpoint`, `Average` and `Transform` cost a miss
/// by a factor `r` the same in either direction. All but `Forecast` keep the log term at
/// `ln R(y)`, which depends on σ alone, so the forecast cannot move it either; for
/// `Transform` it is the Jacobian of the transform, making the score the `−2 ln L` of a
/// transform-both-sides model.
///
/// With an `assay` error ([`FitOptions::seqmap_assay_error`]) every `R` above is the fixed
/// `(prop·x)² + add²` instead of the model's, so the estimated `σ` only weights the MAP
/// fits. Otherwise every `R` is read off the FOCEI per-row scorer itself (`conditional_obs_neg2ll_terms`,
/// via [`r_at`]), so the per-compartment error models, `iiv_on_ruv` scale and custom
/// residual magnitudes are resolved by the one implementation, not a copy. At `R(f)` that
/// scorer *is* the score, returned as is. A row it rejects is `NaN`.
///
/// With `predictive` (per row, the forecast's own variance `J·Σ_<k·Jᵀ` from
/// [`predictive_variance`]) every `R(x)` above — log term and squared-error scale alike —
/// becomes `R(x) + predictive`, so `Forecast` scores the linearized posterior-predictive
/// density `N(f, R(f) + J·Σ·Jᵀ)` ([`FitOptions::seqmap_predictive_variance`]).
#[allow(clippy::too_many_arguments)]
pub(crate) fn forecast_terms(
    model: &CompiledModel, subject: &Subject, theta: &[f64], ipreds: &[f64], eta: &[f64],
    sigma: &[f64], residual_cov: crate::stats::residual_error::ResidualCov<'_>,
    variance_at: SeqMapVariance, assay: Option<SeqMapAssayError>, predictive: Option<&[f64]>,
) -> Vec<f64> {
    if variance_at == SeqMapVariance::Forecast && assay.is_none() && predictive.is_none() {
        return conditional_obs_neg2ll_terms(
            model,
            subject,
            theta,
            ipreds,
            eta,
            sigma,
            residual_cov,
        );
    }
    let n = subject.observations.len();
    if ipreds.len() != n || predictive.is_some_and(|p| p.len() != n) {
        return vec![f64::NAN; n];
    }
    // `R(x)` per row: the assay error's or the model's own, plus the forecast's predictive
    // variance when one is given.
    let r = |at: &[f64]| -> Vec<f64> {
        let base = row_variance(model, subject, theta, at, eta, sigma, residual_cov, assay);
        match predictive {
            None => base,
            Some(p) => base.iter().zip(p).map(|(b, v)| b + v).collect(),
        }
    };
    let (ys, fs) = (subject.observations.as_slice(), ipreds);
    let over = |scale: &[f64]| -> Vec<f64> {
        (0..n).map(|j| (ys[j] - fs[j]) * (ys[j] - fs[j]) / scale[j]).collect()
    };
    // The log term: at the forecast under `Forecast`, at the observation otherwise.
    let r_log = r(if variance_at == SeqMapVariance::Forecast { fs } else { ys });
    let mid: Vec<f64> = (0..n).map(|j| 0.5 * (ys[j] + fs[j])).collect();
    let sq: Vec<f64> = match variance_at {
        SeqMapVariance::Observation | SeqMapVariance::Forecast => over(&r_log),
        SeqMapVariance::Midpoint => over(&r(&mid)),
        SeqMapVariance::Average => {
            let r_f = r(fs);
            over(&(0..n).map(|j| 0.5 * (r_log[j] + r_f[j])).collect::<Vec<_>>())
        }
        SeqMapVariance::Transform => {
            // `R` is `A + B·x²` on every row (additive, proportional or combined, times
            // per-row factors that do not depend on `x`), so two evaluations at a scale
            // of the row's own magnitude recover `A` and `B`, and a third — at the
            // midpoint — checks the shape instead of assuming it.
            let scale: Vec<f64> = (0..n).map(|j| ys[j].abs().max(fs[j].abs())).collect();
            let twice: Vec<f64> = scale.iter().map(|s| 2.0 * s).collect();
            let (r1, r2, rm) = (r(&scale), r(&twice), r(&mid));
            (0..n)
                .map(|j| transform_distance(ys[j], fs[j], scale[j], r1[j], r2[j], rm[j]).powi(2))
                .collect()
        }
    };
    r_log.iter().zip(sq).map(|(r, q)| r.ln() + q).collect()
}

/// `R(x)` per row at the points `at`: the fixed assay error's when one is given, else the
/// model's own ([`r_at`]).
#[allow(clippy::too_many_arguments)]
fn row_variance(
    model: &CompiledModel, subject: &Subject, theta: &[f64], at: &[f64], eta: &[f64],
    sigma: &[f64], residual_cov: crate::stats::residual_error::ResidualCov<'_>,
    assay: Option<SeqMapAssayError>,
) -> Vec<f64> {
    match assay {
        Some(a) => at.iter().map(|&x| a.variance(x)).collect(),
        None => r_at(model, subject, theta, at, eta, sigma, residual_cov),
    }
}

/// `R(x)` per row, with `x` the per-row point `at`, from the FOCEI per-row scorer: on a
/// copy of `subject` whose observations *are* `at`, scored at the prediction `at`, the
/// residual is exactly zero and the term is `ln R` alone. A row the scorer rejects is `NaN`.
fn r_at(
    model: &CompiledModel, subject: &Subject, theta: &[f64], at: &[f64], eta: &[f64],
    sigma: &[f64], residual_cov: crate::stats::residual_error::ResidualCov<'_>,
) -> Vec<f64> {
    let subj: Cow<'_, Subject> = if at == subject.observations.as_slice() {
        Cow::Borrowed(subject)
    } else {
        let mut s = subject.clone();
        s.observations = at.to_vec();
        Cow::Owned(s)
    };
    conditional_obs_neg2ll_terms(model, &subj, theta, at, eta, sigma, residual_cov)
        .into_iter()
        .map(f64::exp)
        .collect()
}

/// Relative tolerance on the midpoint check of [`transform_distance`]'s `R = A + B·x²`
/// reconstruction. The reconstruction is exact algebra on three variances that carry
/// float rounding only, so anything past rounding means `R` has another shape.
const TRANSFORM_SHAPE_REL_TOL: f64 = 1e-8;

/// `∫_f^y dx / √R(x)` for a row whose variance is `R(x) = A + B·x²`, recovered from
/// `r1 = R(s)` and `r2 = R(2s)` (`s = max(|y|, |f|)`), and checked against `rm = R((y+f)/2)`.
///
/// - `B = 0` (additive): `(y − f)/√A`.
/// - `A = 0` (proportional): `(ln y − ln f)/√B` — infinite (so `NaN`-scored) when the
///   forecast or the observation is not positive, as the proportional `R(f)` already is.
/// - otherwise: `[asinh(y·√(B/A)) − asinh(f·√(B/A))]/√B`.
///
/// `NaN` when any variance is unusable or the three disagree with the quadratic shape.
pub(crate) fn transform_distance(y: f64, f: f64, s: f64, r1: f64, r2: f64, rm: f64) -> f64 {
    if y == f {
        return 0.0;
    }
    if !(r1.is_finite() && r2.is_finite() && rm.is_finite() && s > 0.0) {
        return f64::NAN;
    }
    let mut b = (r2 - r1) / (3.0 * s * s);
    let mut a = r1 - b * s * s;
    // Rounding can leave a structurally-zero coefficient a few ULPs either side of 0.
    let noise = 1e-12 * r2.abs();
    if (b * s * s).abs() <= noise {
        b = 0.0;
    }
    if a.abs() <= noise {
        a = 0.0;
    }
    if a < 0.0 || b < 0.0 || (a == 0.0 && b == 0.0) {
        return f64::NAN;
    }
    let m = 0.5 * (y + f);
    if ((a + b * m * m) - rm).abs() > TRANSFORM_SHAPE_REL_TOL * rm.abs() {
        return f64::NAN;
    }
    if b == 0.0 {
        (y - f) / a.sqrt()
    } else if a == 0.0 {
        if y > 0.0 && f > 0.0 {
            (y.ln() - f.ln()) / b.sqrt()
        } else {
            f64::NAN
        }
    } else {
        let k = (b / a).sqrt();
        ((k * y).asinh() - (k * f).asinh()) / b.sqrt()
    }
}

/// The forecast's linearization at its MAP estimate: the prior covariance of the random
/// effects and `∂f/∂(random effects)` (`n_obs × width`). Without IOV that is `Ω` and
/// `∂f/∂η`; with it, the stacked `blkdiag(Ω, Ω_IOV, …, Ω_IOV)` and `[∂f/∂η │ ∂f/∂κ₁ │ …]`
/// over every occasion of `subject` — the IOV FOCE linearization (`iov_linearization`), so
/// an occasion no earlier sample reached keeps its full `Ω_IOV` in the posterior. `kappas`
/// is empty without IOV. `None` when the IOV linearization declines.
fn forecast_linearization(
    model: &CompiledModel, subject: &Subject, params: &ModelParameters, eta: &DVector<f64>,
    kappas: &[Vec<f64>],
) -> Option<(DMatrix<f64>, DMatrix<f64>)> {
    let kappas: Vec<DVector<f64>> = kappas.iter().map(|k| DVector::from_column_slice(k)).collect();
    let h = ebe_h_matrix_of(model, subject, params, eta.as_slice(), &kappas);
    match &params.omega_iov {
        Some(omega_iov) if !kappas.is_empty() => {
            let lin = iov_linearization(
                model,
                subject,
                &params.theta,
                eta,
                &h,
                &params.omega,
                &kappas,
                omega_iov,
            )?;
            Some((lin.sigma_b.matrix, lin.h_full))
        }
        _ => Some((params.omega.matrix.clone(), h)),
    }
}

/// Per observation, the forecast's variance about the random effects `b` under
/// linearization, `J_j·Σ·J_jᵀ`, with `Σ` the posterior covariance of `b` given the rows at
/// `past`:
///
/// `Σ = P − P·J_pᵀ·(J_p·P·J_pᵀ + diag R_p)⁻¹·J_p·P`
///
/// (the Kalman update of the prior `P` by the past rows `J_p`, `R_p`; `Σ = P` when `past` is
/// empty). This covariance form needs no `P⁻¹`, so a random effect with zero variance is
/// fine. `prior` and `jac` come from [`forecast_linearization`] (`P = Ω` and `J = ∂f/∂η`
/// without IOV), `r_past` is the residual variance of each past row. `None` when the
/// update's matrix is not positive definite or any input is not finite.
pub(crate) fn predictive_variance(
    prior: &DMatrix<f64>, jac: &DMatrix<f64>, past: &[usize], r_past: &[f64],
) -> Option<Vec<f64>> {
    let width = prior.nrows();
    if jac.ncols() != width
        || past.len() != r_past.len()
        || !jac.iter().chain(prior.iter()).chain(r_past).all(|v| v.is_finite())
    {
        return None;
    }
    let sigma = if past.is_empty() {
        prior.clone()
    } else {
        let jp = DMatrix::from_fn(past.len(), width, |r, c| jac[(past[r], c)]);
        let jo = &jp * prior;
        let mut s = &jo * jp.transpose();
        for (r, &v) in r_past.iter().enumerate() {
            s[(r, r)] += v;
        }
        let gain = s.cholesky()?.solve(&jo);
        prior - jo.transpose() * gain
    };
    let out: Vec<f64> =
        jac.row_iter().map(|row| (&row * &sigma * row.transpose())[(0, 0)]).collect();
    out.iter().all(|v| v.is_finite()).then_some(out)
}

/// The κ the forecast on `full` runs under, in `full`'s occasion-group order
/// ([`iov_occasion_groups`]), from the MAP fit on its truncation `fit` (whose `kappas` are in
/// `fit`'s own group order). Matched by occasion **label**, not position: truncating the
/// observations reorders the groups (observation occasions first, dose-only ones after).
/// An occasion the fit has no group for is one the earlier samples never reached, so its κ
/// is the prior mean 0 — the forecast into a new occasion MIPD makes.
pub(crate) fn kappas_by_occasion(
    fit: &Subject, kappas: &[DVector<f64>], full: &Subject, n_kappa: usize,
) -> Vec<Vec<f64>> {
    let fit_groups = iov_occasion_groups(fit);
    debug_assert_eq!(fit_groups.len(), kappas.len(), "subject {}", fit.id);
    let by_label: std::collections::HashMap<u32, &DVector<f64>> =
        fit_groups.iter().map(|(occ, _)| *occ).zip(kappas).collect();
    iov_occasion_groups(full)
        .iter()
        .map(|(occ, _)| {
            by_label.get(occ).map_or_else(|| vec![0.0; n_kappa], |v| v.as_slice().to_vec())
        })
        .collect()
}

/// Evaluate one subject: for each group `k`, fit the MAP on groups `< k` (warm-started
/// from `warm[k]` when present, else from `η̂_<k−1`), forecast group `k` from it, and
/// score the forecast.
pub(crate) fn seqmap_subject(
    model: &CompiledModel, subject: &Subject, groups: &[Vec<usize>], params: &ModelParameters,
    mu_k: &[f64], options: &FitOptions, warm: &[DVector<f64>],
) -> SubjectEval {
    let n_obs = subject.obs_times.len();
    let n_eta = model.n_eta;
    let mut forecast = vec![f64::NAN; n_obs];
    let mut terms = vec![f64::NAN; n_obs];
    let mut etas = Vec::with_capacity(groups.len());
    let mut unconverged = 0u32;
    let residual_cov = model.residual_cov_at(params);
    // Inter-occasion variability: each MAP fit also estimates a κ per occasion it has data
    // for, and the forecast reads them by occasion label ([`kappas_by_occasion`]).
    let iov = model.n_kappa > 0 && !subject.occasions.is_empty();

    for (k, group) in groups.iter().enumerate() {
        let before = &groups[..k];
        let mut past: Vec<usize> = before.iter().flatten().copied().collect();
        past.sort_unstable();
        let subj: Cow<'_, Subject> = if options.seqmap_censor_covariates {
            let t_cut = last_time(subject, before).unwrap_or_else(|| first_record_time(subject));
            Cow::Owned(censor_covariates_after(subject, t_cut))
        } else {
            Cow::Borrowed(subject)
        };
        let no_kappas = || -> Vec<Vec<f64>> {
            if iov {
                vec![vec![0.0; model.n_kappa]; iov_occasion_groups(&subj).len()]
            } else {
                Vec::new()
            }
        };
        let (eta, kappas) = if k == 0 || (n_eta == 0 && !iov) {
            (DVector::zeros(n_eta), no_kappas())
        } else {
            let fit_subject = subject_with_obs(&subj, &past);
            // `etas` holds `η̂_<k−1` last: the MAP fit one group shorter.
            let init = warm.get(k).or(etas.last()).expect("k ≥ 1 has an earlier group");
            let ebe = find_ebe_for_stage(
                model,
                &fit_subject,
                params,
                options.inner_maxiter,
                options.inner_tol,
                Some(init.as_slice()),
                Some(mu_k),
                options.inner_restarts,
                options,
            );
            if !ebe.converged {
                unconverged += 1;
            }
            let kappas = if iov {
                kappas_by_occasion(&fit_subject, &ebe.kappas, &subj, model.n_kappa)
            } else {
                Vec::new()
            };
            (ebe.eta, kappas)
        };
        let ipreds = if iov {
            crate::pk::predict_iov(model, &subj, &params.theta, eta.as_slice(), &kappas)
        } else {
            crate::pk::compute_predictions_with_tv(model, &subj, &params.theta, eta.as_slice())
        };
        let predictive = options.seqmap_predictive_variance.then(|| {
            // The MAP fit weighted its rows by the model's own `R(f)`, so its posterior does.
            let r = r_at(
                model,
                &subj,
                &params.theta,
                &ipreds,
                eta.as_slice(),
                &params.sigma.values,
                residual_cov,
            );
            let r_past: Vec<f64> =
                past.iter().map(|&j| r.get(j).copied().unwrap_or(f64::NAN)).collect();
            forecast_linearization(model, &subj, params, &eta, &kappas)
                .and_then(|(prior, jac)| predictive_variance(&prior, &jac, &past, &r_past))
                .unwrap_or_else(|| vec![f64::NAN; n_obs])
        });
        let row_terms = forecast_terms(
            model,
            &subj,
            &params.theta,
            &ipreds,
            eta.as_slice(),
            &params.sigma.values,
            residual_cov,
            options.seqmap_variance,
            options.seqmap_assay_error,
            predictive.as_deref(),
        );
        for &j in group {
            forecast[j] = ipreds.get(j).copied().unwrap_or(f64::NAN);
            terms[j] = row_terms.get(j).copied().unwrap_or(f64::NAN);
        }
        etas.push(eta);
    }

    let sum: f64 = terms.iter().sum();
    let ofv = if sum.is_finite() { sum } else { SUBJECT_SENTINEL_NLL };
    SubjectEval { ofv, forecast, terms, etas, unconverged }
}

/// Evaluate every subject at `params`, warm-starting each (subject, group) MAP from
/// `warm` and leaving the solved `η̂_<k` there for the next call. The population OFV is
/// summed in subject order so it does not depend on the rayon worker count (#703).
pub(crate) fn seqmap_population(
    model: &CompiledModel, population: &Population, groups: &[Vec<Vec<usize>>],
    params: &ModelParameters, options: &FitOptions, warm: &mut [Vec<DVector<f64>>],
) -> (f64, Vec<SubjectEval>) {
    let mu_k = compute_mu_k(model, &params.theta, options.mu_referencing);
    let evals: Vec<SubjectEval> = population
        .subjects
        .par_iter()
        .zip(groups.par_iter())
        .zip(warm.par_iter_mut())
        .map(|((subject, g), w)| {
            let e = seqmap_subject(model, subject, g, params, &mu_k, options, w);
            w.clone_from(&e.etas);
            e
        })
        .collect();
    let ofv: f64 = evals.iter().map(|e| e.ofv).sum();
    (ofv, evals)
}

/// The grouping of every subject under `options.seqmap_group`, or the first subject's
/// error. `fit()` refuses the error up front (`check_seqmap_data`), before any stage runs.
pub(crate) fn population_groups(
    population: &Population, options: &FitOptions,
) -> Result<Vec<Vec<Vec<usize>>>, String> {
    population.subjects.iter().map(|s| seqmap_groups(s, &options.seqmap_group)).collect()
}

/// The per-observation forecast table of a SEQMAP evaluation, for `FitResult::seqmap`.
pub(crate) fn seqmap_result(
    population: &Population, groups: &[Vec<Vec<usize>>], evals: &[SubjectEval],
    objective: &Objective, options: &FitOptions,
) -> SeqMapResult {
    let subjects = population
        .subjects
        .iter()
        .zip(groups)
        .zip(evals)
        .map(|((s, g), e)| {
            let mut group = vec![0usize; s.obs_times.len()];
            for (k, members) in g.iter().enumerate() {
                for &j in members {
                    group[j] = k + 1;
                }
            }
            let obs_time = if s.obs_raw_times.len() == s.obs_times.len() {
                s.obs_raw_times.clone()
            } else {
                s.obs_times.clone()
            };
            ferx_model::construct::seqmap_subject(ferx_model::construct::SeqMapSubjectParts {
                id: s.id.clone(),
                obs_time,
                dv: s.observations.clone(),
                group,
                forecast_ipred: e.forecast.clone(),
                ofv_term: e.terms.clone(),
                group_etas: e.etas.iter().map(|v| v.iter().copied().collect()).collect(),
            })
        })
        .collect();
    ferx_model::construct::seqmap_result(ferx_model::construct::SeqMapResultParts {
        group_rule: options.seqmap_group.clone(),
        censor_covariates: options.seqmap_censor_covariates,
        variance_at: options.seqmap_variance,
        assay_error: options.seqmap_assay_error,
        likelihood_weight: options.seqmap_likelihood_weight,
        predictive_variance: options.seqmap_predictive_variance,
        estimate: options.seqmap_estimate,
        score: objective.score,
        neg2ll: objective.neg2ll,
        subjects,
    })
}

/// The FOCEI `−2 ln L` at `params` and the full-data EBEs it was scored at: one inner
/// solve, warm-started from `warm` when given (cold otherwise), scored by the stage's own
/// marginal — the likelihood half of a hybrid objective
/// ([`FitOptions::seqmap_likelihood_weight`]).
pub(crate) fn likelihood_neg2ll(
    model: &CompiledModel, population: &Population, params: &ModelParameters,
    warm: Option<&[DVector<f64>]>, options: &FitOptions,
) -> (f64, Vec<DVector<f64>>) {
    let mu_k = compute_mu_k(model, &params.theta, options.mu_referencing);
    let (etas, h_mats, _, kappas) = run_inner_loop_warm_seeded(
        model,
        population,
        params,
        options.inner_maxiter,
        options.inner_tol,
        warm,
        Some(&mu_k),
        options.min_obs_for_convergence_check as usize,
        options.inner_restarts,
        InnerHessianSeed::for_options(options),
        options,
        // `warm` is always an earlier pass's output (the hybrid's EBE cache), never a
        // placeholder, so an exactly-zero EBE in it stays warm.
        if warm.is_some() { PrevEtas::Solved } else { PrevEtas::Placeholder },
    );
    let neg2ll = 2.0 * pop_nll_opts(model, population, params, &etas, &h_mats, &kappas, options);
    (neg2ll, etas)
}

/// `(1 − w)·score + w·neg2ll`, the objective a SEQMAP fit minimises. `w = 0` is the score
/// itself — bit for bit, with no likelihood evaluated.
pub(crate) fn hybrid_objective(score: f64, neg2ll: Option<f64>, w: f64) -> f64 {
    match neg2ll {
        Some(l) if w > 0.0 => (1.0 - w) * score + w * l,
        _ => score,
    }
}

/// One evaluation of the SEQMAP objective: the forecast score, the FOCEI `−2 ln L` when the
/// objective weights it, and their weighted total.
pub(crate) struct Objective {
    pub(crate) total: f64,
    pub(crate) score: f64,
    pub(crate) neg2ll: Option<f64>,
}

/// Evaluate the SEQMAP objective cold (no warm starts) at `params`, with the per-subject
/// forecasts: deterministic, so it is what the restart checks and the reported OFV use.
pub(crate) fn cold_objective(
    model: &CompiledModel, population: &Population, groups: &[Vec<Vec<usize>>],
    params: &ModelParameters, options: &FitOptions,
) -> (Objective, Vec<SubjectEval>) {
    let mut fresh = WarmStarts::cold(population);
    objective_at(model, population, groups, params, options, &mut fresh)
}

/// The EBEs one SEQMAP evaluation leaves for the next to start from: per (subject, group)
/// for the forecast MAP fits, and per subject for the likelihood term's full-data solve.
/// Empty means cold.
pub(crate) struct WarmStarts {
    pub(crate) forecast: Vec<Vec<DVector<f64>>>,
    pub(crate) likelihood: Vec<DVector<f64>>,
}

impl WarmStarts {
    pub(crate) fn cold(population: &Population) -> Self {
        WarmStarts { forecast: vec![Vec::new(); population.subjects.len()], likelihood: Vec::new() }
    }
}

/// The SEQMAP objective at `params`, started from `warm` and leaving its solves there —
/// the one definition behind both the warm evaluations BOBYQA sees and the cold ones the
/// restart checks and the reported OFV use ([`cold_objective`]), so the two cannot weigh
/// the score and the likelihood differently.
pub(crate) fn objective_at(
    model: &CompiledModel, population: &Population, groups: &[Vec<Vec<usize>>],
    params: &ModelParameters, options: &FitOptions, warm: &mut WarmStarts,
) -> (Objective, Vec<SubjectEval>) {
    let (score, evals) =
        seqmap_population(model, population, groups, params, options, &mut warm.forecast);
    let w = options.seqmap_likelihood_weight;
    let neg2ll = (w > 0.0).then(|| {
        let start = (!warm.likelihood.is_empty()).then_some(warm.likelihood.as_slice());
        let (l, etas) = likelihood_neg2ll(model, population, params, start, options);
        warm.likelihood = etas;
        l
    });
    let total = hybrid_objective(score, neg2ll, w);
    (Objective { total, score, neg2ll }, evals)
}

/// The diagnostic code of every SEQMAP scope refusal.
pub(crate) const E_SEQMAP_UNSUPPORTED: &str = "E_SEQMAP_UNSUPPORTED";

/// Model features and option combinations SEQMAP does not score, refused up front rather
/// than mis-scored. Each reason names the feature and why; empty when the model is in scope
/// or the chain does not run SEQMAP.
pub(crate) fn unsupported_model_reasons(
    model: &CompiledModel, options: &FitOptions,
) -> Vec<String> {
    if !options.method_chain().contains(&crate::types::EstimationMethod::SeqMap) {
        return Vec::new();
    }
    let mut out = Vec::new();
    let mut refuse = |feature: &str, why: &str| {
        out.push(format!("method = seqmap does not support {feature}: {why}"));
    };
    if model.has_nested_levels() {
        refuse(
            "nested random-effect levels",
            "the sequential MAP fits would re-partition the levels on every truncation",
        );
    }
    if model.mixture.is_some() {
        refuse("[mixture] models", "the forecast would need a class-weighted MAP");
    }
    #[cfg(feature = "survival")]
    if !model.endpoints.is_empty() {
        refuse(
            "non-Gaussian endpoints (TTE / categorical)",
            "the forecast score is the Gaussian residual term",
        );
    }
    if model.is_sde() {
        refuse("a [diffusion] block", "the EKF likelihood is not a point-forecast score");
    }
    if model.residual_is_dense() {
        refuse(
            "correlated residual errors (block_sigma / correlation)",
            "the forecast score is evaluated row by row",
        );
    }
    if model.frem_config.is_some() {
        refuse("FREM covariate observations", "they are not forecastable samples");
    }
    if matches!(model.bloq_in_force(), crate::types::BloqMethod::M3) {
        refuse(
            "bloq_method = m3",
            "a censored row has no point forecast error; use bloq_method = drop",
        );
    }
    if options.nn_l2_lambda > 0.0 || options.nn_smooth_lambda > 0.0 {
        refuse(
            "nn_l2 / nn_smooth regularization",
            "the penalty is not added to the forecast objective",
        );
    }
    if options.seqmap_assay_error.is_some()
        && !matches!(model.error_spec, crate::types::ErrorSpec::Single(_))
    {
        refuse(
            "seqmap_assay_error with more than one residual error model",
            "one assay error cannot score observations of different endpoints",
        );
    }
    if options.seqmap_predictive_variance && options.seqmap_variance == SeqMapVariance::Transform {
        refuse(
            "seqmap_predictive_variance with seqmap_variance = transform",
            "the transformed distance has no variance to add the forecast's own to; use \
             observation, forecast, midpoint or average",
        );
    }
    if options.seqmap_variance == SeqMapVariance::Transform && !variance_is_quadratic(model) {
        refuse(
            "seqmap_variance = transform with this residual error model",
            "the transformed distance needs R(x) = A + B·x² (additive, proportional or \
             combined error); a power(...) exponent, an IPRED-reading magnitude or log_combined \
             has another shape. Use observation, forecast, midpoint or average",
        );
    }
    if !matches!(options.optimizer, crate::types::Optimizer::Auto | crate::types::Optimizer::Bobyqa)
    {
        refuse("the requested optimizer", "SEQMAP runs BOBYQA (optimizer = auto or bobyqa)");
    }
    out
}

/// The error models `model` scores observations with, one per endpoint.
fn error_models(model: &CompiledModel) -> Vec<crate::types::ErrorModel> {
    use crate::types::ErrorSpec;
    match &model.error_spec {
        ErrorSpec::Single(m) => vec![*m],
        ErrorSpec::PerCmt(e) | ErrorSpec::Selected { endpoints: e, .. } => {
            e.values().map(|ep| ep.error_model).collect()
        }
    }
}

/// Whether every row's residual variance is `A + B·x²` in the point `x` it is evaluated at
/// — what [`transform_distance`] reconstructs. Additive, proportional and combined error
/// are, whatever per-row factor scales them; `log_combined`, a `power(...)` exponent and a
/// magnitude that reads `IPRED` are not.
fn variance_is_quadratic(model: &CompiledModel) -> bool {
    error_models(model).iter().all(|m| *m != crate::types::ErrorModel::LogCombined)
        && !model.has_ruv_exponent()
        && !model.ruv_reads_prediction()
}

/// [`unsupported_model_reasons`] as `E_SEQMAP_UNSUPPORTED` diagnostics, for
/// `check_model_options`.
pub(crate) fn check_seqmap_model(
    model: &CompiledModel, options: &FitOptions,
) -> Vec<crate::diagnostics::Diagnostic> {
    unsupported_model_reasons(model, options)
        .into_iter()
        .map(|r| {
            crate::diagnostics::Diagnostic::error(E_SEQMAP_UNSUPPORTED, &r)
                .with_block("fit_options")
        })
        .collect()
}

/// The data side of the scope check: a `seqmap_group` column that some subject lacks or
/// reuses out of order, and an observation whose variance cannot score it at the
/// starting estimates ([`unscorable_row`]).
pub(crate) fn check_seqmap_data(
    model: &CompiledModel, population: &Population, options: &FitOptions, params: &ModelParameters,
) -> Vec<crate::diagnostics::Diagnostic> {
    if !options.method_chain().contains(&crate::types::EstimationMethod::SeqMap) {
        return Vec::new();
    }
    population_groups(population, options)
        .err()
        .or_else(|| unscorable_row(model, population, options, params))
        .map(grouping_refusal)
        .into_iter()
        .collect()
}

/// The first observation whose variance cannot score it, as a refusal message.
///
/// Every `seqmap_variance` but `forecast` evaluates `R` at the observation `y`. A row whose
/// `R(y)` is zero (a proportional error at `y = 0`) is scored at the scorer's variance floor,
/// [`MIN_VARIANCE`], so a miss of one `DV` unit costs ~10¹² and that row alone sets its
/// subject's score at every θ; a non-finite `R(y)` takes the subject to the sentinel. Either
/// way the fit cannot move, though FOCEI, which scores `R(f)`, fits the same data. `R` is
/// read at η = 0 and the starting σ, the way the objective will first read it. With
/// `transform` and only proportional error the distance is a log ratio, undefined at `y ≤ 0`.
fn unscorable_row(
    model: &CompiledModel, population: &Population, options: &FitOptions, params: &ModelParameters,
) -> Option<String> {
    let mode = options.seqmap_variance;
    if mode == SeqMapVariance::Forecast {
        return None;
    }
    let log_distance = mode == SeqMapVariance::Transform
        && error_models(model).iter().all(|m| *m == crate::types::ErrorModel::Proportional);
    let residual_cov = model.residual_cov_at(params);
    let eta = vec![0.0; model.n_eta];
    population.subjects.iter().find_map(|s| {
        let r = row_variance(
            model,
            s,
            &params.theta,
            &s.observations,
            &eta,
            &params.sigma.values,
            residual_cov,
            options.seqmap_assay_error,
        );
        // `r_at` recovers R as exp(ln R), so the floor comes back a few ULPs off.
        let floored = |v: f64| (v - MIN_VARIANCE).abs() <= 1e-9 * MIN_VARIANCE;
        let j = (0..r.len()).find(|&j| {
            !(r[j].is_finite() && r[j] > 0.0)
                || floored(r[j])
                || (log_distance && s.observations[j] <= 0.0)
        })?;
        Some(format!(
            "seqmap_variance = {} scores subject {}'s observation at TIME {} (DV = {}) at \
             a residual variance of {} (zero and non-finite variances are not scorable), so the \
             objective cannot be minimised. Drop the row, or use seqmap_variance = forecast, \
             which scores R(f) as FOCEI does",
            format!("{mode:?}").to_lowercase(),
            s.id,
            s.obs_times[j],
            s.observations[j],
            r[j]
        ))
    })
}

/// A subject [`seqmap_groups`] cannot group, as an `E_SEQMAP_UNSUPPORTED` diagnostic.
fn grouping_refusal(e: String) -> crate::diagnostics::Diagnostic {
    crate::diagnostics::Diagnostic::error(E_SEQMAP_UNSUPPORTED, e).with_block("fit_options")
}

/// The refusal of a standalone post-hoc step (`run_covariance`, `run_sir`) on a SEQMAP
/// fit: both differentiate or resample the FOCE marginal, which is not the objective a
/// SEQMAP fit minimised, so their answer would describe some other estimator.
pub(crate) fn refuse_posthoc_on_seqmap(
    fit: &crate::types::FitResult, step: &str,
) -> Result<(), crate::diagnostics::EngineError> {
    if fit.method != crate::types::EstimationMethod::SeqMap {
        return Ok(());
    }
    Err(crate::diagnostics::EngineError::from_diagnostic(crate::diagnostics::Diagnostic::error(
        E_SEQMAP_UNSUPPORTED,
        format!(
            "{step} does not apply to a method = seqmap fit: it scores the FOCE marginal \
                 likelihood, and SEQMAP's sequential-forecast objective is not a likelihood."
        ),
    )))
}

/// Step, in the packed `log L_ii` coordinate, of the post-fit probe that asks whether
/// the forecasts constrain an `ω` at all (≈ ±20% on the variance).
const FLAT_OMEGA_STEP: f64 = 0.1;

/// The smallest drop in the cold (deterministic) SEQMAP objective that makes a BOBYQA
/// restart count as progress. A practical-significance threshold in OFV units, not a
/// noise floor: the restart check compares cold evaluations, which are deterministic, so
/// it needs none. The warm-started evaluations BOBYQA itself sees are not — on the
/// pediatric vancomycin data (5,937 subjects) the best warm value and the cold
/// re-evaluation at the same point differed by 10 — which is why the comparison is cold.
pub(crate) const SEQMAP_RESTART_MIN_GAIN: f64 = 0.1;

/// The most BOBYQA legs (the first plus restarts) one SEQMAP fit runs.
pub(crate) const SEQMAP_MAX_LEGS: usize = 10;

/// One BOBYQA leg of [`restart_until_stalled`]: its best point, whether NLopt reported a
/// success state, whether it stopped on the evaluation budget, and what it spent.
pub(crate) struct Leg {
    pub(crate) z: Vec<f64>,
    pub(crate) ok: bool,
    pub(crate) budget_hit: bool,
    pub(crate) evals: usize,
}

/// Why [`restart_until_stalled`] stopped.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum RestartStop {
    /// A leg ended in a success state and did not lower the cold objective by more than
    /// [`SEQMAP_RESTART_MIN_GAIN`]: converged.
    Stalled,
    /// The shared evaluation budget ran out.
    Budget,
    /// [`SEQMAP_MAX_LEGS`] legs ran and the last still made progress.
    Cap,
    /// NLopt stopped on something other than a tolerance or the budget.
    LegFailed,
}

/// The result of [`restart_until_stalled`]: the best point by cold objective.
pub(crate) struct Restarted {
    pub(crate) z: Vec<f64>,
    pub(crate) legs: usize,
    pub(crate) stop: RestartStop,
}

/// Run optimizer legs from the best point so far until one stops making progress.
///
/// BOBYQA's own stop is not evidence of a minimum on this objective: its `ftol_rel` is
/// relative (about 0.08 at an OFV of 8·10⁴) and the warm-started evaluations it sees are
/// noisy, so on the vancomycin data it stopped after ~150 evaluations, reporting success,
/// while the objective was still falling by ~1,000 per 50 evaluations — at a point the
/// FOCEI estimates beat on SEQMAP's own objective. A fresh leg from the best point
/// rebuilds the trust region and its quadratic model; when it no longer lowers the
/// **cold** objective by more than [`SEQMAP_RESTART_MIN_GAIN`], the fit has converged.
///
/// `leg(start, remaining_budget)` runs one leg; `cold(z)` is the deterministic objective.
/// A leg whose point scores worse cold never replaces the best one.
pub(crate) fn restart_until_stalled(
    z0: Vec<f64>, max_evals: usize, mut leg: impl FnMut(&[f64], usize) -> Leg,
    mut cold: impl FnMut(&[f64]) -> f64,
) -> Restarted {
    let mut best_ofv = cold(&z0);
    let mut best_z = z0;
    let mut used = 0usize;
    let mut legs = 0usize;
    let done = |z: Vec<f64>, legs: usize, stop: RestartStop| Restarted { z, legs, stop };
    loop {
        if legs == SEQMAP_MAX_LEGS {
            return done(best_z, legs, RestartStop::Cap);
        }
        let remaining = max_evals.saturating_sub(used);
        if remaining == 0 {
            return done(best_z, legs, RestartStop::Budget);
        }
        let l = leg(&best_z, remaining);
        used += l.evals;
        legs += 1;
        let ofv = cold(&l.z);
        let gain = best_ofv - ofv;
        if ofv < best_ofv {
            best_ofv = ofv;
            best_z = l.z;
        }
        if l.budget_hit {
            return done(best_z, legs, RestartStop::Budget);
        }
        if !l.ok {
            return done(best_z, legs, RestartStop::LegFailed);
        }
        // `!(gain > …)` so a NaN gain (both ends unscorable) stops rather than loops.
        if !(gain > SEQMAP_RESTART_MIN_GAIN) {
            return done(best_z, legs, RestartStop::Stalled);
        }
    }
}

/// `unpack_params` for SEQMAP's outer loop. A group [`FitOptions::seqmap_estimate`] leaves
/// out is copied from `template` rather than unpacked: θ and σ are packed on a log scale and
/// Ω as a Cholesky factor, and those round trips move a value by an ULP, so a chained
/// `[focei, seqmap]` would not hand on FOCEI's estimates exactly.
pub(crate) fn unpack_seqmap(
    x: &[f64], template: &ModelParameters, estimate: SeqMapEstimate,
) -> ModelParameters {
    let mut p = unpack_params(x, template);
    if !estimate.theta {
        p.theta.clone_from(&template.theta);
    }
    if !estimate.omega {
        p.omega.clone_from(&template.omega);
        p.omega_iov.clone_from(&template.omega_iov);
    }
    if !estimate.sigma {
        p.sigma.clone_from(&template.sigma);
    }
    p
}

/// The packed coordinates SEQMAP's outer loop moves: every coordinate not FIXed in the
/// model whose group [`FitOptions::seqmap_estimate`] names. A group left out stays at its
/// starting value (the preceding stage's estimates in a chain).
pub(crate) fn free_coordinates(
    template: &ModelParameters, fixed: &[bool], estimate: SeqMapEstimate,
) -> Vec<usize> {
    let kinds = coordinate_kinds(template);
    (0..fixed.len())
        .filter(|&i| {
            !fixed[i]
                && match kinds.get(i) {
                    Some(PackedCoordKind::Theta) => estimate.theta,
                    Some(PackedCoordKind::OmegaDiagonal | PackedCoordKind::OmegaOffDiagonal) => {
                        estimate.omega
                    }
                    Some(PackedCoordKind::Sigma) => estimate.sigma,
                    None => false,
                }
        })
        .collect()
}

/// The SEQMAP outer loop: BOBYQA over the free packed coordinates of `init_params`.
///
/// `outer_maxiter = 0` evaluates at the initial estimates. The reported OFV and forecast
/// table come from one cold evaluation at the final estimates; the reported EBEs are the
/// full-data posthoc EBEs (`final_inner_solve`), which the sdtab and diagnostics read. No
/// covariance step is run. `E_SEQMAP_UNSUPPORTED` when a subject cannot be grouped.
pub(crate) fn run_seqmap(
    model: &CompiledModel, population: &Population, init_params: &ModelParameters,
    options: &FitOptions,
) -> Result<OuterResult, crate::diagnostics::EngineError> {
    let mut warnings = Vec::new();
    let groups = population_groups(population, options)
        .map_err(|e| crate::diagnostics::EngineError::from_diagnostic(grouping_refusal(e)))?;
    // The cold (deterministic) objective at a full packed vector.
    let cold_at = |x: &[f64]| -> f64 {
        let params = unpack_seqmap(x, init_params, options.seqmap_estimate);
        cold_objective(model, population, &groups, &params, options).0.total
    };

    let PackedStart { packed: mut x0, bounds, fixed, moves: _ } = pack_with_bounds(init_params);
    clamp_to_bounds(&mut x0, &bounds);
    let free = free_coordinates(init_params, &fixed, options.seqmap_estimate);
    let expand = |z: &[f64]| -> Vec<f64> {
        let mut x = x0.clone();
        for (&i, &v) in free.iter().zip(z) {
            x[i] = v;
        }
        x
    };

    struct State {
        warm: WarmStarts,
        n_evals: usize,
        best: (f64, Vec<f64>),
    }
    let state =
        State { warm: WarmStarts::cold(population), n_evals: 0, best: (f64::INFINITY, Vec::new()) };
    let objective = |z: &[f64], _grad: Option<&mut [f64]>, st: &mut State| -> f64 {
        if crate::cancel::is_cancelled(&options.cancel) {
            return NONFINITE_OBJECTIVE;
        }
        let params = unpack_seqmap(&expand(z), init_params, options.seqmap_estimate);
        let (Objective { total: ofv, score, neg2ll }, _) =
            objective_at(model, population, &groups, &params, options, &mut st.warm);
        st.n_evals += 1;
        if options.verbose {
            match neg2ll {
                Some(l) => eprintln!(
                    "  SEQMAP eval {:>4}: OFV = {ofv:.6} (score {score:.6}, -2LL {l:.6})",
                    st.n_evals
                ),
                None => eprintln!("  SEQMAP eval {:>4}: OFV = {ofv:.6}", st.n_evals),
            }
        }
        let ofv = if ofv.is_finite() { ofv } else { NONFINITE_OBJECTIVE };
        if ofv < st.best.0 {
            st.best = (ofv, z.to_vec());
        }
        ofv
    };

    let z0: Vec<f64> = free.iter().map(|&i| x0[i]).collect();
    let (z_final, mut converged, n_iterations) = if options.outer_maxiter == 0 || free.is_empty() {
        (z0, true, 0)
    } else {
        let lower: Vec<f64> = free.iter().map(|&i| bounds.lower[i]).collect();
        let upper: Vec<f64> = free.iter().map(|&i| bounds.upper[i]).collect();
        let n = free.len();
        let max_evals = (options.outer_maxiter).saturating_mul(n + 1).saturating_add(40 * (n + 1));
        let mut slot = Some(state);
        let mut n_cold = 0usize;
        let leg = |z_start: &[f64], budget: usize| -> Leg {
            let mut st = slot.take().expect("state is returned after every leg");
            st.best = (f64::INFINITY, Vec::new());
            let before = st.n_evals;
            let mut opt = nlopt::Nlopt::new(
                nlopt::Algorithm::Bobyqa,
                n,
                objective,
                nlopt::Target::Minimize,
                st,
            );
            let _ = opt.set_lower_bounds(&lower);
            let _ = opt.set_upper_bounds(&upper);
            let _ = opt.set_initial_step(&bobyqa_initial_step(&lower, &upper));
            let _ = opt.set_maxeval(u32::try_from(budget).unwrap_or(u32::MAX));
            let _ = opt.set_ftol_rel(options.outer_ftol.unwrap_or(1e-6));
            let _ = opt.set_xtol_rel(options.outer_xtol);
            let mut z = z_start.to_vec();
            let status = opt.optimize(&mut z);
            let st = opt.recover_user_data();
            let z =
                if st.best.0.is_finite() && !st.best.1.is_empty() { st.best.1.clone() } else { z };
            let leg = Leg {
                z,
                ok: matches!(
                    status,
                    Ok((
                        nlopt::SuccessState::FtolReached
                            | nlopt::SuccessState::XtolReached
                            | nlopt::SuccessState::Success,
                        _
                    ))
                ),
                budget_hit: matches!(status, Ok((nlopt::SuccessState::MaxEvalReached, _))),
                evals: st.n_evals - before,
            };
            slot = Some(st);
            leg
        };
        let cold = |z: &[f64]| -> f64 {
            // A cancelled fit stops at the next check: a cold value this large is never
            // progress.
            if crate::cancel::is_cancelled(&options.cancel) {
                return NONFINITE_OBJECTIVE;
            }
            n_cold += 1;
            let ofv = cold_at(&expand(z));
            if options.verbose {
                eprintln!("  SEQMAP restart check: cold OFV = {ofv:.6}");
            }
            if ofv.is_finite() {
                ofv
            } else {
                NONFINITE_OBJECTIVE
            }
        };
        let out = restart_until_stalled(z0, max_evals, leg, cold);
        let n_evals = slot.map(|st| st.n_evals).unwrap_or(0);
        match out.stop {
            RestartStop::Stalled => {}
            RestartStop::Budget => warnings.push(format!(
                "SEQMAP: BOBYQA stopped at its evaluation budget ({n_evals} evaluations, \
                 {} restart(s)) before converging; raise maxiter.",
                out.legs - 1
            )),
            RestartStop::Cap => warnings.push(format!(
                "SEQMAP: still improving after {} BOBYQA restarts (the last lowered the \
                 objective by more than {SEQMAP_RESTART_MIN_GAIN}); not converged.",
                out.legs - 1
            )),
            RestartStop::LegFailed => warnings.push(
                "SEQMAP: BOBYQA stopped without converging (NLopt reported a failure).".to_string(),
            ),
        }
        (out.z, out.stop == RestartStop::Stalled, n_evals + n_cold)
    };

    let x_final = expand(&z_final);
    let params = unpack_seqmap(&x_final, init_params, options.seqmap_estimate);
    let (objective, evals) = cold_objective(model, population, &groups, &params, options);
    let ofv = objective.total;
    let unconverged: u32 = evals.iter().map(|e| e.unconverged).sum();
    if unconverged > 0 {
        warnings.push(format!(
            "SEQMAP: {unconverged} sequential MAP fit(s) did not report convergence at the \
             final estimates."
        ));
    }
    let n_sentinel = evals.iter().filter(|e| e.ofv >= SUBJECT_SENTINEL_NLL).count();
    if n_sentinel > 0 {
        warnings.push(format!(
            "SEQMAP: {n_sentinel} subject(s) have a forecast whose residual variance could not \
             be evaluated at the final estimates."
        ));
    }
    if options.outer_maxiter > 0 && options.seqmap_estimate.omega {
        warnings.extend(flat_omega_warnings(init_params, &x_final, &fixed, ofv, cold_at));
    }
    warnings.push(
        "SEQMAP: no covariance step — the sequential-forecast objective is not a likelihood, \
         so standard errors are not available."
            .to_string(),
    );
    if let Some(w) = gate_converged_on_objective(&mut converged, ofv) {
        warnings.push(w);
    }

    let mu_k = compute_mu_k(model, &params.theta, options.mu_referencing);
    let posthoc = final_inner_solve(model, population, &params, &mu_k, None, options);

    Ok(OuterResult {
        seqmap: Some(seqmap_result(population, &groups, &evals, &objective, options)),
        packed_estimate: Some(pack_params(&params)),
        ofv,
        converged,
        n_iterations,
        eta_hats: posthoc.etas,
        h_matrices: posthoc.h_mats,
        kappas: posthoc.kappas,
        warnings,
        ..OuterResult::from_params(params)
    })
}

/// Free `ω` diagonals the forecasts do not constrain: a `±FLAT_OMEGA_STEP` move of the
/// packed `log L_ii` changes `objective` (the OFV `ofv` at `x`) by less than `tol` both
/// ways. Such an `ω` sits wherever BOBYQA left it — typically an `η` no forecast is
/// sensitive to.
fn flat_omega_warnings(
    template: &ModelParameters, x: &[f64], fixed: &[bool], ofv: f64,
    objective: impl Fn(&[f64]) -> f64,
) -> Vec<String> {
    let tol = flat_omega_tolerance(ofv);
    let kinds = coordinate_kinds(template);
    let names = coordinate_names(template);
    let mut out = Vec::new();
    for (i, kind) in kinds.iter().enumerate() {
        if fixed[i] || !matches!(kind, PackedCoordKind::OmegaDiagonal) {
            continue;
        }
        let at = |h: f64| {
            let mut xi = x.to_vec();
            xi[i] += h;
            objective(&xi)
        };
        let (up, down) = (at(FLAT_OMEGA_STEP), at(-FLAT_OMEGA_STEP));
        if (up - ofv).abs() < tol && (down - ofv).abs() < tol {
            out.push(flat_omega_message(&names[i]));
        }
    }
    out
}

/// The OFV change below which an `ω` probe reads as flat.
fn flat_omega_tolerance(ofv: f64) -> f64 {
    1e-4 * ofv.abs().max(1.0)
}

fn flat_omega_message(name: &str) -> String {
    format!(
        "SEQMAP: the forecasts do not constrain {name} — changing it by about 20% leaves the \
         objective unchanged, so its estimate is arbitrary. Fix it, or check that some \
         forecast depends on that random effect."
    )
}
