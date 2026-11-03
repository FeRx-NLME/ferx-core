//! Sequential-MAP forecasting estimation (`method = seqmap`).
//!
//! The estimator behind [`EstimationMethod::SeqMap`](crate::types::EstimationMethod::SeqMap).
//! It replays each subject's data the way model-informed precision dosing uses it: the
//! observations are split into ordered groups ([`seqmap_groups`]), and group `k` is
//! scored on the forecast made from the MAP estimate `η̂_<k` fitted to groups `1…k−1`
//! alone (`η̂ = 0` for the first group, i.e. the a-priori prediction):
//!
//! `OFV = Σᵢ Σₖ Σ_{j∈k} [ ln Rᵢⱼ + (yᵢⱼ − fᵢⱼ(η̂ᵢ,<k))² / Rᵢⱼ ]`
//!
//! with `R` evaluated at `η̂_<k` (`conditional_obs_neg2ll_terms`, the FOCEI conditional
//! data term's own per-row sweep). There is no `η` prior and no `log|H|` term: every
//! observation is scored out of sample, so an `Ω` too large over-fits the earlier groups
//! and forecasts worse, and one too small ignores them — the forecast error alone pins
//! the shrinkage. It does **not** pin `Ω` and `σ` separately; see the type's docs.
//!
//! The objective is not a likelihood and needs one MAP solve per (subject, DV group) per
//! evaluation, so it has its own derivative-free outer driver ([`run_seqmap`], NLopt
//! BOBYQA over the free packed coordinates) rather than going through
//! `optimize_population`, whose objective holds one EBE per subject and whose `auto`
//! optimizer would hand it the FOCE analytic gradient.

use std::borrow::Cow;

use nalgebra::DVector;
use rayon::prelude::*;

use crate::estimation::inner_optimizer::find_ebe_for_stage;
use crate::estimation::outer_optimizer::{
    bobyqa_initial_step, final_inner_solve, gate_converged_on_objective, OuterResult,
};
use crate::estimation::parameterization::{
    clamp_to_bounds, compute_mu_k, coordinate_kinds, coordinate_names, pack_params,
    pack_with_bounds, unpack_params, PackedCoordKind, PackedStart,
};
use crate::stats::likelihood::{conditional_obs_neg2ll_terms, SUBJECT_SENTINEL_NLL};
use crate::types::{
    CompiledModel, FitOptions, ModelParameters, Population, SeqMapGroup, SeqMapResult,
    SeqMapSubject, Subject,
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
/// earliest observation time (ties by index). `Err` names what is missing when a
/// [`SeqMapGroup::Column`] is not in the data.
pub(crate) fn seqmap_groups(
    subject: &Subject,
    rule: &SeqMapGroup,
) -> Result<Vec<Vec<usize>>, String> {
    let n = subject.obs_times.len();
    let mut order: Vec<usize> = (0..n).collect();
    order.sort_by(|&a, &b| subject.obs_times[a].total_cmp(&subject.obs_times[b]));
    let keys: Vec<f64> = match rule {
        SeqMapGroup::Obs => return Ok(order.into_iter().map(|j| vec![j]).collect()),
        SeqMapGroup::Dose => (0..n)
            .map(|j| subject.obs_times[j] - subject.time_after_dose(j))
            .collect(),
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
        match groups.iter_mut().find(|(k, _)| same(*k, keys[j])) {
            Some((_, g)) => g.push(j),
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
        .chain(
            subject
                .obs_times
                .iter()
                .copied()
                .zip(&subject.obs_covariates),
        )
        .chain(
            subject
                .pk_only_times
                .iter()
                .copied()
                .zip(&subject.pk_only_covariates),
        )
        .chain(
            subject
                .reset_times
                .iter()
                .copied()
                .zip(&subject.reset_covariates),
        )
        .filter(|(t, _)| *t <= t_cut)
        .max_by(|a, b| a.0.total_cmp(&b.0))
        .map_or_else(|| subject.covariates.clone(), |(_, c)| c.clone());

    fn censor(
        times: impl Iterator<Item = f64>,
        maps: &mut [Covariates],
        t_cut: f64,
        state: &Covariates,
    ) {
        for (t, m) in times.zip(maps.iter_mut()) {
            if t > t_cut {
                m.clone_from(state);
            }
        }
    }
    let mut out = subject.clone();
    censor(
        subject.doses.iter().map(|d| d.time),
        &mut out.dose_covariates,
        t_cut,
        &state,
    );
    censor(
        subject.obs_times.iter().copied(),
        &mut out.obs_covariates,
        t_cut,
        &state,
    );
    censor(
        subject.pk_only_times.iter().copied(),
        &mut out.pk_only_covariates,
        t_cut,
        &state,
    );
    censor(
        subject.reset_times.iter().copied(),
        &mut out.reset_covariates,
        t_cut,
        &state,
    );
    out
}

type Covariates = std::collections::HashMap<String, f64>;

/// One subject's SEQMAP evaluation: its objective contribution and, per observation,
/// the forecast it was scored on.
#[derive(Debug, Clone)]
pub(crate) struct SubjectEval {
    /// `Σ` of the scored rows' `ln R + r²/R`, or `SUBJECT_SENTINEL_NLL` when any row
    /// could not be scored.
    pub(crate) ofv: f64,
    /// Per observation: the forecast `f(η̂_<k)` of its group.
    pub(crate) forecast: Vec<f64>,
    /// Per observation: its `ln R + r²/R` term.
    pub(crate) terms: Vec<f64>,
    /// Per group: the `η̂_<k` it was forecast from (zeros for the first group).
    pub(crate) etas: Vec<DVector<f64>>,
    /// MAP solves that did not report convergence.
    pub(crate) unconverged: u32,
}

/// The time of the latest observation in `groups`, or `None` for no observations.
fn last_time(subject: &Subject, groups: &[Vec<usize>]) -> Option<f64> {
    groups
        .iter()
        .flatten()
        .map(|&j| subject.obs_times[j])
        .max_by(f64::total_cmp)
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

/// Evaluate one subject: for each group `k`, fit the MAP on groups `< k` (warm-started
/// from `warm[k]` when present, else from `η̂_<k−1`), forecast group `k` from it, and
/// score the forecast.
pub(crate) fn seqmap_subject(
    model: &CompiledModel,
    subject: &Subject,
    groups: &[Vec<usize>],
    params: &ModelParameters,
    mu_k: &[f64],
    options: &FitOptions,
    warm: &[DVector<f64>],
) -> SubjectEval {
    let n_obs = subject.obs_times.len();
    let n_eta = model.n_eta;
    let mut forecast = vec![f64::NAN; n_obs];
    let mut terms = vec![f64::NAN; n_obs];
    let mut etas = Vec::with_capacity(groups.len());
    let mut unconverged = 0u32;
    let mut prev = DVector::zeros(n_eta);
    let residual_cov = model.residual_cov_at(params);

    for (k, group) in groups.iter().enumerate() {
        let before = &groups[..k];
        let subj: Cow<'_, Subject> = if options.seqmap_censor_covariates {
            let t_cut = last_time(subject, before).unwrap_or_else(|| first_record_time(subject));
            Cow::Owned(censor_covariates_after(subject, t_cut))
        } else {
            Cow::Borrowed(subject)
        };
        let eta = if k == 0 || n_eta == 0 {
            DVector::zeros(n_eta)
        } else {
            let mut keep: Vec<usize> = before.iter().flatten().copied().collect();
            keep.sort_unstable();
            let fit_subject = subject_with_obs(&subj, &keep);
            let init = warm.get(k).unwrap_or(&prev);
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
            ebe.eta
        };
        let ipreds =
            crate::pk::compute_predictions_with_tv(model, &subj, &params.theta, eta.as_slice());
        let row_terms = conditional_obs_neg2ll_terms(
            model,
            &subj,
            &params.theta,
            &ipreds,
            eta.as_slice(),
            &params.sigma.values,
            residual_cov,
        );
        for &j in group {
            forecast[j] = ipreds.get(j).copied().unwrap_or(f64::NAN);
            terms[j] = row_terms.get(j).copied().unwrap_or(f64::NAN);
        }
        prev = eta.clone();
        etas.push(eta);
    }

    let sum: f64 = terms.iter().sum();
    let ofv = if sum.is_finite() {
        sum
    } else {
        SUBJECT_SENTINEL_NLL
    };
    SubjectEval {
        ofv,
        forecast,
        terms,
        etas,
        unconverged,
    }
}

/// Evaluate every subject at `params`, warm-starting each (subject, group) MAP from
/// `warm` and leaving the solved `η̂_<k` there for the next call. The population OFV is
/// summed in subject order so it does not depend on the rayon worker count (#703).
pub(crate) fn seqmap_population(
    model: &CompiledModel,
    population: &Population,
    groups: &[Vec<Vec<usize>>],
    params: &ModelParameters,
    options: &FitOptions,
    warm: &mut [Vec<DVector<f64>>],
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
/// error. `fit()` refuses the error up front (`check_model_options`), so the driver only
/// sees `Ok`.
pub(crate) fn population_groups(
    population: &Population,
    options: &FitOptions,
) -> Result<Vec<Vec<Vec<usize>>>, String> {
    population
        .subjects
        .iter()
        .map(|s| seqmap_groups(s, &options.seqmap_group))
        .collect()
}

/// The per-observation forecast table of a SEQMAP evaluation, for `FitResult::seqmap`.
pub(crate) fn seqmap_result(
    population: &Population,
    groups: &[Vec<Vec<usize>>],
    evals: &[SubjectEval],
    options: &FitOptions,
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
            SeqMapSubject {
                id: s.id.clone(),
                obs_time,
                dv: s.observations.clone(),
                group,
                forecast_ipred: e.forecast.clone(),
                ofv_term: e.terms.clone(),
                group_etas: e.etas.iter().map(|v| v.iter().copied().collect()).collect(),
            }
        })
        .collect();
    SeqMapResult {
        group_rule: options.seqmap_group.clone(),
        censor_covariates: options.seqmap_censor_covariates,
        subjects,
    }
}

/// Evaluate SEQMAP cold (no warm starts) at `params`: the deterministic evaluation the
/// fit reports, and what `fit()` re-runs to build `FitResult::seqmap`, so the table and
/// the OFV come from the same solves.
pub(crate) fn evaluate_cold(
    model: &CompiledModel,
    population: &Population,
    params: &ModelParameters,
    options: &FitOptions,
) -> Result<(f64, SeqMapResult), String> {
    let groups = population_groups(population, options)?;
    let mut warm = vec![Vec::new(); population.subjects.len()];
    let (ofv, evals) = seqmap_population(model, population, &groups, params, options, &mut warm);
    Ok((ofv, seqmap_result(population, &groups, &evals, options)))
}

/// The diagnostic code of every SEQMAP scope refusal.
pub(crate) const E_SEQMAP_UNSUPPORTED: &str = "E_SEQMAP_UNSUPPORTED";

/// Model features SEQMAP v1 does not score, refused up front rather than mis-scored. Each
/// reason names the feature and why; `None` when the model is in scope. Empty unless the
/// chain runs SEQMAP.
pub(crate) fn unsupported_model_reasons(
    model: &CompiledModel,
    options: &FitOptions,
) -> Vec<String> {
    if !options
        .method_chain()
        .contains(&crate::types::EstimationMethod::SeqMap)
    {
        return Vec::new();
    }
    let mut out = Vec::new();
    let mut refuse = |feature: &str, why: &str| {
        out.push(format!("method = seqmap does not support {feature}: {why}"));
    };
    if model.n_kappa > 0 {
        refuse(
            "inter-occasion variability (kappa)",
            "forecasting a new occasion needs its kappa set to zero, which is not implemented yet",
        );
    }
    if model.has_nested_levels() {
        refuse(
            "nested random-effect levels",
            "the sequential MAP fits would re-partition the levels on every truncation",
        );
    }
    if model.mixture.is_some() {
        refuse(
            "[mixture] models",
            "the forecast would need a class-weighted MAP",
        );
    }
    #[cfg(feature = "survival")]
    if !model.endpoints.is_empty() {
        refuse(
            "non-Gaussian endpoints (TTE / categorical)",
            "the forecast score is the Gaussian residual term",
        );
    }
    if model.is_sde() {
        refuse(
            "a [diffusion] block",
            "the EKF likelihood is not a point-forecast score",
        );
    }
    if !model.residual_correlations.is_empty() || model.residual_serial.is_some() {
        refuse(
            "correlated residual errors (block_sigma / correlation)",
            "the forecast score is evaluated row by row",
        );
    }
    if model.frem_config.is_some() {
        refuse(
            "FREM covariate observations",
            "they are not forecastable samples",
        );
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
    if !matches!(
        options.optimizer,
        crate::types::Optimizer::Auto | crate::types::Optimizer::Bobyqa
    ) {
        refuse(
            "the requested optimizer",
            "SEQMAP runs BOBYQA (optimizer = auto or bobyqa)",
        );
    }
    out
}

/// [`unsupported_model_reasons`] as `E_SEQMAP_UNSUPPORTED` diagnostics, for
/// `check_model_options`.
pub(crate) fn check_seqmap_model(
    model: &CompiledModel,
    options: &FitOptions,
) -> Vec<crate::diagnostics::Diagnostic> {
    unsupported_model_reasons(model, options)
        .into_iter()
        .map(|r| {
            crate::diagnostics::Diagnostic::error(E_SEQMAP_UNSUPPORTED, &r)
                .with_block("fit_options")
        })
        .collect()
}

/// The data side of the scope check: a `seqmap_group` column that some subject lacks.
pub(crate) fn check_seqmap_data(
    population: &Population,
    options: &FitOptions,
) -> Vec<crate::diagnostics::Diagnostic> {
    if !options
        .method_chain()
        .contains(&crate::types::EstimationMethod::SeqMap)
    {
        return Vec::new();
    }
    match population_groups(population, options) {
        Ok(_) => Vec::new(),
        Err(e) => vec![
            crate::diagnostics::Diagnostic::error(E_SEQMAP_UNSUPPORTED, &e)
                .with_block("fit_options"),
        ],
    }
}

/// The refusal of a standalone post-hoc step (`run_covariance`, `run_sir`) on a SEQMAP
/// fit: both differentiate or resample the FOCE marginal, which is not the objective a
/// SEQMAP fit minimised, so their answer would describe some other estimator.
pub(crate) fn refuse_posthoc_on_seqmap(
    fit: &crate::types::FitResult,
    step: &str,
) -> Result<(), crate::diagnostics::EngineError> {
    if fit.method != crate::types::EstimationMethod::SeqMap {
        return Ok(());
    }
    Err(crate::diagnostics::EngineError::from_diagnostic(
        crate::diagnostics::Diagnostic::error(
            E_SEQMAP_UNSUPPORTED,
            format!(
                "{step} does not apply to a method = seqmap fit: it scores the FOCE marginal \
                 likelihood, and SEQMAP's sequential-forecast objective is not a likelihood."
            ),
        ),
    ))
}

/// Step, in the packed `log L_ii` coordinate, of the post-fit probe that asks whether
/// the forecasts constrain an `ω` at all (≈ ±20% on the variance).
const FLAT_OMEGA_STEP: f64 = 0.1;

/// The SEQMAP outer loop: BOBYQA over the free packed coordinates of `init_params`.
///
/// `outer_maxiter = 0` evaluates at the initial estimates. The reported OFV is a cold
/// evaluation at the final estimates; the reported EBEs are the full-data posthoc EBEs
/// (`final_inner_solve`), which the sdtab and diagnostics read. No covariance step is
/// run.
pub fn run_seqmap(
    model: &CompiledModel,
    population: &Population,
    init_params: &ModelParameters,
    options: &FitOptions,
) -> OuterResult {
    let mut warnings = Vec::new();
    let groups = population_groups(population, options).unwrap_or_else(|e| {
        warnings.push(format!("{e}; falling back to seqmap_group = obs"));
        population
            .subjects
            .iter()
            .map(|s| seqmap_groups(s, &SeqMapGroup::Obs).unwrap_or_default())
            .collect()
    });

    let PackedStart {
        packed: mut x0,
        bounds,
        fixed,
        moves: _,
    } = pack_with_bounds(init_params);
    clamp_to_bounds(&mut x0, &bounds);
    let free: Vec<usize> = (0..x0.len()).filter(|&i| !fixed[i]).collect();
    let expand = |z: &[f64]| -> Vec<f64> {
        let mut x = x0.clone();
        for (&i, &v) in free.iter().zip(z) {
            x[i] = v;
        }
        x
    };

    struct State {
        warm: Vec<Vec<DVector<f64>>>,
        n_evals: usize,
        best: (f64, Vec<f64>),
    }
    let mut state = State {
        warm: vec![Vec::new(); population.subjects.len()],
        n_evals: 0,
        best: (f64::INFINITY, Vec::new()),
    };
    let objective = |z: &[f64], _grad: Option<&mut [f64]>, st: &mut State| -> f64 {
        if crate::cancel::is_cancelled(&options.cancel) {
            return NONFINITE_OBJECTIVE;
        }
        let params = unpack_params(&expand(z), init_params);
        let (ofv, _) =
            seqmap_population(model, population, &groups, &params, options, &mut st.warm);
        st.n_evals += 1;
        if options.verbose {
            eprintln!("  SEQMAP eval {:>4}: OFV = {ofv:.6}", st.n_evals);
        }
        let ofv = if ofv.is_finite() {
            ofv
        } else {
            NONFINITE_OBJECTIVE
        };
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
        let mut opt = nlopt::Nlopt::new(
            nlopt::Algorithm::Bobyqa,
            n,
            objective,
            nlopt::Target::Minimize,
            state,
        );
        let _ = opt.set_lower_bounds(&lower);
        let _ = opt.set_upper_bounds(&upper);
        let _ = opt.set_initial_step(&bobyqa_initial_step(&lower, &upper));
        let _ = opt.set_maxeval(
            (options.outer_maxiter as u32)
                .saturating_mul(n as u32 + 1)
                .saturating_add(40 * (n as u32 + 1)),
        );
        let _ = opt.set_ftol_rel(options.outer_ftol.unwrap_or(1e-6));
        let _ = opt.set_xtol_rel(options.outer_xtol);
        let mut z = z0.clone();
        let status = opt.optimize(&mut z);
        state = opt.recover_user_data();
        let converged = matches!(
            status,
            Ok((
                nlopt::SuccessState::FtolReached
                    | nlopt::SuccessState::XtolReached
                    | nlopt::SuccessState::Success,
                _
            ))
        );
        if let Ok((nlopt::SuccessState::MaxEvalReached, _)) = status {
            warnings.push(format!(
                "SEQMAP: BOBYQA stopped at its evaluation budget ({} evaluations) before \
                 converging; raise maxiter.",
                state.n_evals
            ));
        }
        let z = if state.best.0.is_finite() && !state.best.1.is_empty() {
            state.best.1.clone()
        } else {
            z
        };
        (z, converged, state.n_evals)
    };

    let x_final = expand(&z_final);
    let params = unpack_params(&x_final, init_params);
    let mut cold_warm = vec![Vec::new(); population.subjects.len()];
    let (ofv, evals) =
        seqmap_population(model, population, &groups, &params, options, &mut cold_warm);
    let unconverged: u32 = evals.iter().map(|e| e.unconverged).sum();
    if unconverged > 0 {
        warnings.push(format!(
            "SEQMAP: {unconverged} sequential MAP fit(s) did not report convergence at the \
             final estimates."
        ));
    }
    let n_sentinel = evals
        .iter()
        .filter(|e| e.ofv >= SUBJECT_SENTINEL_NLL)
        .count();
    if n_sentinel > 0 {
        warnings.push(format!(
            "SEQMAP: {n_sentinel} subject(s) have a forecast whose residual variance could not \
             be evaluated at the final estimates."
        ));
    }
    if options.outer_maxiter > 0 {
        warnings.extend(flat_omega_warnings(
            model,
            population,
            &groups,
            init_params,
            &x_final,
            &fixed,
            ofv,
            options,
        ));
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

    OuterResult {
        packed_estimate: Some(pack_params(&params)),
        params,
        ofv,
        converged,
        n_iterations,
        eta_hats: posthoc.etas,
        h_matrices: posthoc.h_mats,
        kappas: posthoc.kappas,
        covariance_matrix: None,
        covariance_method: None,
        covariance_wall_time_secs: 0.0,
        warnings,
        saem_mu_ref_m_step_evals_saved: None,
        saem_n_subjects_hmc: None,
        saem_mh_accept_tail: None,
        ebe_convergence_warnings: unconverged,
        max_unconverged_subjects: 0,
        total_ebe_fallbacks: 0,
        final_gradient: None,
        final_gradient_source: None,
        sir_fallback_proposal: None,
        impmap_trace: None,
        bayes: None,
        cond_dist: None,
        left_init: None,
        mixture_posteriors: None,
        vi: None,
    }
}

/// Free `ω` diagonals the forecasts do not constrain: a `±FLAT_OMEGA_STEP` move of the
/// packed `log L_ii` changes the SEQMAP OFV by less than `tol` both ways. Such an `ω`
/// sits wherever BOBYQA left it — typically an `η` no forecast is sensitive to.
#[allow(clippy::too_many_arguments)]
fn flat_omega_warnings(
    model: &CompiledModel,
    population: &Population,
    groups: &[Vec<Vec<usize>>],
    init_params: &ModelParameters,
    x: &[f64],
    fixed: &[bool],
    ofv: f64,
    options: &FitOptions,
) -> Vec<String> {
    let tol = flat_omega_tolerance(ofv);
    let kinds = coordinate_kinds(init_params);
    let names = coordinate_names(init_params);
    let mut out = Vec::new();
    for (i, kind) in kinds.iter().enumerate() {
        if fixed[i] || !matches!(kind, PackedCoordKind::OmegaDiagonal) {
            continue;
        }
        let at = |h: f64| {
            let mut xi = x.to_vec();
            xi[i] += h;
            let p = unpack_params(&xi, init_params);
            let mut w = vec![Vec::new(); population.subjects.len()];
            seqmap_population(model, population, groups, &p, options, &mut w).0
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
