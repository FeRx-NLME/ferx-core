//! Model-selection primitives for automated model development (#1177, part of
//! the #1175 search epic): the Delattre-style BIC variants a search ranks on,
//! and the [`Strictness`] predicate that decides whether a candidate fit is
//! *eligible* to be ranked at all.
//!
//! Both operate on a finished [`FitResult`] only, so a search tool can rank a
//! `.fitrx` bundle without the model or data in hand, and ferx-r gets the same
//! answers from the same fields.
//!
//! # BIC variants
//!
//! `FitResult::bic` is the classical `ofv_data + p·ln(n_obs)`. Pharmpy's `iivsearch`
//! and `modelsearch` rank on the Delattre et al. (2014) *mixed* BIC instead,
//! which penalises population parameters of the random-effects class on
//! `ln(n_subjects)` and the rest on `ln(n_obs)` — ranking IIV structures on the
//! observation-count BIC systematically favours the wrong model. [`bic`] offers
//! all four of Pharmpy's variants, with the class tally coming from
//! `FitResult::bic_inputs` (filled by `fit()`).
//!
//! # Strictness
//!
//! `FitResult::converged` is a bool. It is never `true` at an objective that is
//! not a usable number — `NaN`, infinite, or at or above the `1e14` divergence
//! cutoff all demote it, with a `W_NONFINITE_OBJECTIVE` warning saying which
//! (#1303) — but it does not distinguish a genuine optimum from an init stall (#751), a boundary estimate, an ill-conditioned
//! covariance step or a near-singular correlation matrix. Under automation all
//! of those become *model-selection errors*: a candidate that never left its
//! initial estimates is ranked on an OFV that says nothing about the model.
//! [`check_strictness`] evaluates the pyDarwin-style gates and returns the
//! *reasons*, so a search report can say why a candidate was excluded.
#[allow(unused_imports)]
use ferx_model::internal::*;
use ferx_model::math::PortableMath;

use nalgebra::DMatrix;
use serde::{Deserialize, Serialize};

use crate::estimation::parameterization::omega_packed_len;
use crate::types::{
    BicInputs, CompiledModel, CovarianceStatus, FitResult, ModelParameters, WarningCode,
};

/// Which BIC penalty to apply — the four variants of
/// `pharmpy.modeling.calculate_bic`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum BicType {
    /// Delattre et al. (2014): random-class parameters on `ln(n_subjects)`,
    /// fixed-class on `ln(n_obs)`. Pharmpy's default and the one its structural
    /// and IIV searches rank on.
    #[default]
    Mixed,
    /// Free BSV Ω elements only, on `ln(n_subjects)` — Pharmpy's `iivsearch`
    /// criterion for comparing variability structures.
    Iiv,
    /// Every free parameter on `ln(n_subjects)`.
    Random,
    /// Every free parameter on `ln(n_obs)` — identical to `FitResult::bic`.
    Fixed,
}

/// The BIC of a fit under one of the four penalty conventions.
///
/// `FitResult::ofv_data + penalty`: the −2 log L without any prior penalty (#3399), as
/// in `FitResult::bic`. The penalty is:
///
/// | kind     | penalty |
/// |----------|---------|
/// | `Mixed`  | `n_random_class·ln(n_subjects) + n_fixed_class·ln(n_obs)` |
/// | `Iiv`    | `n_omega·ln(n_subjects)` |
/// | `Random` | `n_parameters·ln(n_subjects)` |
/// | `Fixed`  | `n_parameters·ln(n_obs)` |
///
/// with the counts from `FitResult::bic_inputs` and `n_obs` the same record
/// count `FitResult::bic` uses (Gaussian observations plus, under `survival`,
/// time-to-event records). `Fixed` therefore reproduces `FitResult::bic`
/// exactly.
///
/// Returns `NaN` when the fit has no information criterion (`FitResult::bic` is `None`,
/// #2973), or when the tally cannot support the penalty: a hand-built result
/// (all-zero counts with `n_parameters > 0`), or a zero subject / record count under a convention that needs its log. A
/// count of zero never needs a log — every variant is `ofv_data` for a fit with no
/// free parameter, whatever `n_subjects` / `n_obs` say — so the four variants
/// agree on such a fit and `Fixed` stays equal to `FitResult::bic` on it.
pub fn bic(result: &FitResult, kind: BicType) -> f64 {
    let inp = &result.bic_inputs;
    // No likelihood, no information criterion (#2973): a SAEM objective is not one.
    if result.bic.is_none() || inp.n_free() != result.n_parameters {
        return f64::NAN;
    }
    let ln_subj = || {
        if result.n_subjects > 0 {
            Some((result.n_subjects as f64).pln())
        } else {
            None
        }
    };
    let ln_obs = || {
        if inp.n_obs > 0 {
            Some((inp.n_obs as f64).pln())
        } else {
            None
        }
    };
    // `count · ln(n)`, where a class with no members does not need its log
    // to exist.
    let term = |count: usize, ln: &dyn Fn() -> Option<f64>| -> Option<f64> {
        if count == 0 {
            Some(0.0)
        } else {
            ln().map(|l| count as f64 * l)
        }
    };
    let penalty = match kind {
        BicType::Fixed => term(result.n_parameters, &ln_obs),
        BicType::Random => term(result.n_parameters, &ln_subj),
        BicType::Iiv => term(inp.omega, &ln_subj),
        BicType::Mixed => {
            match (term(inp.n_random_class(), &ln_subj), term(inp.n_fixed_class(), &ln_obs)) {
                (Some(r), Some(f)) => Some(r + f),
                _ => None,
            }
        }
    };
    match penalty {
        Some(p) => result.ofv_data + p,
        None => f64::NAN,
    }
}

/// The held mask `n_parameters` and the BIC tally count from (#1065): `held_mask` with
/// every estimated level of a `profile`d block counted as free. The optimizer does not
/// search such a level — the profile solve sets it at every evaluation — but it is
/// estimated from the data all the same, so the profiled and the unprofiled fit of one
/// model must report one count. A level FIX-ed in `template` (one ferx froze, #1891)
/// stays held: it is estimated by neither.
pub(crate) fn counted_held_mask(
    model: &CompiledModel, template: &ModelParameters, held_mask: &[bool],
) -> Vec<bool> {
    let mut out = held_mask.to_vec();
    for i in model.indiv_param_partials.theta_blocks().profiled_theta_indices() {
        if !template.theta_fixed.get(i).copied().unwrap_or(false) {
            if let Some(h) = out.get_mut(i) {
                *h = false;
            }
        }
    }
    out
}

/// Tally the free packed parameters by Delattre class.
///
/// `held_mask` is `packed_fixed_mask(template)` (FIX or structural zero) — the
/// same mask `fit()` counts `n_parameters` from — and is walked segment by segment in
/// `pack_params` order: `θ`, `Ω` (Cholesky lower triangle), `σ`, `Ω_IOV`,
/// mixture Ω overrides, mixture σ overrides, `block_sigma` correlations. Each
/// segment's free entries land in one class, except `θ`, whose entries split on
/// `CompiledModel::theta_eta_linked`.
pub(crate) fn bic_inputs_for(
    model: &CompiledModel, template: &ModelParameters, held_mask: &[bool], n_obs: usize,
) -> BicInputs {
    let n_theta = template.theta.len();
    let n_omega = omega_packed_len(template.omega.dim(), template.omega.diagonal);
    let n_sigma = template.sigma.values.len();
    let n_iov = template.omega_iov.as_ref().map_or(0, |m| omega_packed_len(m.dim(), m.diagonal));
    let (n_mix_omega, n_mix_sigma) = template
        .mixture
        .as_ref()
        .map_or((0, 0), |mix| (mix.omega_override_addr.len(), mix.sigma_override_addr.len()));
    let n_rho = template.residual_correlations.len();
    debug_assert_eq!(
        held_mask.len(),
        n_theta + n_omega + n_sigma + n_iov + n_mix_omega + n_mix_sigma + n_rho,
        "held mask must cover every packed segment"
    );

    let free = |range: std::ops::Range<usize>| -> usize {
        held_mask.get(range).map_or(0, |seg| seg.iter().filter(|&&h| !h).count())
    };
    let mut out = BicInputs {
        n_obs,
        sigma_random: model.residual_error_eta.is_some(),
        ..BicInputs::default()
    };
    for (i, &held) in held_mask.iter().take(n_theta).enumerate() {
        if held {
            continue;
        }
        if model.theta_eta_linked.get(i).copied().unwrap_or(false) {
            out.theta_random += 1;
        } else {
            out.theta_fixed += 1;
        }
    }
    let mut cursor = n_theta;
    out.omega += free(cursor..cursor + n_omega);
    cursor += n_omega;
    out.sigma += free(cursor..cursor + n_sigma);
    cursor += n_sigma;
    out.kappa += free(cursor..cursor + n_iov);
    cursor += n_iov;
    out.omega += free(cursor..cursor + n_mix_omega);
    cursor += n_mix_omega;
    out.sigma += free(cursor..cursor + n_mix_sigma);
    cursor += n_mix_sigma;
    out.sigma += free(cursor..cursor + n_rho);
    out
}

/// The gates a candidate fit must pass before its criterion is trusted.
///
/// `Default` is the pyDarwin posture: require convergence, do not require a
/// covariance step, reject a condition number above 1000 or a parameter
/// correlation above 0.95 or a θ relative standard error above 1000 % *when a
/// covariance matrix is present*, reject boundary estimates and init stalls.
/// The RSE bound is ferx's addition to the pyDarwin posture (#1557). [`Strictness::none`] turns every gate
/// off for a "rank everything, report everything" run.
///
/// The three threshold gates are evaluated only when their input exists — a fit
/// without a covariance matrix has no condition number to test. Combine them
/// with `require_covariance` to make them mandatory; on their own they report
/// the untestable case in [`StrictnessVerdict::skipped`] rather than failing
/// or silently passing it.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct Strictness {
    /// Fail a fit with `converged == false`. This already covers an internal
    /// runaway-guard hit, which demotes `converged` (#1118), and an objective
    /// that is `NaN`, infinite or at or above the `1e14` divergence cutoff, which
    /// demotes it too (#1303) — so a candidate whose OFV is not a real number is
    /// excluded by this gate rather than ranked on it.
    pub require_converged: bool,
    /// Fail unless the covariance step ran and produced uncertainty:
    /// `CovarianceStatus::Computed`, or `SirFallback` — the FD Hessian was not
    /// positive-definite but SIR delivered credible intervals, which is the
    /// uncertainty the user configured that fallback to produce. A fallback
    /// whose importance weights collapsed onto a single draw (Kish effective
    /// sample size below [`MIN_SIR_FALLBACK_ESS`]) delivered none — every
    /// interval has zero width — and fails like a failed step. A SIR-fallback
    /// fit stores no covariance matrix, so the condition-number and correlation
    /// gates then report `skipped` rather than a verdict.
    pub require_covariance: bool,
    /// Fail when `FitResult::cov_condition_number` (largest over smallest
    /// eigenvalue of the free-parameter correlation matrix) exceeds this.
    /// pyDarwin's default is 1000.
    ///
    /// While this gate or [`max_correlation`](Self::max_correlation) is
    /// enabled, a fit whose covariance step had to floor a Hessian eigenvalue
    /// (the `covariance_regularized` warning) also fails: the floor replaces
    /// the very direction these thresholds exist to find, so the matrix they
    /// would read no longer shows it (#1512).
    pub max_condition_number: Option<f64>,
    /// Fail when any off-diagonal of the covariance matrix's correlation form
    /// exceeds this in absolute value ([`max_abs_correlation`]: the whole
    /// matrix, on the natural θ / Ω / σ scale). pyDarwin's default is 0.95.
    /// Also fails a regularized covariance step — see
    /// [`max_condition_number`](Self::max_condition_number).
    pub max_correlation: Option<f64>,
    /// Fail when any free θ's relative standard error, `100·SE/|θ|`, exceeds
    /// this percentage — the RSE the `InflatedRse` warning reports, read by the
    /// same function, so the gate and the warning agree on which θ have one (a
    /// θ with `|θ| ≤ 1e-12` or a non-finite SE has none). θ only; Ω and σ are
    /// not read. Default 1000: far above the warning's 50 %, so it excludes a
    /// non-identified candidate — a collapsed peripheral whose covariance step
    /// did not floor, with a well-conditioned matrix and RSEs in the tens of
    /// thousands of percent (#1557) — not one that is merely imprecise.
    ///
    /// Also fails a regularized covariance step — see
    /// [`max_condition_number`](Self::max_condition_number): a floored SE
    /// understates the true one, so an RSE read from it could pass a fit it
    /// should not.
    pub max_rse_pct: Option<f64>,
    /// Fail a fit with a θ pinned to a declared bound — the predicate
    /// `bootstrap`'s `skip_estimate_near_boundary` applies
    /// ([`estimate_near_boundary`]).
    pub reject_on_boundary: bool,
    /// Fail a fit that never left its initial estimates ([`stalled_at_init`]).
    ///
    /// A candidate warm-started from its parent's final estimates (or a refit
    /// of a stored winner) legitimately converges within the tolerance of where
    /// it began. The NLopt outer loop tells that apart from a stall by restarting
    /// from a perturbation of the start it did not leave and checking that it
    /// converges back (`FitResult::stationary_start`, #2506), so such a fit
    /// passes this gate. Results without that verification — another estimator,
    /// a restart with no budget left or an inconclusive one, an older `.fitrx`
    /// bundle — are judged by displacement alone, which assumes a **cold
    /// start**; turn the gate off for a warm-started search over those and rely
    /// on `require_converged`.
    pub reject_init_stall: bool,
}

impl Default for Strictness {
    fn default() -> Self {
        Self {
            require_converged: true,
            require_covariance: false,
            max_condition_number: Some(1000.0),
            max_correlation: Some(0.95),
            max_rse_pct: Some(1000.0),
            reject_on_boundary: true,
            reject_init_stall: true,
        }
    }
}

impl Strictness {
    /// Every gate off: [`check_strictness`] passes any fit.
    pub fn none() -> Self {
        Self {
            require_converged: false,
            require_covariance: false,
            max_condition_number: None,
            max_correlation: None,
            max_rse_pct: None,
            reject_on_boundary: false,
            reject_init_stall: false,
        }
    }
}

/// The outcome of [`check_strictness`]: whether the fit passed, and the named
/// reason for every gate it failed or that could not be evaluated.
#[derive(Debug, Clone, PartialEq, Eq, Default, Serialize, Deserialize)]
pub struct StrictnessVerdict {
    /// `failures.is_empty()`.
    pub passed: bool,
    /// One entry per failed gate, in [`Strictness`] field order, each naming the
    /// gate and the value that tripped it.
    pub failures: Vec<String>,
    /// Gates that were enabled but had no input to test on this fit (no
    /// covariance matrix, no initial estimates on a hand-built result). Not failures,
    /// but a search report should show them.
    pub skipped: Vec<String>,
}

/// Evaluate every enabled gate of `s` against `result`.
pub fn check_strictness(result: &FitResult, s: &Strictness) -> StrictnessVerdict {
    let mut v = StrictnessVerdict::default();

    if s.require_converged && !result.converged {
        v.failures.push("did not converge (`converged = false`)".to_string());
    }

    if s.require_covariance {
        let reason = match result.covariance_status {
            CovarianceStatus::Computed if result.covariance_matrix.is_some() => None,
            CovarianceStatus::Computed => {
                Some("covariance step reported computed but stored no matrix".to_string())
            }
            CovarianceStatus::NotRequested => {
                Some("covariance step not requested (`covariance = false`)".to_string())
            }
            CovarianceStatus::Failed => Some("covariance step failed".to_string()),
            // Accepted when the user opted into SIR as the uncertainty source
            // for a non-PD Hessian and it delivered — which a run whose
            // weights collapsed onto one draw did not, whatever `Ok` it
            // returned.
            CovarianceStatus::SirFallback => match result.sir_ess {
                Some(ess) if ess.is_finite() && ess >= MIN_SIR_FALLBACK_ESS => None,
                Some(ess) => Some(format!(
                    "SIR fallback collapsed: effective sample size {ess:.2} is below \
                     {MIN_SIR_FALLBACK_ESS} (every credible interval has zero width)"
                )),
                None => Some(
                    "SIR fallback recorded no effective sample size to judge it by".to_string(),
                ),
            },
        };
        if let Some(r) = reason {
            v.failures.push(r);
        }
    }

    if let Some(max_cn) = s.max_condition_number {
        match result.cov_condition_number {
            Some(cn) if cn.is_nan() => {
                v.failures.push("condition number is NaN".to_string());
            }
            Some(cn) if cn > max_cn => {
                v.failures.push(format!("condition number {cn:.4e} exceeds {max_cn:.4e}"));
            }
            Some(_) => {}
            None => v.skipped.push(
                "condition number: no covariance matrix (covariance step not run or failed)"
                    .to_string(),
            ),
        }
    }

    if let Some(max_r) = s.max_correlation {
        match max_abs_correlation_indexed(result) {
            Some((r, a, b)) if r > max_r => {
                // The correlation is natural-scale, so is its pair's name (#3241). Where
                // `natural_coordinate_names` cannot name every coordinate — a multi-η/κ
                // layout the result does not record, or override values without
                // descriptors; `fit()` records both — the packed name is kept. The pair is
                // joined by `and`: a natural name may itself contain ` ~ `.
                let n = result.covariance_matrix.as_ref().map_or(0, |c| c.nrows());
                let names = crate::io::output::natural_coordinate_names(result)
                    .unwrap_or_else(|| crate::io::output::packed_param_names(result, n));
                let name = |k: usize| {
                    names.get(k).cloned().unwrap_or_else(|| format!("packed coordinate {k}"))
                };
                v.failures.push(format!(
                    "parameter correlation |r| = {r:.4} exceeds {max_r:.4} ({} and {})",
                    name(a),
                    name(b)
                ));
            }
            Some(_) => {}
            None => v.skipped.push(correlation_skip_reason(result).to_string()),
        }
    }

    if let Some(max_rse) = s.max_rse_pct {
        match &result.se_theta {
            Some(se) => {
                let hits = theta_rses_above(
                    &result.theta,
                    &result.theta_fixed,
                    &result.theta_names,
                    se,
                    max_rse,
                );
                if !hits.is_empty() {
                    let list: Vec<String> =
                        hits.iter().map(|(n, _, _, rse)| format!("{n} ({rse:.1}%)")).collect();
                    v.failures.push(format!(
                        "relative standard error exceeds {max_rse:.1}%: {}",
                        list.join(", ")
                    ));
                }
            }
            None => v.skipped.push(
                "relative standard error: no standard errors (covariance step not run or failed)"
                    .to_string(),
            ),
        }
    }

    // #1512: the condition-number and correlation gates above read the covariance matrix, and on a fit whose Hessian
    // eigenvalue floor fired that matrix is not the inverse of the fit's Hessian. The floor
    // replaces a direction of near-zero (or negative) curvature with a finite one, so a
    // collapsed compartment — V2 → 0 with Q free — leaves no |r| = 1 and no large
    // condition number behind for the thresholds to find: measured on warfarin's one-
    // peripheral candidate, correlation-matrix condition number 2.98 and max |r| 0.35 next to
    // a TVQ RSE of 293519%. The floor fires only on an indefinite Hessian or one with
    // `λ_min < max(1e-10·λ_max, 1e-12)` (`invert_psd_with_floor`) — the analogue of NONMEM's "R matrix algorithmically singular" —
    // so it fails here whenever either matrix-reading gate is enabled, rather than passing on
    // numbers the floor manufactured.
    //
    // At every severity, `minor` included: the grade measures how far the floor moved the
    // *reported* variances, not whether the Hessian is singular. A `minor` grade needs a
    // variance inflation ≤ 1.02, i.e. the floored direction's `q_k²/floor` is ≤ 2% of every
    // reported variance it loads on. With the relative `floor = 1e-10·λ_max` and some `q_k² ≥ 1/n_free`,
    // that puts a reported variance ≥ ~5e11/(n_free·λ_max) — a parameter determined ~1e10×
    // worse than the best direction — so even a `minor` floor sits on a non-identified model.
    //
    // The RSE gate reads the same matrix's diagonal, and a floored SE understates the true one
    // (the floor raises the near-zero eigenvalue the variance divides by), so it triggers
    // this failure too.
    if (s.max_condition_number.is_some() || s.max_correlation.is_some() || s.max_rse_pct.is_some())
        && covariance_regularized(result)
    {
        v.failures.push(
            "covariance matrix regularized: the Hessian had a direction of negative or \
             near-zero curvature that the covariance step's eigenvalue floor replaced, so the \
             condition number, correlations and standard errors read from it describe the \
             floored matrix, not \
             the fit (see the `covariance_regularized` warning)"
                .to_string(),
        );
    }

    if s.reject_on_boundary {
        if let Some(entry) =
            result.warnings_structured.iter().find(|w| w.category == WarningCode::BoundaryEstimate)
        {
            let names: Vec<String> = entry
                .details
                .as_ref()
                .and_then(|d| d.get("parameters"))
                .and_then(|p| p.as_array())
                .map(|arr| {
                    arr.iter()
                        .filter_map(|p| p.get("parameter").and_then(|n| n.as_str()))
                        .map(str::to_string)
                        .collect()
                })
                .unwrap_or_default();
            let what = if names.is_empty() { entry.message.clone() } else { names.join(", ") };
            v.failures.push(format!("estimate pinned to a declared bound: {what}"));
        }
    }

    if s.reject_init_stall {
        match stalled_at_init(result) {
            Some(true) => v.failures.push(format!(
                "stalled at the initial estimates: no free parameter moved more than \
                 {:.0}% of its initial value (#751)",
                INIT_STALL_REL_TOL * 100.0
            )),
            Some(false) => {}
            None => v.skipped.push(
                "init stall: result carries no initial estimates (or no optimizer verdict) \
                 to compare against"
                    .to_string(),
            ),
        }
    }

    v.passed = v.failures.is_empty();
    v
}

/// Free (non-fixed) θ whose relative standard error ([`crate::io::output::rse_pct`], the
/// figure every fit table prints, #3241) exceeds `threshold_pct`, as
/// `(name, estimate, se, rse_pct)`. A θ with `|θ| ≤ 1e-12` or a non-finite SE has no
/// finite RSE and is never listed. The one definition behind both the `InflatedRse`
/// warning and [`Strictness::max_rse_pct`].
pub(crate) fn theta_rses_above(
    theta: &[f64], theta_fixed: &[bool], theta_names: &[String], se: &[f64], threshold_pct: f64,
) -> Vec<(String, f64, f64, f64)> {
    let mut hits = Vec::new();
    for (i, &est) in theta.iter().enumerate() {
        if theta_fixed.get(i).copied().unwrap_or(false) {
            continue;
        }
        let se_i = se.get(i).copied().unwrap_or(f64::NAN);
        let rse = crate::io::output::rse_pct(est, se_i);
        if rse.is_finite() && rse > threshold_pct {
            let name = theta_names.get(i).cloned().unwrap_or_else(|| format!("THETA{}", i + 1));
            hits.push((name, est, se_i, rse));
        }
    }
    hits
}

/// Whether any θ estimate is pinned to a declared optimizer bound — the
/// predicate behind `bootstrap`'s `skip_estimate_near_boundary` filter and
/// [`Strictness::reject_on_boundary`].
///
/// Reads the fit's own `BoundaryEstimate` warning, so it agrees with what the
/// user was told. A hit on an *internal* guard (the implicit θ caps, the Ω/σ
/// safety limits) is reported as `ParameterAtRunawayGuard` instead and demotes
/// `converged` (#1118); it is not a boundary estimate in this sense.
pub fn estimate_near_boundary(result: &FitResult) -> bool {
    result.warnings_structured.iter().any(|w| w.category == WarningCode::BoundaryEstimate)
}

/// Whether the covariance step's Hessian eigenvalue floor fired on this fit (#1512).
///
/// Reads the fit's own eigenvalue-floor warning, which the covariance step emits exactly
/// when it clipped an eigenvalue (and never under `covariance_method = s`, whose `S⁻¹` does
/// not use the floored `R`), so it agrees with what the user was told. The category alone is
/// not enough: `CovarianceRegularized` also carries the non-finite cross-partial note, which
/// floors nothing, so the floor message is recognised by its pinned opening token.
fn covariance_regularized(result: &FitResult) -> bool {
    result.warnings_structured.iter().any(|w| {
        w.category == WarningCode::CovarianceRegularized
            && w.message.starts_with(crate::estimation::cov_diagnostics::REGULARIZED_PREFIX)
    })
}

/// Kish effective sample size below which a SIR *fallback* counts as having
/// delivered no uncertainty for [`Strictness::require_covariance`]: fewer than
/// two effective draws means the resample is one point repeated, and every
/// credible interval it reports has zero width. (SIR itself returns `Ok` with a
/// single finite weight and only prints the ESS under `verbose`.)
pub const MIN_SIR_FALLBACK_ESS: f64 = 2.0;

/// Relative displacement below which a free parameter counts as "still at its
/// initial value" for the natural-scale fallback of [`stalled_at_init`].
///
/// The optimizer's own `INIT_ESCAPE_STEP_S` test (#751) is a ~1 % move in its
/// *scaled packed* space, where a log-packed coordinate is normalised by
/// `|ln θ₀|`; on the natural scale that is roughly a `|ln θ₀|` % move, so the
/// two readings can disagree on a borderline fit (V₀ = 100 → 103 is a stall to
/// the optimizer and a move here). The optimizer's verdict is therefore
/// preferred whenever the result carries it (`FitResult::left_init`); this
/// tolerance only judges results that do not.
pub const INIT_STALL_REL_TOL: f64 = 1e-2;

/// Whether the fit never left its initial estimates — the #751 signature, a
/// fit whose OFV is the OFV *of the initial estimates* and says nothing about
/// the model — surfaced as a named predicate on the result.
///
/// A fit with no free parameter at all (`n_parameters == 0`) cannot stall and
/// reports `Some(false)`. Otherwise it reads `FitResult::left_init`, the outer
/// optimizer's own escape test over every packed coordinate, when the fit
/// recorded one. Otherwise (an older `.fitrx` bundle, an estimator that does
/// not run the test) it compares the estimates against the initial values:
/// stalled when no free θ, Ω or σ moved by more than [`INIT_STALL_REL_TOL`]
/// of its initial value (or by more than that tolerance in absolute terms when
/// the initial value is exactly zero, the identity-packed case). Fixed
/// parameters are ignored. IOV κ, mixture-override and `block_sigma`
/// coordinates are not compared (the result carries no initials for them), so
/// a fit whose only free coordinates live there and that recorded no
/// optimizer verdict is `None` rather than a guess.
///
/// A fit whose optimizer verdict says it did not move, but whose start it also
/// verified to be an optimum (`FitResult::stationary_start`, #2506), is **not**
/// stalled: that is a warm start at an optimum — a bootstrap
/// sample or a refit from a previous fit's estimates — and its objective is the
/// optimum's. Only the optimizer reading can tell the two apart; the
/// natural-scale fallback below is relative to where the fit *started*, which
/// for a warm-started candidate is not the model file — see
/// [`Strictness::reject_init_stall`].
///
/// `None` when the result carries nothing to judge by: no comparable initial
/// estimates (a hand-built result, or shape-mismatched vectors), or free coordinates only in segments it has no
/// initials for.
pub fn stalled_at_init(result: &FitResult) -> Option<bool> {
    // Nothing free cannot stall. `n_parameters` counts every packed segment,
    // unlike the θ/Ω/σ masks below — and the optimizer's own test reads "did
    // not move" on an empty vector, so this has to come first.
    if result.n_parameters == 0 {
        return Some(false);
    }
    let shapes_ok = result.theta_init.len() == result.theta.len()
        && result.sigma_init.len() == result.sigma.len()
        && result.omega_init.shape() == result.omega.shape()
        && !(result.theta.is_empty() && result.sigma.is_empty() && result.omega.is_empty());
    if !shapes_ok {
        return None;
    }
    if let Some(left) = result.left_init {
        // A start the optimizer verified to be an optimum is a warm start, not a
        // stall (#2506).
        return Some(!left && !result.stationary_start);
    }
    let moved = |x: f64, x0: f64| -> bool {
        let d = (x - x0).abs();
        if x0 == 0.0 {
            d > INIT_STALL_REL_TOL
        } else {
            d > INIT_STALL_REL_TOL * x0.abs()
        }
    };
    let is_fixed = |mask: &[bool], i: usize| mask.get(i).copied().unwrap_or(false);

    let mut saw_free = false;
    let mut any_moved = false;
    for (i, (&x, &x0)) in result.theta.iter().zip(&result.theta_init).enumerate() {
        if !is_fixed(&result.theta_fixed, i) {
            saw_free = true;
            any_moved |= moved(x, x0);
        }
    }
    for (i, (&x, &x0)) in result.sigma.iter().zip(&result.sigma_init).enumerate() {
        if !is_fixed(&result.sigma_fixed, i) {
            saw_free = true;
            any_moved |= moved(x, x0);
        }
    }
    let n = result.omega.nrows();
    for i in 0..n {
        for j in 0..=i {
            // Block-Ω FIX semantics: an element is held when either eta is.
            if is_fixed(&result.omega_fixed, i) || is_fixed(&result.omega_fixed, j) {
                continue;
            }
            saw_free = true;
            any_moved |= moved(result.omega[(i, j)], result.omega_init[(i, j)]);
        }
    }
    if !saw_free {
        // Free coordinates exist (`n_parameters > 0`) but only in segments
        // with no recorded initials: nothing to judge by.
        return None;
    }
    Some(!any_moved)
}

/// Largest absolute off-diagonal entry of [`parameter_correlation`], over every
/// coordinate with a usable variance (θ, Ω, σ alike — pyDarwin's and Pharmpy's
/// `check_high_correlations` read the whole matrix, unlike the θ-only
/// `HighCorrelation` warning).
///
/// Read on the **natural** scale, which is what those tools see in a NONMEM
/// `.cor`, and with every coordinate the covariance step held left out (a
/// block's `L_ii` held on the guard keeps a positive natural variance through
/// its free `L_ij`, and would otherwise report a correlation near ±1 that is an
/// artifact of the hold, #3605).
///
/// `None` without a covariance matrix, when a block Ω/κ cannot be put on the
/// natural scale (see [`natural_scale_covariance`]), or with fewer than two
/// usable coordinates.
pub fn max_abs_correlation(result: &FitResult) -> Option<f64> {
    max_abs_correlation_indexed(result).map(|(r, _, _)| r)
}

/// The fit's parameter correlation matrix on the natural scale (#3605): entry
/// `(i, j)` is `c_ij / (√c_ii √c_jj)` of [`natural_scale_covariance`], indexed
/// like `FitResult::covariance_matrix`.
///
/// A row and column are `NaN` where the coordinate is not estimated: the
/// covariance step held it (`FitResult::cov_fixed` when it matches the matrix,
/// otherwise a zero variance in the stored matrix), or its natural
/// variance is not positive and finite. A held coordinate is `NaN` even where
/// the transform gives it a positive variance. Packed and natural block
/// coordinates share one column-major lower-triangle order, so a held packed
/// `L_ii` marks its own `ω_ii`, the slot whose `se_omega` is `0.0`. Usable
/// diagonals are exactly `1.0`; off-diagonals are clipped to `[-1, 1]`.
///
/// For a fit with a `block_omega` or block κ this differs from the correlation
/// of the stored (packed, Cholesky-scale) matrix. `None` where
/// [`natural_scale_covariance`] is `None`.
pub fn parameter_correlation(result: &FitResult) -> Option<DMatrix<f64>> {
    let cov = natural_scale_covariance(result)?;
    let packed = result.covariance_matrix.as_ref()?;
    let n = cov.nrows();
    // The same zero-diagonal test `apply_held_at_bound` and `cov_fixed_mask` use.
    let held = |i: usize| match result.cov_fixed.get(i) {
        Some(&h) if result.cov_fixed.len() == n => h,
        _ => crate::estimation::parameterization::step_held(Some(packed), i),
    };
    let sd: Vec<Option<f64>> = (0..n)
        .map(|i| {
            let v = cov[(i, i)];
            (!held(i) && v > 0.0 && v.is_finite()).then(|| v.sqrt())
        })
        .collect();
    Some(DMatrix::from_fn(n, n, |a, b| match (sd[a], sd[b]) {
        (Some(_), Some(_)) if a == b => 1.0,
        // sqrt·sqrt rather than sqrt(product): no overflow on extreme variances.
        (Some(sa), Some(sb)) => (cov[(a, b)] / (sa * sb)).clamp(-1.0, 1.0),
        _ => f64::NAN,
    }))
}

/// Why [`max_abs_correlation`] is `None`, for the `max_correlation` gate's skip
/// line: one sentence per cause, so each names only what is true of the fit.
fn correlation_skip_reason(result: &FitResult) -> &'static str {
    if result.covariance_matrix.is_none() {
        "parameter correlation: no covariance matrix (covariance step not run or failed)"
    } else if natural_scale_covariance(result).is_none() {
        "parameter correlation: a block Ω/κ cannot be put on the natural scale (the result \
         does not record the block layout, the block is not positive definite, or it does not \
         fit the covariance matrix)"
    } else {
        "parameter correlation: fewer than two estimated parameters with a positive variance"
    }
}

/// The fit's covariance matrix with every `block_omega` / block-κ segment
/// mapped from the packed Cholesky coordinates onto the natural `ω_ij` by the
/// delta method (`J C Jᵀ`, the same Jacobian the reported `se_omega` uses),
/// every other coordinate left as stored.
///
/// The untouched coordinates are each a monotone function of exactly one
/// packed coordinate (`θ = exp(x)` or identity, `σ = exp(x)`, `ω_ii = L_ii²`,
/// a `block_sigma` Fisher-z `ρ`), whose Jacobian is diagonal and cancels out
/// of a correlation — so for a fit with no block Ω this is the stored matrix
/// and the correlations are already natural-scale. The variances of those
/// coordinates stay on the packed scale (the variance of `ln σ`, not of `σ`).
///
/// Which segments are blocks is read from `FitResult::omega_is_diagonal` /
/// `kappa_is_diagonal`, never inferred from the matrix size (the packed
/// vector also carries mixture-override and `block_sigma` coordinates, and a
/// guessed layout would embed the Jacobian over the wrong coordinates). Where
/// a layout is not recorded (a hand-built result, a `.fitrx` written before
/// the field existed) an Ω/κ whose off-diagonals are all exactly zero is
/// returned as stored, which is exact there (its Jacobian is diagonal); one
/// with a non-zero off-diagonal gives `None` (#3605). So does a block whose
/// Cholesky factor fails, a block κ behind an Ω of unrecorded layout (its
/// offset is unknown), and a block that straddles the end of the matrix.
/// `None` without a covariance matrix.
pub fn natural_scale_covariance(result: &FitResult) -> Option<DMatrix<f64>> {
    let cov = result.covariance_matrix.as_ref()?;
    let n = cov.nrows().min(cov.ncols());
    let cov = cov.view((0, 0), (n, n));
    let n_theta = result.theta_names.len();
    let n_sigma = result.sigma_names.len();

    let mut j = DMatrix::<f64>::identity(n, n);
    let mut transformed = false;
    // A block past the matrix's end is not in it (nothing to transform); one that
    // straddles the end cannot be transformed.
    let mut embed = |start: usize, block: DMatrix<f64>| -> Option<()> {
        let len = block.nrows();
        if start + len > n {
            return (start >= n).then_some(());
        }
        j.view_mut((start, start), (len, len)).copy_from(&block);
        transformed = true;
        Some(())
    };
    if let Some(block) = block_jacobian(&result.omega, result.omega_is_diagonal)? {
        embed(n_theta, block)?;
    }
    if let Some(iov) = result.omega_iov.as_ref() {
        if let Some(block) = block_jacobian(iov, result.kappa_is_diagonal)? {
            let n_omega = omega_packed_len(result.omega.nrows(), result.omega_is_diagonal?);
            embed(n_theta + n_omega + n_sigma, block)?;
        }
    }
    if !transformed {
        return Some(cov.into_owned());
    }
    Some(&j * cov * j.transpose())
}

/// The Jacobian from one Ω/κ segment's packed Cholesky coordinates onto its
/// natural elements: `Some(None)` when the segment needs no transform
/// (diagonal, or every off-diagonal exactly zero under an unrecorded layout),
/// `None` when it needs one that cannot be built (unrecorded layout with a
/// non-zero off-diagonal, or a failed Cholesky factor).
fn block_jacobian(matrix: &DMatrix<f64>, diagonal: Option<bool>) -> Option<Option<DMatrix<f64>>> {
    let n = matrix.nrows();
    match diagonal {
        Some(true) => Some(None),
        None => (0..n).all(|i| (0..i).all(|k| matrix[(i, k)] == 0.0)).then_some(None),
        Some(false) if n == 0 => Some(None),
        Some(false) => {
            let l = matrix.clone().cholesky()?;
            Some(Some(crate::estimation::parameterization::omega_cholesky_jacobian(&l.l())))
        }
    }
}

/// [`max_abs_correlation`] with the packed coordinate pair that attains it.
fn max_abs_correlation_indexed(result: &FitResult) -> Option<(f64, usize, usize)> {
    let corr = parameter_correlation(result)?;
    let n = corr.nrows();
    // An unusable row is NaN, so the finite off-diagonals are the usable pairs; fewer
    // than two usable rows leaves none, and the first pair wins a tie.
    (0..n)
        .flat_map(|a| (a + 1..n).map(move |b| (a, b)))
        .map(|(a, b)| (corr[(a, b)].abs(), a, b))
        .filter(|(r, _, _)| r.is_finite())
        .reduce(|best, x| if x.0 > best.0 { x } else { best })
}

#[cfg(test)]
#[path = "model_selection_tests.rs"]
mod tests;
