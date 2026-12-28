//! The near-singular-Ω probe (#3366): a single-start FOCE-family fit that converges with
//! an estimated Ω correlation at `|ρ| ≥ 0.99` is refit once from its own θ̂/σ̂ with the
//! model's initial Ω, and warns (`W_LOWER_OPTIMUM_FOUND`) when that refit reaches a
//! materially lower OFV, or notes (`W_LOWER_OPTIMUM_NOT_FOUND`) that it did not. The
//! reported fit is never replaced.
//!
//! A correlation at the edge of the positive-definite cone is where a population-level
//! second basin was found: on the melphalan 2-compartment model the default fit converged
//! at OFV 2686.67 with ρ(η_CL, η_V) = 0.998 and the IIV on V2, and a refit from the final
//! θ with the initial Ω reached 2685.91, with the IIV on V and ρ ≈ 0.86. Neither the EBE
//! basin probe nor the cold-restart check sees that, because the EBEs are not what moved.

use super::*;
use crate::diagnostics::EngineError;
use crate::types::{WarningEntry, WarningSeverity};
use nalgebra::DMatrix;

/// The `|ρ|` at or above which a converged Ω correlation triggers the probe. The melphalan
/// trap sat at 0.998; its better basin at 0.86.
const NEAR_SINGULAR_RHO: f64 = 0.99;

/// How much lower the probe's OFV must be to warn. Above the 0.33 OFV that `bobyqa` starts
/// on one optimum were measured apart (#2867), so a derivative-free stop short of the same
/// optimum does not warn; below the melphalan gap of 0.76.
const LOWER_OPTIMUM_MIN_GAP: f64 = 0.5;

/// The estimated Ω correlation with the largest `|ρ|` at or above [`NEAR_SINGULAR_RHO`], as
/// `(i, j, ρ)` with `i > j`. Only free entries count: a structural zero, or a pair with a
/// fixed η, is not something the optimizer moved there.
fn near_singular_correlation(
    omega: &DMatrix<f64>, init: &ModelParameters,
) -> Option<(usize, usize, f64)> {
    let mut worst: Option<(usize, usize, f64)> = None;
    for i in 0..omega.nrows() {
        for j in 0..i {
            let free = init.omega.free_mask.get((i, j)).copied().unwrap_or(false)
                && !init.omega_fixed.get(i).copied().unwrap_or(true)
                && !init.omega_fixed.get(j).copied().unwrap_or(true);
            let denom = (omega[(i, i)] * omega[(j, j)]).sqrt();
            let usable = denom > 0.0; // false for a NaN too
            if !free || !usable {
                continue;
            }
            let rho = omega[(i, j)] / denom;
            if rho.abs() >= NEAR_SINGULAR_RHO && worst.is_none_or(|(_, _, w)| rho.abs() > w.abs()) {
                worst = Some((i, j, rho));
            }
        }
    }
    worst
}

/// The probe's start: the fit's θ, σ and residual correlations with the model's initial Ω.
fn probe_start(init: &ModelParameters, result: &FitResult) -> ModelParameters {
    let mut p = init.clone();
    p.theta.clone_from(&result.theta);
    p.sigma.values.clone_from(&result.sigma);
    p.residual_correlations.clone_from(&result.residual_correlations);
    p
}

/// The probe's options: the fit's estimation settings without anything that only reports
/// (covariance step, SIR, NPDE, final gradient, trace), writes a checkpoint, or replaces
/// the probe's start (`global_search`, `inits_from_nca`).
fn probe_options(options: &FitOptions) -> FitOptions {
    FitOptions {
        run_covariance_step: false,
        sir: false,
        npde_nsim: 0,
        report_final_gradient: false,
        optimizer_trace: false,
        verbose: false,
        checkpoint: false,
        global_search: false,
        inits_from_nca: None,
        n_starts: 1,
        ..options.clone()
    }
}

/// Whether `result` is one the probe looks at: an estimating, converged, single-stage
/// FOCE-family fit of a model without a `[mixture]` block (whose per-class Ω the start
/// below does not carry).
fn probe_applies(result: &FitResult, init: &ModelParameters, options: &FitOptions) -> bool {
    let deterministic = matches!(
        result.method,
        EstimationMethod::Foce
            | EstimationMethod::FoceI
            | EstimationMethod::FoceGn
            | EstimationMethod::FoceGnHybrid
            | EstimationMethod::Laplace
    );
    deterministic
        && init.mixture.is_none()
        && options.method_chain().len() == 1
        && result.converged
        && !result.evaluation_only
        && crate::estimation::outer_optimizer::ofv_is_valid(result.ofv)
}

/// What the fits are compared on: `rank` gives the objective each one minimised (the OFV
/// plus any covariate-NN penalty, as multi-start ranks), and `penalized` says that is not
/// the reported OFV.
pub(crate) struct Ranking<F: Fn(&FitResult) -> f64> {
    pub(crate) rank: F,
    pub(crate) penalized: bool,
}

/// Run the probe on a finished single-start fit and return its note, as the message and
/// its typed entry: `None` when the probe does not apply, else `W_LOWER_OPTIMUM_FOUND`
/// (Critical) when the refit lands more than [`LOWER_OPTIMUM_MIN_GAP`] lower and
/// `W_LOWER_OPTIMUM_NOT_FOUND` (Info) otherwise, so a run says that it checked. `refit`
/// runs one fit from the given start and options (`fit_inner` in production). The entry's
/// `details` carry the refit's whole estimate, so a caller can restart from it without
/// parsing the message.
pub(crate) fn lower_optimum_warning<F: Fn(&FitResult) -> f64>(
    result: &FitResult, init: &ModelParameters, options: &FitOptions, ranking: &Ranking<F>,
    refit: impl FnOnce(&ModelParameters, &FitOptions) -> Result<FitResult, EngineError>,
) -> Option<(String, WarningEntry)> {
    if !probe_applies(result, init, options) {
        return None;
    }
    let (i, j, rho) = near_singular_correlation(&result.omega, init)?;
    let name = |k: usize| result.eta_names.get(k).map_or("?", String::as_str);
    let why = format!(
        "the fit converged with a near-singular omega correlation (rho({}, {}) = {rho:.4}), so \
         ferx refit once from the final theta and sigma with the initial omega",
        name(i),
        name(j)
    );
    let objective = if ranking.penalized { "penalized objective" } else { "OFV" };
    let reported = (ranking.rank)(result);
    let mut details = serde_json::json!({
        "rho": rho,
        "eta_pair": [name(i), name(j)],
        "reported_objective": reported,
        "penalized": ranking.penalized,
    });
    let note = |msg: String, severity, details| {
        let entry = WarningEntry {
            severity,
            category: WarningCode::LowerOptimumProbe,
            message: msg.clone(),
            source_method: None,
            details: Some(details),
        };
        Some((msg, entry))
    };
    let probe = match refit(&probe_start(init, result), &probe_options(options)) {
        Ok(p) => p,
        Err(e) => {
            let msg = format!("W_LOWER_OPTIMUM_NOT_FOUND: {why}, and the refit failed: {e}");
            return note(msg, WarningSeverity::Info, details);
        }
    };
    let reached = (ranking.rank)(&probe);
    let gap = reported - reached;
    details["refit_objective"] = serde_json::json!(reached);
    details["refit"] = estimate_json(&probe);
    let lower = crate::estimation::outer_optimizer::ofv_is_valid(probe.ofv)
        && reached.is_finite()
        && gap > LOWER_OPTIMUM_MIN_GAP;
    if !lower {
        let msg = format!(
            "W_LOWER_OPTIMUM_NOT_FOUND: {why}. That refit reached {objective} {reached:.4} \
             against the reported {reported:.4}, not more than {LOWER_OPTIMUM_MIN_GAP} lower, so \
             it found no lower optimum."
        );
        return note(msg, WarningSeverity::Info, details);
    }
    let msg = format!(
        "W_LOWER_OPTIMUM_FOUND: {why}. That refit reached {objective} {reached:.4}, {gap:.2} \
         below the reported {reported:.4}, so the reported estimates are a local optimum. The \
         refit's estimates: {}. The reported fit is unchanged: refit starting from these values, \
         or set n_starts > 1, and compare.",
        estimate_text(&probe),
    );
    note(msg, WarningSeverity::Critical, details)
}

/// Ω's lower triangle as `NAME = v` for the diagonal and `A,B = v` for each nonzero
/// off-diagonal.
fn omega_text(names: &[String], m: &DMatrix<f64>) -> Vec<String> {
    let name = |k: usize| names.get(k).map_or("?", String::as_str);
    let mut out = Vec::new();
    for r in 0..m.nrows() {
        for c in 0..=r {
            if r == c {
                out.push(format!("{} = {:.6}", name(r), m[(r, r)]));
            } else if m[(r, c)] != 0.0 {
                out.push(format!("{},{} = {:.6}", name(r), name(c), m[(r, c)]));
            }
        }
    }
    out
}

/// Every estimate a restart needs, in the order a model file declares them: θ, Ω (lower
/// triangle), Ω_IOV, σ and the residual correlations.
fn estimate_text(r: &FitResult) -> String {
    let named = |names: &[String], values: &[f64]| -> Vec<String> {
        names.iter().zip(values).map(|(n, v)| format!("{n} = {v:.6}")).collect()
    };
    let mut parts = vec![format!("theta {}", named(&r.theta_names, &r.theta).join(", "))];
    parts.push(format!("omega {}", omega_text(&r.eta_names, &r.omega).join(", ")));
    if let Some(iov) = &r.omega_iov {
        parts.push(format!("omega_iov {}", omega_text(&r.kappa_names, iov).join(", ")));
    }
    parts.push(format!("sigma {}", named(&r.sigma_names, &r.sigma).join(", ")));
    // The estimated `block_sigma` ρs, listed when there are any (a formatting choice, not a
    // question about whether R is dense).
    let sig = |k: usize| r.sigma_names.get(k).map_or("?", String::as_str);
    let rhos: Vec<String> = r
        .residual_correlations
        .iter()
        .map(|c| format!("{},{} = {:.6}", sig(c.sigma_i), sig(c.sigma_j), c.rho))
        .collect();
    if !rhos.is_empty() {
        parts.push(format!("residual correlation {}", rhos.join(", ")));
    }
    parts.join("; ")
}

/// [`estimate_text`]'s estimates as JSON: name-keyed θ and σ, Ω (and Ω_IOV) as row arrays
/// beside their names, and the residual correlations.
fn estimate_json(r: &FitResult) -> serde_json::Value {
    let named = |names: &[String], values: &[f64]| -> serde_json::Map<String, serde_json::Value> {
        names.iter().zip(values).map(|(n, v)| (n.clone(), serde_json::json!(v))).collect()
    };
    let rows = |m: &DMatrix<f64>| -> Vec<Vec<f64>> {
        (0..m.nrows()).map(|i| m.row(i).iter().copied().collect()).collect()
    };
    serde_json::json!({
        "ofv": r.ofv,
        "theta": named(&r.theta_names, &r.theta),
        "eta_names": r.eta_names,
        "omega": rows(&r.omega),
        "kappa_names": r.kappa_names,
        "omega_iov": r.omega_iov.as_ref().map(rows),
        "sigma": named(&r.sigma_names, &r.sigma),
        "residual_correlations": r.residual_correlations.iter()
            .map(|c| serde_json::json!({"sigma_i": c.sigma_i, "sigma_j": c.sigma_j, "rho": c.rho}))
            .collect::<Vec<_>>(),
    })
}

#[cfg(test)]
#[path = "lower_optimum_probe_tests.rs"]
mod tests;
