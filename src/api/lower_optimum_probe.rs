//! The near-singular-Ω probe (#3366): a single-start FOCE-family fit that converges with
//! an estimated Ω correlation at `|ρ| ≥ 0.99` is refit once from its own θ̂/σ̂ with the
//! model's initial Ω, and warns (`W_LOWER_OPTIMUM_FOUND`) when that refit reaches a
//! materially lower OFV. The reported fit is never replaced.
//!
//! A correlation at the edge of the positive-definite cone is where a population-level
//! second basin was found: on the melphalan 2-compartment model the default fit converged
//! at OFV 2686.67 with ρ(η_CL, η_V) = 0.998 and the IIV on V2, and a refit from the final
//! θ with the initial Ω reached 2685.91, with the IIV on V and ρ ≈ 0.86. Neither the EBE
//! basin probe nor the cold-restart check sees that, because the EBEs are not what moved.

use super::*;
use crate::diagnostics::EngineError;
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
            if !free || !(denom > 0.0) {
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
/// (covariance step, SIR, NPDE, final gradient, trace) or writes a checkpoint.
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
        n_starts: 1,
        ..options.clone()
    }
}

/// Whether `result` is one the probe looks at: an estimating, converged, single-stage
/// FOCE-family fit.
fn probe_applies(result: &FitResult, options: &FitOptions) -> bool {
    let deterministic = matches!(
        result.method,
        EstimationMethod::Foce
            | EstimationMethod::FoceI
            | EstimationMethod::FoceGn
            | EstimationMethod::FoceGnHybrid
            | EstimationMethod::Laplace
    );
    deterministic
        && options.method_chain().len() == 1
        && result.converged
        && !result.evaluation_only
        && crate::estimation::outer_optimizer::ofv_is_valid(result.ofv)
}

/// Run the probe on a finished single-start fit and return its warning, if any. `refit`
/// runs one fit from the given start and options (`fit_inner` in production).
pub(crate) fn lower_optimum_warning(
    result: &FitResult, init: &ModelParameters, options: &FitOptions,
    refit: impl FnOnce(&ModelParameters, &FitOptions) -> Result<FitResult, EngineError>,
) -> Option<String> {
    if !probe_applies(result, options) {
        return None;
    }
    let (i, j, rho) = near_singular_correlation(&result.omega, init)?;
    let probe = refit(&probe_start(init, result), &probe_options(options)).ok()?;
    let gap = result.ofv - probe.ofv;
    if !crate::estimation::outer_optimizer::ofv_is_valid(probe.ofv)
        || !(gap > LOWER_OPTIMUM_MIN_GAP)
    {
        return None;
    }
    let name = |k: usize| result.eta_names.get(k).map_or("?", String::as_str);
    let pairs = |names: &[String], values: &[f64]| -> String {
        names
            .iter()
            .zip(values)
            .map(|(n, v)| format!("{n} = {v:.6}"))
            .collect::<Vec<_>>()
            .join(", ")
    };
    let probe_omega: Vec<f64> = probe.omega.diagonal().iter().copied().collect();
    Some(format!(
        "W_LOWER_OPTIMUM_FOUND: the fit converged with a near-singular omega correlation \
         (rho({}, {}) = {rho:.4}), so ferx refit once from the final theta and sigma with the \
         initial omega. That refit reached OFV {:.4}, {gap:.2} below the reported {:.4}, so the \
         reported estimates are a local optimum. The refit's theta: {}; omega diagonal: {}. The \
         reported fit is unchanged: refit starting from these values, or set n_starts > 1, and \
         compare.",
        name(i),
        name(j),
        probe.ofv,
        result.ofv,
        pairs(&probe.theta_names, &probe.theta),
        pairs(&probe.eta_names, &probe_omega),
    ))
}

#[cfg(test)]
#[path = "lower_optimum_probe_tests.rs"]
mod tests;
