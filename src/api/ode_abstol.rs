//! The default `ode_abstol`, scaled to the data (#2960).
//!
//! `ode_abstol` is in the units of the ODE states, so a fixed default lets the choice of
//! concentration unit decide how accurate a fit is. With no explicit value, `fit()` runs at
//! `1e-6 × min(1, s)`, `s` the smallest magnitude the data puts on a state.

use crate::estimation::ode_tolerance_check::ABSTOL_FLOOR;
use crate::ode::solver::{arm_ode_solver_override, OdeSolverOverride, OdeSolverOverrideGuard};
use crate::types::{CompiledModel, FitOptions, FitResult, Population};
#[allow(unused_imports)]
use ferx_model::internal::*;
use std::collections::HashMap;

/// Whether the model file, the caller or a hand-built spec set `ode_abstol`. The file and the
/// parsed options record the key itself, so an explicit `1e-6` counts; on options or a spec
/// assembled in code only a value away from the default can be told apart from "not set".
fn abstol_is_set(model: &CompiledModel, options: &FitOptions) -> bool {
    let default = FitOptions::default().ode_abstol;
    let baked = model.integrator_spec().map(|s| s.solver_opts);
    options.ode_abstol != default
        || options.sets_ode_abstol()
        || baked.is_some_and(|o| o.abstol_pinned || o.abstol != default)
}

/// The smallest of the data's natural scales: each continuous endpoint's `max|DV|`, and the
/// smallest positive dose (a dose in mg beside a DV in ng/mL puts its small states where no DV
/// shows them). `None` when the data has neither.
///
/// Skipped: censored rows (they hold the LOQ), FREM covariate rows, and an endpoint whose DVs
/// are all zero. Discrete and time-to-event rows are in `Subject::obs_records`, not here.
/// `population` is the one handed to `fit()`: its DV is logged only under `dv_pre_logged`.
fn data_scale(model: &CompiledModel, population: &Population) -> Option<f64> {
    let dv_is_log = model.log_transform && model.dv_pre_logged;
    let mut max_dv: HashMap<(usize, usize), f64> = HashMap::new();
    let mut scale = f64::INFINITY;
    for subject in &population.subjects {
        let keys = model.error_spec.obs_keys(subject);
        let endpoints = subject.obs_cmts.iter().copied().zip(keys.iter().copied());
        for (j, (&dv, endpoint)) in subject.observations.iter().zip(endpoints).enumerate() {
            let skipped = subject.cens.get(j).is_some_and(|&c| c != 0)
                || subject.fremtype.get(j).is_some_and(|&f| f > 0);
            let magnitude = if dv_is_log { dv.exp() } else { dv.abs() };
            if !skipped && magnitude > 0.0 {
                let max = max_dv.entry(endpoint).or_insert(magnitude);
                *max = max.max(magnitude);
            }
        }
        for dose in subject.doses.iter().filter(|d| d.amt > 0.0) {
            scale = scale.min(dose.amt);
        }
    }
    scale = max_dv.into_values().fold(scale, f64::min);
    scale.is_finite().then_some(scale)
}

/// The default `ode_abstol` on the scale of this model's data. `None` when the user set one,
/// or the model never integrates.
pub(super) fn scaled_ode_abstol(
    model: &CompiledModel, population: &Population, options: &FitOptions,
) -> Option<f64> {
    if model.integrator_spec().is_none() || abstol_is_set(model, options) {
        return None;
    }
    let scale = data_scale(model, population).unwrap_or(1.0).min(1.0);
    Some((options.ode_abstol * scale).max(ABSTOL_FLOOR))
}

/// Fix `options.ode_abstol` at the value `fit()` would use for this model and data: the value
/// the user set, else the default scaled to the data (#2960). No effect on a model that never
/// integrates.
///
/// `fit()` scales by itself. A tool that refits resampled data calls this once on the original
/// population, so that every refit integrates at the parent fit's tolerance.
pub fn pin_ode_abstol(model: &CompiledModel, population: &Population, options: &mut FitOptions) {
    if let Some(abstol) = scaled_ode_abstol(model, population, options) {
        options.ode_abstol = abstol;
        options.user_set_keys.push("ode_abstol".to_string());
    }
}

/// Arm the `ode_abstol` `fit` integrated at on this thread, for a simulation from that fit. A
/// fit that records none (an older bundle) arms nothing.
pub(super) fn arm_fit_ode_abstol(fit: &FitResult) -> Option<OdeSolverOverrideGuard> {
    let abstol = Some(fit.scoring_settings.as_ref()?.ode_abstol);
    Some(arm_ode_solver_override(OdeSolverOverride { abstol, ..Default::default() }))
}

#[cfg(test)]
#[path = "tests/ode_abstol_tests.rs"]
mod tests;
