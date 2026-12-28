//! The default `ode_abstol`, scaled to the data (#2960).
//!
//! `ode_abstol` is in the units of the ODE states, so a fixed default lets the choice of
//! concentration unit decide how accurate a fit is. With no explicit value, `fit()` runs at
//! `base × min(1, s)`, `s` the smallest magnitude the data puts on a state and `base` set by
//! the order of the derivatives in the objective (`base_abstol`).

use crate::estimation::cov_diagnostics::COV_FD_PLATEAU_ABSTOL;
use crate::estimation::fit_inputs::PostHocStep;
use crate::estimation::ode_tolerance_check::ABSTOL_FLOOR;
use crate::ode::solver::{arm_ode_solver_override, OdeSolverOverrideGuard};
use crate::types::{CompiledModel, EstimationMethod, FitOptions, FitResult, Population};
use crate::ScoringSettings;
#[allow(unused_imports)]
use ferx_model::internal::*;
use ferx_model::math::PortableMath;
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
            let magnitude = if dv_is_log { dv.pexp() } else { dv.abs() };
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

/// The default `ode_abstol` before the data's scale: the options' own, or the covariance step's
/// plateau where a stage scores the exact conditional Hessian (`laplace`, any node count).
///
/// `ode_abstol` bounds a state, not its derivatives. A decaying state (an absorbed depot) that
/// has fallen below it no longer limits the step of an explicit method, which then grows to the
/// stability limit `|R(hλ)| ≈ 1` and keeps the state at the size of `abstol`. There each step
/// multiplies the state by `R(hλ)`, so after `N` steps its `k`-th derivative in `log λ` is of
/// size `abstol·Aᵏ`, `A = N·|z R'(z)/R(z)|` (4 to 6 per step for RK45), where the exact one is
/// zero. `A` is in the hundreds for an oral dose followed over a few days, and nothing in the
/// step control sees it.
///
/// FOCE/FOCEI score first derivatives (`k = 1`), the exact conditional Hessian second ones, so
/// its error is one factor `A` larger at the same `abstol`: 1e-6 left a 24-subject PK/PD fit's
/// objective rough at 0.02 OFV and its R-matrix (`k = 4`) with an eigenvalue of −311 (#3757).
/// The error is linear in `abstol`, the steps it costs only logarithmic: the few taken while the
/// state crosses the extra decades.
fn base_abstol(options: &FitOptions) -> f64 {
    if options.method_chain().contains(&EstimationMethod::Laplace) {
        options.ode_abstol.min(COV_FD_PLATEAU_ABSTOL)
    } else {
        options.ode_abstol
    }
}

/// The default `ode_abstol` on the scale of this model's data. `None` when the user set one,
/// or the model never integrates.
pub(crate) fn scaled_ode_abstol(
    model: &CompiledModel, population: &Population, options: &FitOptions,
) -> Option<f64> {
    if model.integrator_spec().is_none() || abstol_is_set(model, options) {
        return None;
    }
    let scale = data_scale(model, population).unwrap_or(1.0).min(1.0);
    Some((base_abstol(options) * scale).max(ABSTOL_FLOOR))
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

/// Arm the ODE solver settings a fit integrated at on this thread, for a run that starts from
/// that fit (#2960, #3565), armed as `fit()` arms its own options. `fit` is `None` for a run
/// that does not start from a fit, which arms nothing, else the fit's record:
///
/// - `Some(Some(record))`: its six ODE fields, through [`ScoringSettings::ode_options`].
/// - `Some(None)`, a fit that records none (#3579): the default options with the `ode_abstol`
///   `fit()` would pick for `population` (`scaled_ode_abstol`). A model whose file sets
///   `ode_abstol` keeps its own. The fit's method is not known here, so a Laplace fit's
///   tighter start (`base_abstol`) is not applied. This approximates the fit's tolerance:
///   `population` is the one
///   being run, not the fit's data, so the two agree only when the same quantity sets both
///   scales. A design without DV takes its scale from the smallest dose, where the fit's data
///   usually took it from max|DV|, so in the same units it can come out looser. Today such a
///   fit reaches this case from ferx-r as a bundle written by a newer ferx-core, whose record
///   ferx-r drops whole; once ferx-r#857 keeps that record, only a `FitResult` built or edited
///   by hand will.
///
/// The one place a from-fit path applies the fit's settings;
/// `tests/from_fit_paths_arm_the_fit_ode_settings.rs` checks that every such path calls it.
pub(super) fn arm_fit_ode_settings(
    fit: Option<Option<&ScoringSettings>>, model: &CompiledModel, population: &Population,
) -> Option<OdeSolverOverrideGuard> {
    let defaults = FitOptions::default();
    let options = match fit? {
        Some(record) => record.ode_options(&defaults),
        None => {
            FitOptions { ode_abstol: scaled_ode_abstol(model, population, &defaults)?, ..defaults }
        }
    };
    Some(arm_ode_solver_override(options.ode_solver_override()))
}

/// The record of the ODE settings a fit's estimates and EBEs ran under: its stage record,
/// else, for a `.fitrx` that kept only the SIR's, that one (`scoring_record`, #3565).
pub(super) fn fit_ode_record(fit: &FitResult) -> Option<&ScoringSettings> {
    crate::estimation::fit_inputs::scoring_record(fit, PostHocStep::Covariance)
}

#[cfg(test)]
#[path = "tests/ode_abstol_tests.rs"]
mod tests;
