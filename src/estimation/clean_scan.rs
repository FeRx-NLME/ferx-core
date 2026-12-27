//! A cold multi-start that found nothing, remembered so the same one is not run again.
//!
//! A fit ends with several cold passes at one point: the stop's verification, the final
//! re-solve, and those of a restart that ends where the last leg did. Each ran every subject's
//! multi-start (twin seed, Sobol screen, axis seeds) over the objective the pass before had just
//! searched, and that was 33-49% of the estimation time of the fits it was measured on (`lin1`,
//! `mm1_2eta`, `tmdd_qss`: 100-500 subjects, 2-3 random effects).
//!
//! What is remembered is only that a finished multi-start kept its incumbent. The cold searches
//! from η = 0 run every time, so a pass still reports whether a cold start reaches the mode
//! (#751, #1565, #833), and a subject the multi-start moved is searched again on every pass.

use super::inner_optimizer::{
    current_inner_settings, omega_distance, EbeVariance, InnerSolvePolicy,
};
use super::inner_settings::InnerSettings;
use crate::ode::solver::{current_ode_override, OdeSolverOverride};
use crate::parser::model_parser::{current_mixture_class, rhs_regcode::kernel_jit};
use crate::types::{
    CompiledModel, GradientMethod, InnerKick, ModelParameters, OmegaMatrix, Subject,
};
use ferx_model::internal::{GradientMethodInternal, PlanIdInternal};
use std::sync::{Arc, Mutex, PoisonError};

/// Largest relative difference of any parameter at which two passes are at the same point. The
/// final passes of one leg differ by up to 1e-8 (the best-seen point against the verified one).
const SAME_POINT_REL: f64 = 1e-6;

/// Largest Ω⁻¹ distance at which two incumbents are the same mode: 1/500 of the distance at
/// which the screen counts two apart.
const SAME_MODE_DIST: f64 = 1e-3;

/// A multi-start, by everything its outcome depends on besides the model, its mixture class and
/// the subject.
#[derive(Clone, Debug)]
pub(super) struct Scan {
    /// θ, Ω, σ and the residual correlations.
    point: Vec<f64>,
    /// The mode it starts from and compares with.
    incumbent: Vec<f64>,
    restarts: usize,
    screen: usize,
    twin_seed: bool,
    ebe_variance: EbeVariance,
    kick: InnerKick,
    inner: InnerSettings,
    /// The solver settings armed over the model's own, which a fit tightens for some passes.
    ode: Option<OdeSolverOverride>,
    /// Whether the search runs on finite differences: a verification leg lifts `gradient = fd`.
    forced_fd: bool,
    max_iter: usize,
    tol: f64,
}

impl Scan {
    pub(super) fn new(
        model: &CompiledModel, params: &ModelParameters, incumbent: &[f64], restarts: usize,
        policy: &InnerSolvePolicy, max_iter: usize, tol: f64,
    ) -> Self {
        let rho = params.residual_correlations.iter().map(|c| c.rho);
        Self {
            point: (params.theta.iter().chain(params.omega.matrix.iter()))
                .chain(&params.sigma.values)
                .copied()
                .chain(rho)
                .collect(),
            incumbent: incumbent.to_vec(),
            restarts,
            screen: policy.screen,
            twin_seed: policy.twin_seed,
            ebe_variance: policy.ebe_variance,
            kick: policy.kick,
            inner: current_inner_settings(),
            ode: current_ode_override(),
            forced_fd: GradientMethod::forced_fd(model),
            max_iter,
            tol,
        }
    }

    /// Whether this scan having found nothing answers `next`: the same point, mode and seeds,
    /// searched at least as hard.
    fn answers(&self, next: &Scan, omega: &OmegaMatrix) -> bool {
        self.restarts == next.restarts
            && self.screen == next.screen
            && self.twin_seed == next.twin_seed
            && self.ebe_variance == next.ebe_variance
            && self.kick == next.kick
            && self.inner == next.inner
            && self.ode == next.ode
            && self.forced_fd == next.forced_fd
            && self.max_iter >= next.max_iter
            && self.tol <= next.tol
            && self.point.len() == next.point.len()
            && (self.point.iter().zip(&next.point))
                .all(|(a, b)| (a - b).abs() <= SAME_POINT_REL * a.abs())
            && omega_distance(&self.incumbent, &next.incumbent, omega) <= SAME_MODE_DIST
    }
}

/// The last multi-start of one subject, in one mixture class, that kept its incumbent, for as
/// long as the fit runs. A subject no fit registered has a record of its own on every solve, so
/// nothing is reused.
pub(super) struct CleanScan(Arc<Mutex<Option<Scan>>>);

impl CleanScan {
    pub(super) fn of(model: &CompiledModel, subject: &Subject) -> Self {
        // `MIXNUM` selects the class's objective from the thread, not from the parameters.
        let class = current_mixture_class();
        let key = ("clean_scan", model.n_eta, class, model.plan_id.get());
        Self(kernel_jit::prepared(subject, key, || Mutex::new(None)))
    }

    pub(super) fn answers(&self, next: &Scan, omega: &OmegaMatrix) -> bool {
        let last = self.0.lock().unwrap_or_else(PoisonError::into_inner);
        last.as_ref().is_some_and(|s| s.answers(next, omega))
    }

    pub(super) fn keep(&self, scan: Scan) {
        *self.0.lock().unwrap_or_else(PoisonError::into_inner) = Some(scan);
    }
}

#[cfg(test)]
#[path = "clean_scan_tests.rs"]
mod tests;
