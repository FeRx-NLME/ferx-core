pub(crate) use crate::estimation::inner_settings::{
    analytic_inner_common_bail, inner_reports_analytic_model, no_analytic_inner_forced,
};
#[allow(unused_imports)]
use ferx_model::internal::*;
use ferx_model::math::PortableMath;

use crate::estimation::clean_scan::{CleanScan, Scan};
use crate::estimation::inner_metric::{
    stacked_prior_inverse, GaussNewton, Metric, Mode, StructuredMetric, MODE_SLACK,
};
#[cfg(test)]
pub(crate) use crate::estimation::inner_settings::analytic_inner_grad_supported_model;
#[cfg(all(test, feature = "markov"))]
pub(crate) use crate::estimation::inner_settings::non_gaussian_endpoints_served;
pub(crate) use crate::estimation::inner_settings::{
    cacheable_schedule_iov, cacheable_schedule_iov_cached, non_gaussian_eta_grad_served,
    schedule_stays_fresh, subject_has_survival_records, subject_schedule, InnerSettings,
};
use crate::pk;
use crate::stats::likelihood::{
    individual_nll_into_prepared_with_schedule_frozen, individual_nll_iov_frozen_in,
    SUBJECT_SENTINEL_NLL,
};

#[cfg(test)]
use crate::stats::likelihood::{individual_nll_into_with_schedule, individual_nll_iov};
use crate::stats::residual_error::{RowVariance, RowVariances};
use crate::stats::stacked_layout::{iov_route, kappa_group_count, kappa_range, stacked_width};
use crate::types::*;
use nalgebra::{DMatrix, DVector, DVectorView};
use std::cell::RefCell;
use std::collections::BTreeMap;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};

/// Objective values one inner solve keeps by the exact bits of η (`find_ebe_solve`'s memo).
const OBJ_MEMO: usize = 4;

/// The inner-loop η-gradient route resolved for a subject. Reported in the
/// startup banner ([`gradient_route_summary`]) and used by [`find_ebe`].
///
/// The two routes are the exact adjoint η-gradient and central finite differences. The
/// choice is [`analytic_inner_grad_supported`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum InnerGradientMethod {
    /// Exact analytic η-gradient from the adjoint's unified recorder
    /// (`exact_obs_grads_into` / `exact_inner_gradient`) — one
    /// recorder evaluation per inner step (vs FD's `~2·n_eta+1` predictions).
    Analytic,
    /// Central finite differences. Used when no recorder serves the model, or on the
    /// `gradient = fd` / `FERX_NO_ANALYTIC_INNER` opt-outs.
    Fd,
}

/// Model-level features that classify a model as outside the closed-form
/// inner-gradient scope, returning `Some(reason)` (else `None`). Historically
/// gated the retired Enzyme AD inner gradient; retained as a named-reason
/// classifier (the live scope check is [`analytic_inner_grad_supported`]).
#[allow(dead_code)]
pub(crate) fn analytical_ad_unsupported(model: &CompiledModel) -> Option<&'static str> {
    if model.residual_is_dense() {
        return Some("correlated residual error");
    }
    // Non-log-normal ETA: additive (`tv + eta`), logit (`inv_logit(... + eta)`),
    // logit-probability, or custom/unrecognised. The kernels apply `exp(eta)`
    // unconditionally and ignore `EtaParamType`.
    if model.eta_param_info.iter().any(|e| e.param_type != EtaParamType::LogNormal) {
        return Some("non-log-normal ETA parameterisation");
    }
    // Log-transform-both-sides (`log_additive`, `log(DV) ~ ...`). The `+100`
    // log-wrap Jacobian diverges from the FD reference: small on well-conditioned
    // data, but on ill-conditioned FOCEI-INTER fits it drives a spurious
    // variance-collapsed optimum (the symptom that surfaced this, ferx-r#154).
    if model.log_transform {
        return Some("log-transform-both-sides (LTBS) error model");
    }
    // Conditional individual-parameter expressions, e.g.
    // `if (WT > 70) { CL = TVCL * (WT/70)^0.75 * exp(ETA_CL) } else { ... }`.
    // The ETA stays log-normal so `eta_param_info` looks ordinary, but the
    // parameter is assigned inside an `if`-branch the analytical kernels can't
    // represent. The parser sets this flag (and also disables mu-referencing)
    // when an if-branch assigns an eta-bearing parameter.
    if model.has_conditional_eta_params {
        return Some("conditional (if-branch) individual-parameter expression");
    }
    // Eta-dependent `[scaling] obs_scale`. VESTIGIAL: the retired Enzyme-AD path froze the
    // scale subject-static and dropped `d obs_scale / d eta`, so it routed here to FD. The
    // LIVE inner path now serves a differentiable `ExpressionScale` analytically via the
    // η-quotient rule (#486; since #2093 the adjoint recorder's on-tape quotient,
    // `apply_expression_scale` / `closed_form_finish` in `sens/ode_adjoint.rs`), and
    // `analytic_inner_grad_supported_model` does NOT bail on it. This branch is retained
    // only as the historical named reason (this whole fn is dead — see the header); it no
    // longer reflects routing. The divergence is pinned by `analytical_ad_unsupported_flags_each_class`.
    if model.scaling.breaks_ad_inner_gradient() {
        return Some(
            "eta-dependent obs_scale (ExpressionScale) [vestigial: served analytically since #486]",
        );
    }
    // Time-to-event (`[event_model]`) endpoint. The analytical single-snapshot
    // AD kernel computes the PK-observation NLL, not the hazard/survival
    // likelihood, so the eta-gradient through the hazard (especially shape
    // params) is wrong - `tte_weibull` / `tte_gompertz` diverged ~2-5 OFV from
    // FD under AD. Route TTE models to FD. (Always false without `survival`.)
    if model.has_tte() {
        return Some("time-to-event ([event_model]) hazard likelihood");
    }
    // Discrete / categorical (`[binary_model]`, #760; ordinal/Poisson/… later): the data term
    // has no Dual2 analytic eta-sensitivity (its linear-predictor closure is evaluated
    // numerically), so - exactly like TTE - it routes to the FD inner gradient. Gated on the
    // family-agnostic `has_discrete()` so a future discrete family routes here automatically
    // rather than silently falling through to the (sensitivity-free) analytic gradient.
    // (`has_discrete()` == `has_binary()` today, so this is unchanged for binary models. False
    // without `survival`.)
    if model.has_discrete() {
        return Some("discrete ([binary_model]) likelihood");
    }
    // CTMM (`[markov_model]`, #759): the matrix-exponential transition likelihood has
    // no Dual2 analytic eta-sensitivity (its generator closure is evaluated numerically),
    // so it routes to the FD inner gradient, exactly like TTE / binary.
    #[cfg(feature = "markov")]
    if model.has_ctmm() {
        return Some("CTMM ([markov_model]) transition likelihood");
    }
    None
}

pub(crate) fn resolve_gradient_method(
    model: &CompiledModel, subject: &Subject,
) -> InnerGradientMethod {
    if analytic_inner_grad_supported(model, subject) {
        InnerGradientMethod::Analytic
    } else {
        InnerGradientMethod::Fd
    }
}

/// One-line summary of the inner-loop gradient route **actually resolved**
/// across the population, for the startup banner. Reflects the per-subject
/// resolution in [`resolve_gradient_method`] — the analytic `Dual2` η-gradient
/// where it is in scope, central FD elsewhere (ODE / LTBS / TV-covariate / SDE
/// models, or `gradient = fd`; η-dependent `ExpressionScale` is analytic, #486).
///
/// `requested` is the user's [`FitOptions::gradient_method`], appended in
/// brackets so a fallback is visible. It is taken as a parameter rather than
/// read from `model.gradient_method` because the latter is mutated by
/// compatibility rules (e.g. an SDE model is forced to `Fd` regardless of the
/// request) — the banner should report what the user asked for, not the
/// post-compatibility value.
pub(crate) fn gradient_route_summary(
    model: &CompiledModel, population: &Population, requested: GradientMethod,
) -> String {
    let (mut analytic, mut fd) = (0usize, 0usize);
    // On the pool: an IOV subject's route probe records a real gradient (see
    // `fd_fallback_warning_skipping`).
    let subjects = &population.subjects;
    let theta = &model.default_params.theta;
    let routes = crate::par::map(subjects.len(), |i| {
        resolve_gradient_method_for_reporting(model, &subjects[i], theta)
    });
    for route in routes {
        match route {
            InnerGradientMethod::Analytic => analytic += 1,
            InnerGradientMethod::Fd => fd += 1,
        }
    }
    // Show per-route counts only when the population splits across routes;
    // a single uniform route reads cleanly as just its label.
    let mixed = [analytic, fd].iter().filter(|&&c| c > 0).count() > 1;
    let mut parts: Vec<String> = Vec::new();
    for (count, label) in [(analytic, "analytic"), (fd, "FD")] {
        if count > 0 {
            parts.push(if mixed { format!("{label} ×{count}") } else { label.to_string() });
        }
    }
    let resolved = if parts.is_empty() { "n/a".to_string() } else { parts.join(", ") };

    let requested_label = match requested {
        GradientMethod::Auto => "auto",
        GradientMethod::Ad => "AD (retired → analytic)",
        GradientMethod::Fd => "FD",
    };

    format!("{resolved}  [requested: {requested_label}]")
}

fn resolve_gradient_method_for_reporting(
    model: &CompiledModel, subject: &Subject, theta: &[f64],
) -> InnerGradientMethod {
    if model.n_kappa == 0 {
        return resolve_gradient_method(model, subject);
    }
    if iov_inner_subject_route(model, subject, theta).is_some() {
        InnerGradientMethod::Analytic
    } else {
        InnerGradientMethod::Fd
    }
}

pub(crate) fn iov_inner_subject_route(
    model: &CompiledModel, subject: &Subject, theta: &[f64],
) -> Option<Vec<crate::sens::provider::ObsGrad>> {
    // The search's own rule (`analytic_iov_inner_supported`): an endpoint term the exact
    // programs serve folds into the BSV block, so such a subject is not an FD one.
    if !iov_inner_rule(model, subject, model.default_params.omega_iov.is_some()) {
        return None;
    }
    if subject.obs_times.is_empty() && subject_has_survival_records(subject) {
        return Some(Vec::new());
    }
    let k_occasions = crate::stats::stacked_layout::group_count(subject);
    let stacked = vec![0.0; stacked_width(model.n_eta, model.n_kappa, k_occasions)];
    crate::sens::ode_provider::adjoint::exact_obs_grads(
        model,
        subject,
        theta,
        &model.default_params.sigma.values,
        &stacked,
    )
}

/// Whether an IOV subject's residuals are correlated across rows by a `correlation … by`
/// line (#1082 PR5) or a `block_sigma` (#979), so that the IOV inner gradient takes the dense form
/// of its data term ([`dense_residual_data_gradient`]). A subject whose blocks are all singletons has
/// a diagonal `R` and keeps the per-row loop. Value-free, like `has_cross_observation_residual`: a
/// fit whose `ρ` starts at 0 routes the subject as it will need at `ρ ≠ 0`.
///
/// Under a `block_sigma` that is **every** subject, paired rows or not: the per-row loop reads the
/// variance at the model's *declared* ρ (`residual_variance_at`) and leaves a `combined(...)` pair's
/// within-row ρ term out of `∂v/∂f`, while FOCE/FOCEI move ρ and the objective scores the live one.
pub(crate) fn iov_inner_residual_correlation(model: &CompiledModel, subject: &Subject) -> bool {
    if model.n_kappa == 0 || !model.residual_is_dense() {
        return false;
    }
    // Dense with no `correlation` line is a `block_sigma` (the parser refuses the two
    // together): every subject.
    if model.residual_serial.is_none() {
        return true;
    }
    crate::stats::residual_error::has_cross_observation_residual(
        &model.error_spec,
        subject,
        &model.default_params.sigma.values,
        model.residual_cov_theta(&model.default_params.theta),
    )
}

/// [`iov_fd_reason`]'s non-Gaussian cause, named once so [`iov_fd_fallback_warning`] can lift
/// its all-FD guard on it (#1861): a TTE, binary, CTMM or count record without an exact
/// channel (`non_gaussian_eta_grad_served`), not survival alone.
const IOV_SURVIVAL_REASON: &str = "non-Gaussian records without an exact channel";

pub(crate) fn iov_fd_reason(model: &CompiledModel, subject: &Subject) -> &'static str {
    if GradientMethod::forced_fd(model) {
        return "gradient = fd";
    }
    if analytic_inner_common_bail(model) {
        return "model-level analytic inner fallback";
    }
    if model.default_params.omega_iov.is_none() {
        return "missing omega_iov";
    }
    if !non_gaussian_eta_grad_served(model, subject) {
        return IOV_SURVIVAL_REASON;
    }
    if !crate::sens::ode_provider::adjoint::recorder_in_scope(model) {
        return "model outside IOV analytic scope";
    }
    // A nested-level subject never given its cells has no compact axes (#1082): every
    // recording declines it (`StackedLayout::sens_of` is `None`), on every model class.
    if crate::stats::nested_levels::unprepared(model, subject) {
        return "nested-level subject without level cells";
    }
    // Reached only for an FD subject (the caller invokes this after
    // `iov_inner_subject_route(..).is_none()`): a shape no recorder serves.
    "subject outside IOV analytic scope"
}

/// Warning when *some but not all* subjects fall back to the FD inner gradient
/// (a shape no analytic recorder serves — formerly SS+reset, time-varying covariates,
/// oral infusion, modeled-duration doses, …). Returns `None` for a uniform
/// population: all-analytic needs no warning, and all-FD is a model-level property
/// already obvious from the banner and the model itself. Surfaced into
/// `FitResult.warnings` per the AGENTS.md convention that non-fatal issues go
/// through `warnings`, not the startup banner alone.
///
/// Uses the actual light provider at the prior mode (`η = 0`) so it catches the
/// *per-point* fallbacks (modeled-duration, SS+reset, oral infusion) that the
/// coarse model-level [`resolve_gradient_method`] does not.
#[cfg(test)]
pub(crate) fn fd_fallback_warning(
    model: &CompiledModel, population: &Population, theta: &[f64],
) -> Option<String> {
    fd_fallback_warning_skipping(model, population, theta, false)
}

/// [`fd_fallback_warning`] for a fit whose every stage skips a refused IOV subject's EBE search
/// (`refused_skipped`, [`InnerSolvePolicy::skip_refused`]): that subject runs no gradient, so it
/// is not counted as finite-difference.
pub(crate) fn fd_fallback_warning_skipping(
    model: &CompiledModel, population: &Population, theta: &[f64], refused_skipped: bool,
) -> Option<String> {
    if model.n_kappa != 0 {
        return iov_fd_fallback_warning(model, population, theta, refused_skipped);
    }
    // No random effects: there is no inner EBE problem, so no inner gradient of either
    // kind to report. Probing `subject_eta_grad` anyway counts every subject of an
    // η-free event-walk model (whose `n_eta` dispatch starts at 1) as "finite-difference"
    // and warns about a route that never runs (#1661 review).
    if model.n_eta == 0 {
        return None;
    }
    let zeros = vec![0.0; model.n_eta];
    let n_total = population.subjects.len();
    let (mut n_survival, mut n_shape) = (0usize, 0usize);
    // Per subject on the pool: each probe records a real gradient, which costs ≈0.4 s on a
    // 112-dose ODE-twin subject, so a serial loop held the fit on one core for ≈40 s
    // before its first inner solve. The probes also read thread-locals (forced FD via
    // `GradientMethod::forced_fd`, the ODE override and inner settings, the fit id), so they
    // are right only on the fit pool, whose workers carry the fit's scope
    // (`pool::FitScope::install_on_worker`); `fit_inner` runs there. Called from elsewhere, they would
    // see the global pool's defaults.
    let subjects = &population.subjects;
    let reasons = crate::par::map(subjects.len(), |i| {
        subject_inner_fd_reason(model, &subjects[i], theta, &zeros)
    });
    for reason in reasons {
        match reason {
            Some(InnerFdReason::Survival) => n_survival += 1,
            Some(InnerFdReason::Shape) => n_shape += 1,
            None => {}
        }
    }
    let n_fd = n_survival + n_shape;
    // Warn on a mixed population (some subjects fall back per-point), and also when
    // the *whole* population falls back while the model-level report claims analytic
    // — e.g. TV-cov + LTBS on a closed-form model, or an in-scope ODE model whose every
    // subject is out of the per-subject ODE scope (oral infusion into a built-in absorption
    // compartment, a rate-defined infusion under `F ≠ 1`), where `gradient_method_inner`
    // reports analytic but every subject's inner EBE gradient actually runs FD. Without
    // this, that mislabel would go uncorrected (#381 review #9 / #665 review / #926). Read
    // the report through the SAME `inner_reports_analytic_model` predicate
    // `build_info::gradient_method_inner` uses, so the label and this warning cannot drift
    // (the ODE route was missing from the old `analytic_inner_grad_supported_model` read).
    // A model that already reports FD and runs FD everywhere needs no warning — except
    // when subjects fall back on a survival record (#1861): the label reads FD on any TTE
    // model, but neither it nor the banner says *why*, and a joint PK-TTE user whose PK
    // rows the recorder serves has no other way to learn that the hazard term is the cause.
    let model_reports_analytic = inner_reports_analytic_model(model);
    if n_fd > 0 && (n_fd < n_total || model_reports_analytic || n_survival > 0) {
        // #520 C2: on an `[odes]` model the FD inner gradient differences a numerically
        // integrated trajectory, so the integrator's tolerance is part of the gradient's
        // accuracy — measured at 25-120 OFV of stall on TMDD at the default. The note is
        // `None` on a closed-form model, where there is no integration noise to remove.
        let tolerance_note =
            crate::estimation::cov_diagnostics::fd_inner_gradient_tolerance_note(model, population)
                .unwrap_or_default();
        // Name each cause with its own count (#1861): a TTE subject is not "a shape no
        // recorder serves", and the old single parenthetical sent a joint PK-TTE user
        // looking for an SDE or an `obs_scale` they did not have.
        let mut reasons: Vec<String> = Vec::new();
        if n_survival > 0 {
            reasons.push(format!(
                "{n_survival} carry a time-to-event (or other non-Gaussian) record whose \
                 likelihood term has no analytic η-gradient"
            ));
        }
        if n_shape > 0 {
            reasons.push(format!(
                "{n_shape} have a shape no analytic recorder serves, e.g. an SDE or a \
                 per-CMT `obs_scale`"
            ));
        }
        let reason_text = reasons.join("; ");
        Some(format!(
            "{n_fd} of {n_total} subjects use finite-difference inner gradients \
             ({reason_text}); their results are correct but slower.{tolerance_note}"
        ))
    } else {
        None
    }
}

/// Why [`subject_inner_fd_reason`] puts a subject on the FD inner gradient.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum InnerFdReason {
    /// A non-Gaussian record the analytic inner gradient cannot serve — a TTE term without
    /// an exact channel, or an endpoint without a dual program.
    Survival,
    /// A data or model shape the Gaussian recorder declines.
    Shape,
}

/// [`subject_inner_runs_fd`] with the cause, for [`fd_fallback_warning`]'s message.
fn subject_inner_fd_reason(
    model: &CompiledModel, subject: &Subject, theta: &[f64], eta: &[f64],
) -> Option<InnerFdReason> {
    // `non_gaussian_eta_grad_served`, not `analytic_inner_grad_supported`: a subject whose
    // records are all served but whose model bails for another reason is a shape decline.
    if !non_gaussian_eta_grad_served(model, subject) {
        return Some(InnerFdReason::Survival);
    }
    subject_inner_runs_fd(model, subject, theta, eta).then_some(InnerFdReason::Shape)
}

/// Whether `subject`'s non-IOV inner EBE gradient runs on finite differences at `eta`, as
/// [`fd_fallback_warning`] counts it: the probe has to follow the route `find_ebe` takes.
///
/// A subject carrying non-Gaussian records is FD whenever [`analytic_inner_grad_supported`]
/// declines it — a TTE term without an exact channel, or an endpoint without a dual program — however well
/// the Gaussian recorder serves its other rows (before #2024 the probe asked only the
/// recorder, so a joint PK-TTE subject read as analytic, #1861). One with no Gaussian rows
/// that the predicate admits is analytic without any recorder (prior plus the served
/// endpoint term; an endpoint-only model has no structural model to record), where the
/// recorder probe alone had counted every such subject as FD.
fn subject_inner_runs_fd(
    model: &CompiledModel, subject: &Subject, theta: &[f64], eta: &[f64],
) -> bool {
    if subject_has_survival_records(subject) {
        if !analytic_inner_grad_supported(model, subject) {
            return true;
        }
        if subject.obs_times.is_empty() {
            return false;
        }
    }
    // A subject with no observations at all (doses and `EVID=2` rows only) has a prior-only
    // inner problem: no data term to differentiate, so no route of either kind. `exact_obs_grads`
    // is `None` for its empty observation list, which would count it as finite differences.
    if subject.obs_times.is_empty() && subject.obs_records.is_empty() {
        return false;
    }
    // A scope probe: an SDE recording reads σ, whose value does not change what records.
    let sigma = &model.default_params.sigma.values;
    crate::sens::ode_provider::adjoint::exact_obs_grads(model, subject, theta, sigma, eta).is_none()
}

fn iov_fd_fallback_warning(
    model: &CompiledModel, population: &Population, theta: &[f64], refused_skipped: bool,
) -> Option<String> {
    let n_total = population.subjects.len();
    let mut n_fd = 0usize;
    let mut reasons: BTreeMap<&'static str, usize> = BTreeMap::new();
    // On the pool, as the non-IOV probe: each route probe records a real gradient.
    let subjects = &population.subjects;
    let fd_reasons = crate::par::map(subjects.len(), |i| {
        let subject = &subjects[i];
        // A refused subject's search is skipped, so it runs no gradient of either kind.
        if refused_skipped && crate::stats::likelihood::iov_refuses_frem(model, subject) {
            return None;
        }
        // A subject with no observations has a prior-only inner problem and no data gradient of
        // either kind (`subject_inner_runs_fd`'s rule); the route is `None` for its empty list.
        if subject.obs_times.is_empty() && subject.obs_records.is_empty() {
            return None;
        }
        iov_inner_subject_route(model, subject, theta)
            .is_none()
            .then(|| iov_fd_reason(model, subject))
    });
    for reason in fd_reasons.into_iter().flatten() {
        n_fd += 1;
        *reasons.entry(reason).or_insert(0) += 1;
    }
    // Mirror the non-IOV contract, its #926 clause included: warn for a *mixed*
    // population, and for an all-FD one whose model-level report still claims analytic
    // (`gradient_method_inner` reads the same `inner_reports_analytic_model`), since
    // nothing else would correct that label. An all-analytic (`n_fd == 0`) population
    // needs no warning, and an all-FD one that also *reports* FD (e.g. `gradient = fd`)
    // is already obvious from the banner and the label (#590 review, #1907) — unless a
    // survival record is a cause, which the FD label on a TTE model does not explain
    // (#1861, the same exception as the non-IOV twin).
    let model_reports_analytic = inner_reports_analytic_model(model);
    let survival_cause = reasons.contains_key(IOV_SURVIVAL_REASON);
    if n_fd == 0 || (n_fd == n_total && !model_reports_analytic && !survival_cause) {
        return None;
    }
    let reason_text = reasons
        .into_iter()
        .map(|(reason, count)| format!("{reason}: {count}"))
        .collect::<Vec<_>>()
        .join("; ");
    // Same #520 C2 note as the non-IOV twin: the tolerance clause is a property of the model
    // integrating ODEs, not of which of the two warnings reports it.
    let tolerance_note =
        crate::estimation::cov_diagnostics::fd_inner_gradient_tolerance_note(model, population)
            .unwrap_or_default();
    Some(format!(
        "{n_fd} of {n_total} subjects use finite-difference inner gradients \
         in the IOV loop ({reason_text}); their results are correct but slower.{tolerance_note}"
    ))
}

/// Global per-fit timing counters for gradient/Jacobian calls. Printed by
/// [`fit_inner`] when `FERX_TIME_GRADIENTS=1` in the environment. Atomics so
/// multiple rayon workers can update concurrently without locking.
pub(crate) struct GradientTimings {
    pub analytic_calls: AtomicU64,
    pub analytic_nanos: AtomicU64,
    pub fd_calls: AtomicU64,
    pub fd_nanos: AtomicU64,
    pub jac_analytic_calls: AtomicU64,
    pub jac_analytic_nanos: AtomicU64,
    pub jac_fd_calls: AtomicU64,
    pub jac_fd_nanos: AtomicU64,
    /// Whether spans are timed: set once per fit from `FERX_TIME_GRADIENTS` ([`Self::arm`]),
    /// so a hot path reads a flag, never the environment.
    on: std::sync::atomic::AtomicBool,
}

impl GradientTimings {
    /// Set whether this fit times its gradient calls, from the value of `FERX_TIME_GRADIENTS`
    /// the fit read (`1` or `true`), and say which. Per fit, not per process: a second fit in
    /// one session reads the variable again.
    pub(crate) fn arm(&self, var: Option<&str>) -> bool {
        let on = var.is_some_and(|v| v == "1" || v.eq_ignore_ascii_case("true"));
        self.on.store(on, Ordering::Relaxed);
        on
    }
    /// The start of a timed span, taken only while armed: two clock reads and two shared-line
    /// atomics per gradient call are not free on a fit that never prints them.
    #[inline]
    pub(crate) fn start(&self) -> Option<std::time::Instant> {
        self.on.load(Ordering::Relaxed).then(std::time::Instant::now)
    }
    const fn new() -> Self {
        Self {
            on: std::sync::atomic::AtomicBool::new(false),
            analytic_calls: AtomicU64::new(0),
            analytic_nanos: AtomicU64::new(0),
            fd_calls: AtomicU64::new(0),
            fd_nanos: AtomicU64::new(0),
            jac_analytic_calls: AtomicU64::new(0),
            jac_analytic_nanos: AtomicU64::new(0),
            jac_fd_calls: AtomicU64::new(0),
            jac_fd_nanos: AtomicU64::new(0),
        }
    }
    #[inline]
    fn record_analytic(&self, t0: Option<std::time::Instant>) {
        let Some(t0) = t0 else { return };
        self.analytic_calls.fetch_add(1, Ordering::Relaxed);
        self.analytic_nanos.fetch_add(t0.elapsed().as_nanos() as u64, Ordering::Relaxed);
    }
    #[inline]
    fn record_fd(&self, t0: Option<std::time::Instant>) {
        let Some(t0) = t0 else { return };
        self.fd_calls.fetch_add(1, Ordering::Relaxed);
        self.fd_nanos.fetch_add(t0.elapsed().as_nanos() as u64, Ordering::Relaxed);
    }
    #[inline]
    fn record_jac_analytic(&self, t0: Option<std::time::Instant>) {
        let Some(t0) = t0 else { return };
        self.jac_analytic_calls.fetch_add(1, Ordering::Relaxed);
        self.jac_analytic_nanos.fetch_add(t0.elapsed().as_nanos() as u64, Ordering::Relaxed);
    }
    #[inline]
    fn record_jac_fd(&self, t0: Option<std::time::Instant>) {
        let Some(t0) = t0 else { return };
        self.jac_fd_calls.fetch_add(1, Ordering::Relaxed);
        self.jac_fd_nanos.fetch_add(t0.elapsed().as_nanos() as u64, Ordering::Relaxed);
    }
    pub(crate) fn reset(&self) {
        self.analytic_calls.store(0, Ordering::Relaxed);
        self.analytic_nanos.store(0, Ordering::Relaxed);
        self.fd_calls.store(0, Ordering::Relaxed);
        self.fd_nanos.store(0, Ordering::Relaxed);
        self.jac_analytic_calls.store(0, Ordering::Relaxed);
        self.jac_analytic_nanos.store(0, Ordering::Relaxed);
        self.jac_fd_calls.store(0, Ordering::Relaxed);
        self.jac_fd_nanos.store(0, Ordering::Relaxed);
    }
    pub(crate) fn snapshot(&self) -> (u64, u64, u64, u64, u64, u64, u64, u64) {
        (
            self.analytic_calls.load(Ordering::Relaxed),
            self.analytic_nanos.load(Ordering::Relaxed),
            self.fd_calls.load(Ordering::Relaxed),
            self.fd_nanos.load(Ordering::Relaxed),
            self.jac_analytic_calls.load(Ordering::Relaxed),
            self.jac_analytic_nanos.load(Ordering::Relaxed),
            self.jac_fd_calls.load(Ordering::Relaxed),
            self.jac_fd_nanos.load(Ordering::Relaxed),
        )
    }
}

pub(crate) static GRADIENT_TIMINGS: GradientTimings = GradientTimings::new();

#[cfg(test)]
thread_local! {
    /// Test seam: solves whose mode's predictions came from the best walk kept, the last walk
    /// having been another point.
    pub(crate) static BEST_WALK_RESTORES: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

/// Result of inner optimization for a single subject
pub struct EbeResult {
    pub eta: DVector<f64>,
    pub h_matrix: DMatrix<f64>,
    /// This candidate's `h_matrix` is an FD Jacobian that fell back to the fit's own ODE
    /// settings (#2701). On the candidate so a discarded one's fallback leaves with it.
    pub(crate) fd_h_redone: bool,
    /// Exact conditional eta Hessian at the returned mode when the adjoint
    /// (`exact_inner_hessian`) can produce it.  Laplace/AGQ may reuse this instead
    /// of immediately repeating the same evaluation.
    pub(crate) terminal_hessian: Option<DMatrix<f64>>,
    /// The inner objective's predictions at exactly `eta`, when its last evaluation was
    /// there: the marginal at the mode reads them instead of predicting the point again.
    pub(crate) ipreds: Option<Vec<f64>>,
    /// True when the returned η̂ is certified stationary: BFGS met `gnorm < tol` (or its
    /// objective-stall stop on a noise-floored objective), or a Nelder–Mead result — the
    /// fallback's (#1527), or the primary search's under `inner_optimizer = nelder_mead`
    /// (#2557) — passed `FallbackCertifier`'s stationarity tests. Nelder–Mead's own
    /// simplex-spread stop never sets it. False when BFGS exits at its iteration limit and
    /// no certificate holds.
    pub converged: bool,
    /// True when the returned η̂ is a fallback's point: the recovery after the primary search
    /// failed its certificate (Nelder–Mead, or the lower of the search's partial and
    /// Nelder–Mead), or the runaway-EBE guard's recovery (#958). A multi-start candidate that
    /// replaces a fallback point clears it, so the flag describes the returned point, not
    /// whether a fallback ran in this solve (#2589).
    pub used_fallback: bool,
    /// True when, under `inner_optimizer = nelder_mead`, the returned η̂ is the primary
    /// search's point but Nelder–Mead's own stop was not a mode: the stationarity certificate
    /// moved it there with the gradient (Newton steps or a BFGS polish). The primary search's
    /// point is not a fallback, so this and `used_fallback` are never both set (#2589).
    /// Always false under every other `inner_optimizer` (#2571).
    pub nm_polished: bool,
    pub nll: f64,
    /// Per-occasion kappas (empty when n_kappa == 0).
    /// `kappas[k]` corresponds to the k-th unique occasion (same order as
    /// `iov_occasion_groups`).
    pub kappas: Vec<DVector<f64>>,
    /// True when the subject was hard-rejected at its inner start (a pathological
    /// ODE+IOV warm-start NLL — see `reject_ode_iov_inner_start`). The returned
    /// `eta`/`h_matrix` are then a degenerate placeholder (off-mode η, zero H), so the
    /// outer loop must reject the whole trial rather than fold them into an accepted
    /// OFV. Unlike plain non-convergence this forces rejection regardless of
    /// `max_unconverged_frac` or the `min_obs` filter (#603 review #1/#2).
    pub hard_reject: bool,
    /// True when the cold multi-start's Sobol screen (#2013) replaced the EBE the
    /// search would otherwise have returned. The final re-solve names these subjects in
    /// `W_EBE_START_DEPENDENT`.
    pub(crate) screen_moved: bool,
    /// True when the cold multi-start's flip-flop twin seed (#2095) replaced the EBE the
    /// search would otherwise have returned. Named in the same warning as `screen_moved`.
    pub(crate) twin_moved: bool,
    /// True when the returned η̂ is certified by the objective-stall stop at a large gradient no
    /// stall escape showed stationary ([`InnerExit::KinkStall`]). The final re-solve names these
    /// subjects in `W_EBE_NOT_STATIONARY` (#3205).
    pub(crate) kink_stall: bool,
    /// True when the cold IOV multi-start (#2730) replaced the point the descent from the
    /// prior centre reached with one whose κ block lies elsewhere ([`kappa_block_moved`]):
    /// the subject has a κ mode the descent misses. A swap that moves only η does not count.
    /// On ODE + IOV the outer cache hands this subject's `κ̂` on as a seed and every other
    /// subject's `η̂` alone (`outer_cache_warm_starts`, #3386).
    pub(crate) iov_scan_moved: bool,
}

/// Positive conditional Gauss–Newton metric for dense-BFGS initialization.
/// The common diagonal-Gaussian path needs only `f` and `df/deta`, so use the
/// light inner provider rather than paying for the full theta/mixed `Dual2` jet.
/// Special residual/FREM cases retain the full-provider fallback.
#[allow(clippy::too_many_arguments)]
/// Does the subject's inner solve go unseeded whatever metric is on offer? The declines every
/// seed honours, formed here ([`analytic_inner_seed_hessian`]) or carried from the outer
/// gradient pass (#2585 review #1):
///
/// - an IOV subject (its occasion-stacked solve has its own seed);
/// - the escape hatches the fused gradient honours (`gradient = fd`,
///   `FERX_NO_ANALYTIC_INNER`): a user who routes the inner loop to FD because the analytic
///   gradient misbehaves on their model must get the historical unseeded solve back, not FD
///   gradients against a provider-built metric;
/// - a covariate-NN model. The Gauss–Newton metric is only a faithful local model of the
///   individual objective while residuals are small; on an NN-modulated surface mid-descent
///   (large residuals, highly non-convex individual likelihoods) its Newton-scaled steps —
///   warm or cold — were measured pulling 23 of 30 subjects into prior-unlikely η̂ basins,
///   stalling a FOCEI fit ~950 OFV above the unseeded optimum or parking it unconverged on a
///   start-dependent point (slow-tests red since #1389, #1474). These models keep the
///   historical solve; the seed's speedup was measured on PK surfaces and is retained there.
fn inner_seed_declined(model: &CompiledModel, subject: &Subject) -> bool {
    if iov_route(model, subject) {
        return true;
    }
    if analytic_inner_common_bail(model) {
        return true;
    }
    #[cfg(feature = "nn")]
    if !model.covariate_nns.is_empty() {
        return true;
    }
    false
}

fn analytic_inner_seed_hessian(
    model: &CompiledModel,
    subject: &Subject,
    params: &ModelParameters,
    eta: &[f64],
    schedule: Option<&crate::pk::event_driven::EventSchedule>,
    mult: Option<&[Vec<f64>]>,
    err_keys: &[usize],
    obs_grad_recycle: &mut Vec<crate::sens::provider::ObsGrad>,
    exact: bool,
    // Non-interaction FOCE's frozen variance point (#1722). The light path's fused first
    // gradient must be the gradient of the objective BFGS minimises, so under a frozen
    // variance it is taken at `R⁰` with `∂R/∂f = 0`, and the metric with it.
    frozen_var_preds: Option<&[f64]>,
) -> Option<(DMatrix<f64>, Option<Vec<f64>>)> {
    if inner_seed_declined(model, subject) {
        return None;
    }
    // The light path fuses the first BFGS gradient, so it must assemble exactly the
    // terms `analytic_eta_nll_gradient_with_schedule` does: the Gaussian rows below, the
    // prior, and the subject's non-Gaussian blocks (TTE, binary, CTMM) through the same
    // `non_gaussian_eta_grad`. Leaving a block out hands BFGS the gradient of a different
    // objective than `obj` scores — on a joint PK-TTE subject every warm start then began
    // off the hazard term and fell to Nelder–Mead (#2482). Everything that routine routes
    // elsewhere (dense-R, `iiv_on_ruv`, FREM pseudo-rows, an endpoint-only subject)
    // declines here to the full provider, whose seed carries no gradient.
    let light_supported = model.residual_error_eta.is_none()
        && !model.residual_cov_at(params).is_dense()
        && model.frem_config.is_none()
        && !subject.obs_times.is_empty();
    if light_supported && !exact {
        let hint = std::mem::take(obs_grad_recycle);
        let _ = (schedule, hint);
        // An SDE subject's EKF variance rows follow its predictions.
        let sigma = model.is_sde().then_some(params.sigma.values.as_slice());
        if let Some(rows) = crate::sens::ode_provider::adjoint::exact_obs_grads_in(
            model,
            subject,
            None,
            &params.theta,
            sigma,
            eta,
        ) {
            let n_obs = subject.observations.len();
            let (sens, p_rows) = rows.split_at(rows.len().min(n_obs));
            let mut gradient = vec![0.0; model.n_eta];
            let m3 = matches!(model.bloq_in_force(), crate::types::BloqMethod::M3);
            let mut valid = sens.len() == n_obs && p_rows.len() == sigma.map_or(0, |_| n_obs);
            let plain = mult.is_none() && !model.residual_is_dense();
            let mut variances = RowVariances::new(&model.error_spec, &params.sigma.values, plain);
            for (j, obs) in sens.iter().enumerate() {
                if !valid || obs.df_deta.len() != model.n_eta {
                    valid = false;
                    break;
                }
                let mult_row = mult.and_then(|rows| rows.get(j)).map(Vec::as_slice);
                let p_row = p_rows.get(j);
                // Same rule as the ordinary gradient: a CENS flag is a censored kernel
                // only under `bloq_method = m3`; otherwise the row scores Gaussian.
                let cens = if m3 { subject.cens.get(j).copied().unwrap_or(0) } else { 0 };
                let Some((coef, _, coef_p, _)) = residual_inner_obs(
                    model,
                    err_keys[j],
                    subject.observations[j],
                    obs.f,
                    &params.sigma.values,
                    mult_row,
                    1.0,
                    false,
                    cens,
                    frozen_var_preds.map(|f0| f0[j]),
                    p_row.map_or(0.0, |p| p.f),
                    variances.at(err_keys[j]),
                ) else {
                    valid = false;
                    break;
                };
                for k in 0..model.n_eta {
                    gradient[k] +=
                        coef * obs.df_deta[k] + p_row.map_or(0.0, |p| coef_p * p.df_deta[k]);
                }
            }
            let mut htilde = DMatrix::zeros(model.n_eta, model.n_eta);
            valid = valid
                && GaussNewton {
                    model,
                    subject,
                    params,
                    mult,
                    err_keys,
                    frozen: frozen_var_preds,
                    prior_inv: params.omega.inv.as_slice(),
                    densities: &model.eta_densities,
                }
                .metric(eta, &rows, &[], htilde.as_mut_slice());
            htilde.fill_upper_triangle_with_lower_triangle();
            *obs_grad_recycle = rows;
            // The non-Gaussian blocks; one that declines declines the fused gradient too.
            let endpoints = if subject.obs_records.is_empty() {
                Some(Vec::new())
            } else {
                non_gaussian_eta_grad(model, subject, &params.theta, eta)
            };
            if let (true, Some(endpoints)) =
                (valid && htilde.iter().all(|v| v.is_finite()), endpoints)
            {
                let prior = &params.omega.inv * DVector::from_column_slice(eta);
                for (g, p) in gradient.iter_mut().zip(prior.iter()) {
                    *g += p;
                }
                crate::stats::eta_density::add_half_grad(
                    &model.eta_densities,
                    eta,
                    &params.omega.inv,
                    &params.theta,
                    &mut gradient,
                );
                for (g, q) in gradient.iter_mut().zip(&endpoints) {
                    *g += q;
                }
                if gradient.iter().all(|v| v.is_finite()) {
                    return Some((htilde, Some(gradient)));
                }
            }
        }
    }
    // A subject with no Gaussian rows has no Gauss–Newton metric to seed from: `H̃` would be
    // `Ω⁻¹` plus the endpoint term's curvature, a second-order pass of the term per solve that
    // returns no fused gradient. Measured on #2482's endpoint-only fits (bobyqa, best of 4),
    // the unseeded solve is faster on every one — tte_gompertz 0.079 → 0.037 s,
    // tte_competing_risks 0.060 → 0.043 s, rtte_exponential 0.193 → 0.159 s — at the same
    // OFV, while a joint PK-TTE subject keeps the seed it gains from (0.72 vs 1.01 s).
    if !exact && subject.obs_times.is_empty() {
        return None;
    }
    // The full seed is a metric only (no fused gradient), valid under a frozen variance for
    // the reason given at `frozen_var_preds` above: the unified recording's exact Hessian
    // (Laplace) or `H̃`.
    let unified = if exact {
        crate::sens::ode_provider::adjoint::exact_inner_hessian(model, subject, params, eta)
    } else {
        crate::sens::ode_provider::adjoint::exact_htilde(model, subject, params, eta)
    };
    unified.map(|h| (h, None))
}

/// Terminal `(∂f/∂η Jacobian, exact conditional η-Hessian)` at the converged EBE, from one
/// second-order provider pass, for Laplace/AGQ to reuse instead of recomputing the anchor.
///
/// The Hessian is only reusable if it is **the matrix `agq::anchor_hessian(Exact)` would
/// compute at this η̂**, so this gates on the same model-level predicate that arm does
/// (`analytic_score_supported`). Without the gate a joint PK-TTE / discrete / CTMM subject —
/// or any model under `gradient = fd` — would hand back `Ω⁻¹ + Gaussian curvature`, which
/// the provider serves happily but which omits the hazard/endpoint curvature the anchor's
/// FD sweep includes, and the objective-only Laplace path would minimise a `½log|H|` that
/// disagrees with the reported one.
pub(crate) fn analytic_terminal_work(
    model: &CompiledModel, subject: &Subject, params: &ModelParameters, eta: &[f64],
) -> Option<(DMatrix<f64>, DMatrix<f64>)> {
    if iov_route(model, subject) {
        return None;
    }
    if !crate::estimation::gauss_hermite::analytic_score_supported(model) {
        return None;
    }
    // `∂f/∂η` and the exact Hessian from one tape-free recording each.
    use crate::sens::ode_provider::adjoint::{exact_eta_jacobian, exact_inner_hessian};
    let (mut jac, h) = (
        exact_eta_jacobian(model, subject, &params.theta, &params.sigma.values, eta)?,
        exact_inner_hessian(model, subject, params, eta)?,
    );
    if jac.nrows() != subject.obs_times.len() {
        return None;
    }
    overwrite_frem_pseudo_obs_rows(&mut jac, model, subject, model.n_eta);
    Some((jac, h))
}

/// `FERX_NO_TERMINAL_HESSIAN_REUSE=1` — internal A/B switch that keeps Laplace/AGQ
/// recomputing the anchor Hessian from scratch on objective-only evaluations.
fn terminal_hessian_reuse_enabled() -> bool {
    static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ENABLED.get_or_init(|| {
        std::env::var("FERX_NO_TERMINAL_HESSIAN_REUSE").map(|v| v != "1").unwrap_or(true)
    })
}

/// How the inner dense BFGS seeds its initial inverse metric.
///
/// Derived per call from the stage's `FitOptions` ([`InnerHessianSeed::for_options`]) and
/// threaded explicitly to the solve — never process state. A global here raced: two
/// concurrent `fit()`s (a bootstrap, or the unit-test binary) with different methods would
/// flip each other's seed mid-fit, and a `predict()` after a fit inherited the last stage's
/// choice. Callers outside an estimation stage (post-fit `predict`, VPC, covariance, SAEM)
/// pass [`InnerHessianSeed::None`] and run the historical unseeded solve.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) enum InnerHessianSeed {
    /// Historical identity / diagonal-preconditioner metric.
    #[default]
    None,
    /// The positive conditional Gauss–Newton (Almquist `H̃`) metric — the FO-family and
    /// multi-node AGQ seed.
    GaussNewton,
    /// The exact conditional Hessian `∂²nll/∂η²` — one-node Laplace's own anchor.
    Exact,
}

impl InnerHessianSeed {
    /// The seed for a stage running `options` (#1389). FOCE and FOCEI intentionally share the
    /// positive conditional Gauss-Newton metric: their EBE objective is identical, and their
    /// distinct interaction/non-interaction Hessians enter the population marginal, not this
    /// inner solve. Multi-node AGQ — under either anchor, so `laplace, n_agq > 1` included —
    /// uses that same robust metric; one-node Laplace uses its exact conditional Hessian,
    /// the matrix its own `½log|H|` correction is built from. Both pass through the same SPD
    /// Cholesky gate and prior-metric fallback in [`seed_h_inv`].
    /// `FERX_NO_INNER_HESSIAN_SEED=1` is the internal A/B switch back to `None`.
    pub(crate) fn for_options(options: &crate::types::FitOptions) -> Self {
        static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        let enabled = *ENABLED.get_or_init(|| {
            std::env::var("FERX_NO_INNER_HESSIAN_SEED").map(|v| v != "1").unwrap_or(true)
        });
        if !enabled {
            return Self::None;
        }
        use crate::types::EstimationMethod;
        match (options.method, options.agq_nodes()) {
            (_, Some(1)) => Self::Exact,
            (_, Some(_)) => Self::GaussNewton,
            (
                EstimationMethod::Foce
                | EstimationMethod::FoceI
                | EstimationMethod::FoceGn
                | EstimationMethod::FoceGnHybrid,
                None,
            ) => Self::GaussNewton,
            _ => Self::None,
        }
    }
}

/// Where an EBE search evaluates the residual variance (#1722, #319).
///
/// The individual objective an inner solve minimises is
/// `½[Σⱼ (yⱼ − fⱼ(η))²/Vⱼ + log Vⱼ] + ½ηᵀΩ⁻¹η`. Every estimator except one scores `Vⱼ`
/// at the conditional prediction `fⱼ(η)`. Non-interaction FOCE (NONMEM `METHOD=1`
/// without `INTER`) does not: its Sheiner–Beal marginal takes the residual variance at
/// the population prediction `f(η = 0)` — `R⁰` — and so does its EBE search, holding
/// `Vⱼ = R⁰ⱼ` constant while `η` moves. Scoring `V` at `f(η)` in the search while the
/// marginal uses `R⁰` linearises the marginal around the mode of a *different*
/// objective: on `warfarin_iov` (σ ≈ 21%) that put ferx's FOCE OFV 0.74 below NONMEM's
/// without IOV and 1.28 below it with IOV, with every subject's EBEs off.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) enum EbeVariance {
    /// `V` at the conditional prediction `f(η)` — FOCEI, Laplace/AGQ, SAEM, IMP/IMPMAP,
    /// Bayes and VI under interaction, and every caller outside an estimation stage.
    #[default]
    Conditional,
    /// `V` held at `R⁰ = V(f(η = 0))` for the whole search — non-interaction FOCE with a
    /// prediction-dependent error model.
    Population,
}

impl EbeVariance {
    /// The variance convention for a stage running `method` with `interaction`: the
    /// **single** decision every FOCE-path caller reads, so the EBE search and the
    /// marginal it feeds cannot disagree about it.
    ///
    /// `Population` exactly when the marginal these EBEs feed is the Sheiner–Beal one —
    /// interaction off and no quadrature — and the error model's variance depends on the
    /// prediction. Keyed on the **marginal**, not on the estimator: the `interaction`
    /// flag is what `foce_subject_nll` reads, so `method = foce` with a caller-supplied
    /// `interaction = true` scores (and must solve EBEs for) the FOCEI marginal, while a
    /// non-interaction SAEM, IMP, Bayes or VI fit reports its OFV, covariance and SIR
    /// weights through the Sheiner–Beal one and needs the frozen EBEs for those (the
    /// estimators' own E-steps sample the conditional posterior and never come here).
    /// Additive error is `Conditional`: its variance is constant in `f`, so the two
    /// conventions are the same objective and the conditional path stays bit-identical.
    pub(crate) fn for_stage(
        method: crate::types::EstimationMethod, interaction: bool, n_agq: usize,
        model: &CompiledModel,
    ) -> Self {
        let sheiner_beal =
            !interaction && crate::types::FitOptions::agq_nodes_for(method, n_agq).is_none();
        if sheiner_beal && model.has_f_dependent_variance() {
            Self::Population
        } else {
            Self::Conditional
        }
    }

    /// [`Self::for_stage`] for a stage's resolved options.
    pub(crate) fn for_options(options: &crate::types::FitOptions, model: &CompiledModel) -> Self {
        Self::for_stage(options.method, options.interaction, options.n_agq, model)
    }
}

/// Whether a stage running `options` scores an IOV subject with FREM rows as the constant
/// `IOV_FREM_REFUSAL_NLL` (the FOCE-family marginal, quadrature excluded: its integrand scores
/// the subject itself), so that subject's EBE search changes nothing ([`InnerSolvePolicy::skip_refused`]).
pub(crate) fn skips_refused_subjects(options: &crate::types::FitOptions) -> bool {
    use crate::types::EstimationMethod;
    matches!(
        options.method,
        EstimationMethod::Foce
            | EstimationMethod::FoceI
            | EstimationMethod::FoceGn
            | EstimationMethod::FoceGnHybrid
    ) && options.agq_nodes().is_none()
}

/// Per-call inner-solve policy: the BFGS seed and whether to retain the terminal exact
/// Hessian (see `find_ebe_impl`). `Default` is the historical solve.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct InnerSolvePolicy {
    pub(crate) seed: InnerHessianSeed,
    /// Where the search scores the residual variance ([`EbeVariance`], #1722).
    pub(crate) ebe_variance: EbeVariance,
    /// Retain `EbeResult::terminal_hessian` — a full second-order provider pass per subject.
    /// Only the objective-only Laplace/AGQ evaluation under the exact anchor reads it.
    pub(crate) capture_terminal_hessian: bool,
    /// Enable the bounded analytical-EBE work policy used by normal FOCE/FOCEI outer
    /// evaluations: a shorter exact-objective line search and final-iterate certification
    /// at the requested tolerance. Diagnostic, covariance, ODE/FREM, FD, and AGQ/Laplace
    /// solves keep strict behaviour.
    pub(crate) accelerate_exact_outer: bool,
    /// Size `N` of the Sobol screen a cold multi-start runs before its per-coordinate
    /// scan (#2013, `FitOptions::inner_screen`). `0`, the `Default`, is the historical
    /// solve with no screen.
    pub(crate) screen: usize,
    /// Run the cold multi-start's flip-flop twin seed before its screen (#2095,
    /// `FitOptions::inner_twin_seed`). `false`, the `Default`, is the historical solve with
    /// no twin seed.
    pub(crate) twin_seed: bool,
    /// The pass's `eta_init` are converged modes already solved at these same parameters,
    /// so a subject handed one is a warm start whatever its values ([`is_warm_start`]).
    /// Without it an all-zero `eta_init` reads as the cold placeholder, which is right
    /// everywhere but here: a subject whose mode is exactly zero (no informative
    /// observations, an unused random effect) would be re-scanned. Set only on the first
    /// outer evaluation seeded from the flat-theta pre-flight's EBEs (#2076); `false`, the
    /// `Default`, otherwise.
    pub(crate) init_is_mode: bool,
    /// The pass's `eta_init` are modes an earlier inner pass returned, perhaps at other
    /// parameters, so a subject handed one is a warm start whatever its
    /// values ([`is_warm_start`]), as under `init_is_mode`. Without it a mode that is exactly
    /// zero — a subject with no observations, a random effect no prediction reads — is taken
    /// for the cold placeholder at every evaluation and re-runs the guarded multi-start each
    /// time, which cannot move it: on `examples/mm_iv.ferx` with one unused η, 920 multi-starts
    /// in 470 solves, none of which moved an EBE. The IOV solve's seed and multi-start gates
    /// read it too, for a start that carries κ̂ as well as η̂ (#2900). Unlike `init_is_mode` it
    /// does not say the starts are modes *at these parameters*, so the IOV solve's start
    /// certificates read only that. Set by
    /// [`PrevEtas::Solved`]; `false`, the `Default`, otherwise.
    pub(crate) init_is_warm: bool,
    /// Return a warm start unchanged when [`FallbackCertifier::certifies_in_place`] already
    /// certifies it, without running the search (#2279). A point the inner solve returned as
    /// converged passes that certificate, so it is a fixed point of a re-solve under this
    /// flag on every platform; without it, a fallback-certified η̂ (gradient norm just above
    /// `tol`, the mode resolved by the Newton or resolution arm) re-enters BFGS, stalls, and
    /// the Nelder–Mead fallback moves it by a rounding-level amount whose size is libm-
    /// dependent. Set only by the SIR draw scorer, and only when it scores at the very
    /// parameters the warm start was certified at (the fit's estimates): elsewhere the start
    /// is stale, the certificate's resolution arm could keep it with a Newton step above `tol`,
    /// and its FD Hessian would cost every draw `2·n_eta` gradients per subject. `false`, the
    /// `Default`, otherwise. The IOV inner solve does not read it.
    pub(crate) keep_certified_start: bool,
    /// An IOV subject's warm solve starts unseeded, as before #2549, whatever `seed` says.
    /// Set by the profiled fit's passes: its convergence rule is calibrated on the unseeded
    /// solve's endpoints, and on A2's (50, 6, 2) start the seeded warm solves, equal to
    /// tolerance, left it 1.7e-6 above NONMEM and unconverged after four verification legs
    /// (+8.6e-8 converged unseeded). `false`, the `Default`, seeds as `seed` says.
    pub(crate) unseeded_iov_warm: bool,
    /// Do not search an IOV subject the marginal refuses (FREM rows under κ,
    /// [`crate::stats::likelihood::iov_refuses_frem`]): the stage's objective is the constant
    /// `IOV_FREM_REFUSAL_NLL` whatever its EBE is, so the search is wasted work — and its
    /// inner objective scores the FREM rows differently from the marginal, so it was the one
    /// finite-difference route left under κ. The subject reports η̂ = κ̂ = 0 and no
    /// finite-difference gradient. Set by [`Self::for_stage`] for the FOCE family without
    /// quadrature, whose objective is that constant; quadrature, IMP and the rest keep the
    /// solve. `false`, the `Default`, solves.
    pub(crate) skip_refused: bool,
    /// Restart from a small kick of each informative coordinate of the returned EBE and keep a
    /// lower mode ([`kink::kick_restarts`], #3159), where a second mode a barrier away is
    /// otherwise reported as the subject's EBE. `[fit_options] inner_kick`, in every stage
    /// solve, gated by [`kink::kicks_allowed`]: kicked in the final pass only, a fit's #833
    /// recovery scores the warm, unkicked EBEs lower on OFV and reports them (#3159 review).
    /// `Never`, the `Default`.
    pub(crate) kick: InnerKick,
    /// A re-score at fixed parameters warm from a fit's final EBEs (the OFV settlement check,
    /// #2994): `auto` does not kick there ([`kink::kicks_allowed`], #3219). `false`, the
    /// `Default`.
    pub(crate) settling: bool,
}

impl InnerSolvePolicy {
    /// The policy of a stage running `options`: its BFGS seed
    /// ([`InnerHessianSeed::for_options`]) and its residual-variance convention
    /// ([`EbeVariance::for_options`]), with the historical strict solve otherwise. Callers
    /// override only the work flags, so neither stage-derived field is ever a value a call
    /// site chooses (#1722).
    pub(crate) fn for_stage(options: &crate::types::FitOptions, model: &CompiledModel) -> Self {
        Self {
            seed: InnerHessianSeed::for_options(options),
            ebe_variance: EbeVariance::for_options(options, model),
            capture_terminal_hessian: false,
            accelerate_exact_outer: false,
            screen: options.inner_screen,
            twin_seed: options.inner_twin_seed,
            init_is_mode: false,
            init_is_warm: false,
            keep_certified_start: false,
            unseeded_iov_warm: false,
            skip_refused: skips_refused_subjects(options),
            kick: options.inner_kick,
            settling: false,
        }
    }

    /// This policy for a pass whose `eta_init` are `prev` ([`PrevEtas`]).
    pub(crate) fn with_prev_etas(self, prev: PrevEtas) -> Self {
        Self {
            init_is_mode: prev == PrevEtas::ModesHere,
            init_is_warm: prev == PrevEtas::Solved,
            ..self
        }
    }

    /// Whether `eta_init` is a warm start under this pass's certificates ([`is_warm_start`]).
    fn is_warm(&self, eta_init: Option<&[f64]>) -> bool {
        is_warm_start(eta_init, self.init_is_mode || self.init_is_warm)
    }
}

/// What the EBEs an outer driver hands its next inner pass are, which decides whether an
/// all-zero start is the cold placeholder ([`is_warm_start`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum PrevEtas {
    /// The all-zero placeholder of a cold start (a first evaluation, a reset), or nothing
    /// known about them: an all-zero start is cold.
    Placeholder,
    /// Modes an earlier inner pass returned: warm whatever their values
    /// ([`InnerSolvePolicy::init_is_warm`]).
    Solved,
    /// Converged modes at the parameters of this very pass: the flat-theta pre-flight's,
    /// handed to the first evaluation ([`InnerSolvePolicy::init_is_mode`], #2076).
    ModesHere,
}

impl PrevEtas {
    /// What the cache holds once the pass that read it as `self` has run: the modes an inner
    /// pass returned, whether the driver adopted that pass's EBEs or kept the ones it read.
    /// Only a placeholder that nothing replaced stays one.
    pub(crate) fn after_pass(self, adopted: bool) -> Self {
        match self {
            PrevEtas::Placeholder if !adopted => PrevEtas::Placeholder,
            _ => PrevEtas::Solved,
        }
    }
}

/// Aggregate statistics from running the inner loop over all subjects.
#[derive(Debug, Default, Clone)]
pub struct InnerLoopStats {
    /// Subjects whose optimizer did not meet the convergence tolerance.
    pub n_unconverged: usize,
    /// Subjects whose returned η̂ is a fallback's point (`EbeResult::used_fallback`): not the
    /// subjects in whose solve a fallback ran and a multi-start candidate then won (#2589).
    pub n_fallback: usize,
    /// Subjects whose Nelder–Mead stop the stationarity certificate moved to a mode
    /// (`EbeResult::nm_polished`); 0 unless `inner_optimizer = nelder_mead` (#2571).
    pub n_nm_polished: usize,
    /// Subjects hard-rejected at their inner start (pathological ODE+IOV warm-start
    /// NLL). Any non-zero count forces the outer EBE guard to reject the trial,
    /// regardless of `max_unconverged_frac` or the `min_obs` filter (#603 review #1/#2).
    pub n_start_rejected: usize,
    /// Per subject, in population order, `EbeResult::iov_scan_moved`: empty where the
    /// pass did not report it (a mixture's or a stopped pass's counts).
    pub(crate) iov_scan_moved: Vec<bool>,
}

/// The non-IOV inner-EBE cold seed: η = 0, except that every FREM covariate
/// pseudo-observation eta starts at its data-implied mode `cov_obs − TV`.
///
/// Those etas are pinned by their pseudo-observations (precision ≫ prior), so the
/// shift is essentially their exact posterior mode. Starting them at 0 instead
/// leaves them ~±40 off, and the block-Ω⁻¹ PK↔covariate coupling turns that error
/// into a large spurious force on the PK etas — which is what sent a handful of
/// subjects' PK etas running away (V≈e⁻⁹, MAT≈e¹¹) and produced modes with obs-NLL
/// ~1e7–1e8 that wrecked the IMP proposal (issue #406).
///
/// It is a *function* rather than an inline block at the one cold start because the
/// Nelder–Mead fallback needs the same seed (#1349): NM's initial simplex step is
/// `0.05·|ηᵢ|`, or `0.00025` at `ηᵢ = 0`, so a restart from a plain zero vector
/// cannot travel the ±40 a FREM covariate eta needs — it returns a point whose
/// covariate etas are still at zero and whose PK etas have absorbed the resulting
/// force. Returns plain zeros for a non-FREM model, so every non-FREM caller is
/// bit-identical.
fn cold_eta_seed(
    model: &CompiledModel, subject: &Subject, params: &ModelParameters, n_eta: usize,
) -> Vec<f64> {
    let mut eta = vec![0.0; n_eta];
    if let Some(fc) = model.frem_config.as_ref() {
        for (j, &ft) in subject.fremtype.iter().enumerate() {
            if ft == 0 {
                continue;
            }
            if let Some(&(theta_idx, eta_idx)) = fc.fremtype_to_indices.get(&ft) {
                if eta_idx < n_eta
                    && theta_idx < params.theta.len()
                    && j < subject.observations.len()
                {
                    eta[eta_idx] = subject.observations[j] - params.theta[theta_idx];
                }
            }
        }
    }
    eta
}

/// Certifies an EBE that a derivative-free search (Nelder–Mead) returned, on **stationarity at
/// the returned point** — the question the BFGS path asks of its own result (#1527).
///
/// Nelder–Mead stops when its simplex's objective spread falls under `tol`: an absolute spread
/// of the objective, compared against a tolerance the BFGS path applies to a *gradient norm*.
/// The two are in different units — on a bowl of curvature `c` a simplex with spread `< tol`
/// sits at `‖∇‖ ≈ 2√(c·tol)`, ~1e-2 at the default `inner_tol = 1e-5` — so the spread is a fine
/// *stopping* rule and no certificate at all. Measured on `main` before this change, every
/// Nelder–Mead-recovered EBE across the bundled examples reported `converged = true`, at
/// gradient norms up to 2.4e7, which left `InnerLoopStats::n_unconverged`,
/// `max_unconverged_frac` and AGQ's per-subject acceptance structurally blind to them.
///
/// [`Self::certify`] accepts the returned point by the first of four tests that holds:
///
/// 1. **Gradient norm** — `grad_norm_metric(∇l(η̂), stop_precond) < tol`, with the same gradient
///    closure and metric the BFGS stop used (so FREM's preconditioned stop, #406, stays
///    authoritative). The point is returned unchanged.
/// 2. **Newton step** — on an exact objective only: the Hessian of the same gradient closure
///    (central differences) is positive definite, and either
///    * the Newton step `‖H⁻¹∇l(η̂)‖₂ < tol` — η̂ lies within `tol` of its local mode, test 1
///      measured in η units: the two agree at unit curvature and part along stiff directions,
///      where a point ~1e-8 from the mode can carry a gradient far above `tol`; or
///    * the decrease that step predicts, `½∇ᵀH⁻¹∇`, is at or below `INNER_FTOL_REL·(1 + |f|)`
///      — the change the objective-stall stop already treats as flat — so nothing left to gain
///      is resolvable in the objective at all. This arm is what makes the certificate hold
///      at tight `inner_tol`, where the remaining distance to the mode falls below what any
///      line search can resolve.
///
///    Both describe the subjects whose BFGS failed *because* the objective could not resolve
///    the last decrease (measured 1e-22 … 1e-10 on most fallback points across the bundled
///    examples), which is why they reached the fallback at all; reporting them unconverged
///    hands `max_unconverged_frac` subjects that are at their mode — a step-only test made
///    the EBE guard reject every trial of the Schnider NONMEM anchor fit
///    (`tests/schnider_propofol_nonmem.rs`, `inner_tol = 1e-8`; `W_NO_FEASIBLE_EVAL`). An
///    indefinite `H` (a saddle or a non-convex region) fails the test. The test takes the
///    Newton steps it computes and keeps each accepted one, each no worse beyond rounding,
///    whether or not it then certifies ([`FallbackCertifier::newton_certifies`]). Skipped on
///    a numerical objective (below), where a finite-difference Hessian of a noise-floored
///    gradient is not trustworthy and the stall-armed polish decides.
/// 3. **Gradient polish** — the inner BFGS / L-BFGS driver run from η̂ (never Nelder–Mead, even
///    under `inner_optimizer = nelder_mead`), whose own exit is the certificate. It carries the per-iterate objective-stall predicate
///    (`stall_at`, #555 / #1521), so a subject whose objective is numerical (an ODE, or a
///    transit/IG closed form rerouted to its ODE twin) is certified by the stall stop at its
///    noise floor rather than held to a `tol` below it. The polished point replaces η̂ only
///    when the polish certifies it (it is no worse beyond the objective's resolution: every
///    accepted step is an Armijo decrease, or a gradient-verified step whose objective rises by
///    at most `INNER_FTOL_REL·(1 + |f|)` while the gradient norm at least halves, #2270), so the
///    flag always belongs to the returned point (the #1337 rule).
///
/// 4. **Minimum on a kink** — on an exact objective that can have one (`may_kink`): the slope
///    jumps at the point, the gradients on its sides cancel and nothing lower is found beside it
///    ([`kink::kink_minimum`], #3774). Tests 1 to 3 often cannot pass there (test 2 can, from
///    the flatter side, at a loose `tol`), and the guard then rejected starting estimates at
///    which every subject was at its mode.
///
/// A point that passes none of them is reported **unconverged**. It is not necessarily the
/// point handed in: test 2 may have moved it by the Newton steps it accepted before failing
/// (`x⁴` from `x = 1` with `max_iter = 1` comes back uncertified at `x = 2/3`); a failed polish
/// or test 4 leaves it as test 2 left it (#2589).
pub(crate) struct FallbackCertifier<'a> {
    /// The inner search's own gradient closure — the one BFGS used, so the two agree.
    pub(crate) grad: &'a dyn Fn(&[f64]) -> Vec<f64>,
    /// BFGS `H0` preconditioner (FREM only; `None` → identity).
    pub(crate) precond: Option<&'a [f64]>,
    /// Stopping-metric preconditioner, as in the BFGS `gnorm < tol` test (FREM only).
    pub(crate) stop_precond: Option<&'a [f64]>,
    /// Per-iterate objective-stall predicate (see `inner_stall_enabled_at`).
    pub(crate) stall_at: &'a dyn Fn(&[f64]) -> bool,
    /// Whether the objective can have a kink ([`kink::may_kink`]): test 4 runs.
    pub(crate) may_kink: bool,
    pub(crate) n: usize,
    pub(crate) max_iter: usize,
    pub(crate) tol: f64,
}

/// How [`FallbackCertifier`] certified a point.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Certified {
    /// The point handed in, bit for bit: the gradient test, or the Newton test with no step
    /// taken.
    AsGiven,
    /// A point the certificate moved to: Newton steps, or the gradient polish.
    Moved,
}

impl FallbackCertifier<'_> {
    /// Whether `x` is a certified stationary point of `obj`; may move `x` to a polished,
    /// certified point that is no worse (see the type's docs). A non-finite `x` is never
    /// certified.
    pub(crate) fn certify(&self, obj: &dyn Fn(&[f64]) -> f64, x: &mut Vec<f64>) -> bool {
        self.certify_within(obj, x, &|_| true)
    }

    /// Certifies the point a multi-start or kick put in place of `from`, the point this solve had
    /// certified or refused: a descent's own exit cannot pass on a kink (#3774). Returns whether
    /// it ran, since it may have moved `x`. Only where test 4 runs; elsewhere the exit stands.
    fn certify_adopted(
        &self, obj: &dyn Fn(&[f64]) -> f64, from: &[f64], x: &mut Vec<f64>, exit: &mut InnerExit,
    ) -> bool {
        let run = self.may_kink && !exit.converged() && x != from && !(self.stall_at)(x);
        if run {
            *exit = InnerExit::certified(self.certify(obj, x));
        }
        run
    }

    /// A Nelder–Mead recovery from `seed`, certified: NM runs on its own stopping rule, then
    /// [`Self::certify_within`] decides the flag (and may polish the point). The FREM
    /// re-centring arm and both runaway-EBE guards recover through this, so no Nelder–Mead
    /// end point reaches a caller with the simplex spread as its certificate.
    fn nelder_mead_recover(
        &self, obj: &dyn Fn(&[f64]) -> f64, seed: Vec<f64>, admissible: &dyn Fn(&[f64]) -> bool,
    ) -> (Vec<f64>, bool) {
        #[cfg(test)]
        NM_FALLBACKS.with(|c| c.set(c.get() + 1));
        let mut x = seed;
        nelder_mead_minimize(obj, &mut x, self.n, self.max_iter * 5, self.tol);
        let ok = self.certify_within(obj, &mut x, admissible);
        (x, ok)
    }

    /// Whether [`Self::certify`] would certify `x` **without moving it**: the gradient norm is
    /// below `tol`, or (off the objective-stall regime, as in `certify`) the Newton step at `x`
    /// is below `tol` or its predicted gain is below the objective's resolution. The test a
    /// converged inner solve's own end point passes, so a re-solve that checks it first
    /// returns that point unchanged (`InnerSolvePolicy::keep_certified_start`, #2279). Unlike
    /// [`Self::newton_certifies`] it takes no Newton step before the resolution arm, so it is
    /// sound only at the parameters `x` was certified at — not as a shortcut for a moved one.
    fn certifies_in_place(&self, obj: &dyn Fn(&[f64]) -> f64, x: &[f64]) -> bool {
        if !x.iter().all(|v| v.is_finite()) {
            return false;
        }
        let g = (self.grad)(x);
        let gnorm = grad_norm_metric(&g, self.stop_precond);
        if gnorm.is_finite() && gnorm < self.tol {
            return true;
        }
        !(self.stall_at)(x) && self.newton_certifies_at(obj, x, &g)
    }
    /// The Newton-step and resolution arms of the certificate at `x` as it stands: `‖H⁻¹g‖ <
    /// tol`, or `½gᵀH⁻¹g ≤ INNER_FTOL_REL·(1 + |f|)`. Shared by [`Self::newton_certifies`]'s
    /// final check and [`Self::certifies_in_place`], so the two cannot drift.
    fn newton_certifies_at(&self, obj: &dyn Fn(&[f64]) -> f64, x: &[f64], g: &[f64]) -> bool {
        let Some(newton) = self.pd_newton_step(x, g) else {
            return false;
        };
        let f = obj(x);
        let decrement = 0.5 * DVector::from_column_slice(g).dot(&newton);
        newton.norm() < self.tol || (f.is_finite() && decrement <= INNER_FTOL_REL * (1.0 + f.abs()))
    }
    /// [`Self::certify`], also saying whether the certified point is the one handed in
    /// (`None`: not certified; `x` may still have been moved by Newton steps the certificate
    /// accepted before it failed). Under `inner_optimizer = nelder_mead`
    /// this is what tells a subject whose Nelder–Mead stop was already a mode from one the
    /// gradient had to move there (#2571). Decided by comparing bits, not by which test
    /// fired: the Newton test takes steps too, so "certified by Newton" does not mean
    /// "unmoved".
    pub(crate) fn certify_moved(
        &self, obj: &dyn Fn(&[f64]) -> f64, x: &mut Vec<f64>,
    ) -> Option<Certified> {
        let start: Vec<u64> = x.iter().map(|v| v.to_bits()).collect();
        self.certify(obj, x).then(|| {
            if x.iter().map(|v| v.to_bits()).eq(start) {
                Certified::AsGiven
            } else {
                Certified::Moved
            }
        })
    }

    /// [`Self::certify`], accepting a polished point only when `admissible` holds there. The
    /// runaway-EBE guard (#958) uses it: it recovers with Nelder–Mead precisely because the
    /// gradient there may not be trustworthy, so a gradient polish that marches back past the
    /// runaway limit must not be the point it returns.
    fn certify_within(
        &self, obj: &dyn Fn(&[f64]) -> f64, x: &mut Vec<f64>, admissible: &dyn Fn(&[f64]) -> bool,
    ) -> bool {
        if !x.iter().all(|v| v.is_finite()) {
            return false;
        }
        let g = (self.grad)(x);
        // `is_finite` before the comparison: a NaN gradient must not certify (and
        // `NaN < tol` is already false, but an infinite metric from a finite-but-huge
        // component should read as "not stationary", which it does).
        let gnorm = grad_norm_metric(&g, self.stop_precond);
        if gnorm.is_finite() && gnorm < self.tol {
            return true;
        }
        if !(self.stall_at)(x) && self.newton_certifies(obj, x, &g, admissible) {
            return true;
        }
        // A gradient driver, whatever `inner_optimizer` selects: under `nelder_mead` the
        // fit-scoped dispatch (`inner_minimize_with_grad`) would hand the polish straight back
        // to Nelder–Mead, whose exit is the simplex spread this certificate exists to replace
        // (#1527 review). `inner_use_lbfgs` keeps an explicit `bfgs` / `lbfgs` choice and the
        // `auto` dimension rule, and sends `nelder_mead` to dense BFGS.
        let mut polished = x.clone();
        let ok = if inner_use_lbfgs(self.n, false) {
            lbfgs_core(
                obj,
                self.grad,
                &mut polished,
                self.n,
                self.max_iter,
                self.tol,
                self.precond,
                self.stop_precond,
                self.stall_at,
                false,
            )
        } else {
            dense_bfgs_core(
                obj,
                self.grad,
                &mut polished,
                self.n,
                self.max_iter,
                self.tol,
                self.precond,
                None,
                self.stop_precond,
                self.stall_at,
                false,
            )
        };
        if !ok || !polished.iter().all(|v| v.is_finite()) || !admissible(&polished) {
            if !self.may_kink || (self.stall_at)(x) {
                return false;
            }
            let at_kink = kink::kink_minimum(obj, self.grad, x).filter(|p| admissible(p));
            return at_kink.map(|p| *x = p).is_some();
        }
        // No objective comparison against the handed-in point: both drivers take only steps
        // that pass the Armijo test along a descent direction (`backtracking_line_search`), or
        // gradient-verified steps whose objective rises by at most `INNER_FTOL_REL·(1 + |f|)`
        // while the gradient norm at least halves (`exact_step_verified_by_gradient`, #2270).
        // So a polished point is no worse than its start beyond the objective's resolution.
        // An exact comparison would undo exactly those verified steps; a comparison with that
        // slack could not fail, and no test could pin it (#1527 mutation sweep).
        *x = polished;
        true
    }

    /// Test 2 of [`Self::certify`]: the Hessian of `grad` at `x` (symmetrised central
    /// differences, `2n` gradient evaluations) is positive definite, and the point is within
    /// `tol` of its mode by the Newton step `‖H⁻¹g‖₂`, by the gradient norm after the step, or
    /// by the resolution arm (`½gᵀH⁻¹g ≤ INNER_FTOL_REL·(1 + |f|)`). Any non-finite entry, or a
    /// failed Cholesky, is "not certified".
    ///
    /// **Takes the Newton step it computes** (up to [`NEWTON_CERT_STEPS`]), keeping each only
    /// when it is admissible and either lowers the objective or, within the objective's
    /// rounding, lowers the gradient norm — so `x` is never made worse beyond rounding. The
    /// resolution arm alone used to certify a point without moving it: at curvature ~100 it
    /// admits `‖∇l‖ ~ 1e-4`, so a fallback EBE asked for `tol = 1e-12` came back ~1e-6 from its
    /// mode (measured `‖∇l‖` up to 3e-7 on a one-compartment oral fixture). The FOCEI objective
    /// is not stationary in η, so that miss enters the marginal to first order. The step
    /// converges quadratically from there, so the requested `tol` is met wherever the
    /// objective can resolve it, and the resolution arm still certifies the rest.
    fn newton_certifies(
        &self, obj: &dyn Fn(&[f64]) -> f64, x: &mut Vec<f64>, g: &[f64],
        admissible: &dyn Fn(&[f64]) -> bool,
    ) -> bool {
        let n = x.len();
        let mut g = g.to_vec();
        for _ in 0..NEWTON_CERT_STEPS.min(self.max_iter) {
            let Some(newton) = self.pd_newton_step(x, &g) else {
                return false;
            };
            let step_norm = newton.norm();
            if !step_norm.is_finite() {
                return false;
            }
            if step_norm < self.tol {
                return true;
            }
            let f = obj(x);
            let cand: Vec<f64> = (0..n).map(|i| x[i] - newton[i]).collect();
            // Kept when the objective falls, or — once the step's predicted gain is below what
            // the objective can resolve — when it stays within its rounding and the gradient
            // norm falls: there the exact gradient is the only instrument that can still see
            // the mode, and a PD Newton step that shrinks it is moving toward it.
            let accepted = if cand.iter().all(|v| v.is_finite()) && admissible(&cand) {
                let fc = obj(&cand);
                let rounding = 8.0 * f64::EPSILON * (1.0 + f.abs());
                if fc <= f {
                    Some((self.grad)(&cand))
                } else if fc <= f + rounding {
                    let gc = (self.grad)(&cand);
                    (grad_norm_metric(&gc, self.stop_precond)
                        < grad_norm_metric(&g, self.stop_precond))
                    .then_some(gc)
                } else {
                    None
                }
            } else {
                None
            };
            let Some(gc) = accepted else {
                // The resolution arm. `½gᵀH⁻¹g` is what a full Newton step would still gain;
                // when it is no larger than the relative change the objective-stall stop
                // already treats as *flat* (`INNER_FTOL_REL`, #555), no step from here is
                // distinguishable from rounding in the objective, and the point is a mode to
                // the precision the objective defines. This is what makes the certificate
                // independent of `tol`: at `inner_tol = 1e-8` a well-curved η sits ~1e-7 from
                // its mode before the line search can no longer resolve a decrease, so a step
                // test alone reported the converged subjects of the Schnider NONMEM anchor fit
                // unconverged and the EBE guard rejected its start (#1527).
                let decrement = 0.5 * DVector::from_column_slice(&g).dot(&newton);
                return f.is_finite() && decrement <= INNER_FTOL_REL * (1.0 + f.abs());
            };
            *x = cand;
            g = gc;
            let gnorm = grad_norm_metric(&g, self.stop_precond);
            if gnorm.is_finite() && gnorm < self.tol {
                return true;
            }
        }
        // Still short of `tol` after the steps: certified by the resolution arm at the point
        // they reached, as before.
        self.newton_certifies_at(obj, x, &g)
    }

    /// Whether a gradient search's unconverged end point `x` is already at its mode: the Newton
    /// step there is positive definite and the decrease it predicts, `½gᵀH⁻¹g`, is at or below
    /// the objective's resolution `INNER_FTOL_REL·(1 + |f|)` — no step could still be verified
    /// by the objective, which is why the search stopped. Then [`Self::newton_certifies`]
    /// carries `x` on toward `tol` and decides the flag, as it does for a fallback point. A
    /// point short of its mode (a starved `inner_maxiter`, a hard search) predicts a resolvable
    /// decrease and is left unchanged for the fallback (#2497).
    fn certifies_partial_at_mode(&self, obj: &dyn Fn(&[f64]) -> f64, x: &mut Vec<f64>) -> bool {
        if !x.iter().all(|v| v.is_finite()) {
            return false;
        }
        let g = (self.grad)(x);
        let Some(newton) = self.pd_newton_step(x, &g) else {
            return false;
        };
        let f = obj(x);
        let decrement = 0.5 * DVector::from_column_slice(&g).dot(&newton);
        f.is_finite()
            && decrement <= INNER_FTOL_REL * (1.0 + f.abs())
            && self.newton_certifies(obj, x, &g, &|_| true)
    }

    /// `H⁻¹g` for the central-difference Hessian of `grad` at `x`, or `None` when `g` or `H`
    /// is non-finite or `H` is not positive definite.
    fn pd_newton_step(&self, x: &[f64], g: &[f64]) -> Option<DVector<f64>> {
        let n = x.len();
        if n == 0 || !g.iter().all(|v| v.is_finite()) {
            return None;
        }
        let mut h = DMatrix::<f64>::zeros(n, n);
        let mut probe = x.to_vec();
        for j in 0..n {
            let step = NEWTON_CERT_FD_STEP * (1.0 + x[j].abs());
            probe[j] = x[j] + step;
            let gp = (self.grad)(&probe);
            probe[j] = x[j] - step;
            let gm = (self.grad)(&probe);
            probe[j] = x[j];
            for i in 0..n {
                h[(i, j)] = (gp[i] - gm[i]) / (2.0 * step);
            }
        }
        let h = (&h + h.transpose()) * 0.5;
        if !h.iter().all(|v| v.is_finite()) {
            return None;
        }
        let chol = h.cholesky()?;
        Some(chol.solve(&DVector::from_column_slice(g)))
    }
}

/// Newton steps the fallback certificate may take ([`FallbackCertifier::newton_certifies`]),
/// and never more than the caller's iteration budget (`max_iter`). From a point the resolution
/// arm would have certified the step converges quadratically, so two or three reach the
/// requested `tol`; the bound keeps a step that cannot (a noisy or barely-convex objective)
/// from costing more than a few Hessians.
const NEWTON_CERT_STEPS: usize = 3;

/// Relative central-difference step for the Hessian in the fallback's Newton-step certificate
/// ([`FallbackCertifier`] test 2): `h_j = NEWTON_CERT_FD_STEP·(1 + |η_j|)`. The certificate needs
/// `H` only to the accuracy that decides `‖H⁻¹∇‖ < tol` — a few significant digits — and this
/// step sits well clear of both the truncation (`O(h²)`) and rounding (`O(ε/h)`) regimes for the
/// analytic and finite-difference inner gradients.
const NEWTON_CERT_FD_STEP: f64 = 1e-5;

/// Inner-EBE fallback shared by [`find_ebe`] and [`find_ebe_iov`], invoked when the inner
/// BFGS reports non-convergence. Keeps the lower-objective of the BFGS partial and a single
/// Nelder–Mead restart, so a `false`-on-a-converged search (gradient-noise floor / line-
/// search exhaustion at the mode, #555) cannot have its correct η̂ discarded by an NM
/// restart that wanders into a worse basin. The same policy serves IOV and non-IOV so the
/// two paths cannot drift into contradictory convergence behaviour.
///
/// The restart seeds from the BFGS `partial` when `ebe_warm_start` is set (it sits on the
/// steep prior slope, so NM reaches the mode in fewer steps), else from `cold_seed` (η=0
/// for non-IOV, `[μ, 0…]` for IOV — the historical reset point). One NM solve runs when
/// the restart wins or under `ebe_warm_start`; a second, started from the partial, runs
/// only when a cold restart loses to the partial (see below).
///
/// Returns `(eta, converged)`. The **value** is the lower-objective of the BFGS partial
/// and the NM restart — the substantive #555 fix: the previous code overwrote `eta` with the
/// NM restart unconditionally, discarding a correct partial that BFGS had reached but not
/// gnorm-verified. When the partial wins it is first polished by an NM started from it
/// (never worse than the partial: NM keeps its best vertex).
///
/// `converged` is [`FallbackCertifier::certify`] **of the returned point** — stationarity,
/// not Nelder–Mead's simplex spread (#1527). Until #1527 it was the NM flag of the run that
/// ended at the returned point (which PR #1337 had already corrected from "the restart's flag
/// with the partial's point"), and an NM flag certifies an objective spread, not a mode.
/// A non-finite `obj(partial)` (NaN/∞) makes the partial unusable so the NM result is taken.
fn argmin_inner_fallback(
    obj: &dyn Fn(&[f64]) -> f64, partial: &[f64], cold_seed: &[f64], cert: &FallbackCertifier,
) -> (Vec<f64>, bool) {
    #[cfg(test)]
    NM_FALLBACKS.with(|c| c.set(c.get() + 1));
    let (n, max_iter, tol) = (cert.n, cert.max_iter, cert.tol);
    let partial_f = obj(partial);
    let partial_usable = partial_f.is_finite();
    let warm = ebe_warm_start_enabled() && partial_usable;
    let mut eta_nm = if warm { partial.to_vec() } else { cold_seed.to_vec() };
    // NM's own `frange < tol` exit is its stopping rule only; certification is below.
    nelder_mead_minimize(obj, &mut eta_nm, n, max_iter * 5, tol);
    let f_nm = obj(&eta_nm);
    // Keep the partial unless NM is *strictly* better. Written as a positive comparison so a
    // non-finite `f_nm` (NM diverged) leaves `nm_strictly_better = false` and the finite
    // partial is kept.
    let nm_strictly_better = f_nm < partial_f;
    let mut best = if !partial_usable || nm_strictly_better {
        eta_nm
    } else if warm {
        // Under `ebe_warm_start` the single NM above already ran from the partial and did
        // not beat it, so there is nothing further to polish with NM.
        partial.to_vec()
    } else {
        // The partial wins on objective against a cold restart: polish it with an NM
        // started *from the partial*, keeping the polish only if it is no worse.
        let mut polished = partial.to_vec();
        nelder_mead_minimize(obj, &mut polished, n, max_iter * 5, tol);
        let f_polished = obj(&polished);
        if f_polished.is_finite() && f_polished <= partial_f {
            polished
        } else {
            partial.to_vec()
        }
    };
    let ok = cert.certify(obj, &mut best);
    (best, ok)
}

#[cfg(test)]
thread_local! {
    /// Turns off [`certified_stuck_partial`] (#2497) on this thread, for the tests' mutation
    /// checks.
    pub(crate) static STUCK_PARTIAL_CERT_OFF: std::cell::Cell<bool> =
        const { std::cell::Cell::new(false) };
    /// [`InnerExit::Stuck`] exits of the inner searches on this thread, for the tests'
    /// fixture premises.
    pub(crate) static STUCK_EXITS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
    /// Steps an ODE objective's search asked the gradient to verify
    /// ([`exact_step_verified_by_gradient`], #3282).
    pub(crate) static ODE_GRADIENT_VERIFICATIONS: std::cell::Cell<usize> =
        const { std::cell::Cell::new(0) };
    /// Nelder–Mead recoveries on this thread: `argmin_inner_fallback` and
    /// `FallbackCertifier::nelder_mead_recover` calls.
    pub(crate) static NM_FALLBACKS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

/// Stuck partials [`certified_stuck_partial`] accepted, on every thread: a fit's inner solves
/// run on its pool's workers, which the thread-locals above do not see. Read as a delta by a
/// fit-level test's premise (`profile` tests, #2539).
#[cfg(test)]
pub(crate) static STUCK_CERTIFIED: std::sync::atomic::AtomicUsize =
    std::sync::atomic::AtomicUsize::new(0);

/// Whether an inner search that ended [`InnerExit::Stuck`] is converged at its end point
/// `x`: [`FallbackCertifier::certifies_partial_at_mode`] — the Newton decrement there is
/// already below the objective's resolution, and its Newton steps carry `x` on toward `tol`.
/// Shared by `find_ebe` and `find_ebe_iov`, which then skip the Nelder–Mead fallback.
///
/// Why (#2497): at a tight `inner_tol` (the #2462 verification leg's `1e-10`) a search
/// reaches its mode before the objective can resolve the last decrease. On a 74-subject
/// one-compartment IIV+IOV FOCEI fit, before this rule, 652 of the leg's 3996 IOV solves did, at ‖∇‖ 1e-8 …
/// 2e-6, and each then paid a cold Nelder–Mead restart whose certificate accepted the same
/// point. Only the `Stuck` exit qualifies: a search that ran out of `max_iter` or found no
/// acceptable step keeps the fallback and its cold-restart basin comparison, as before. A
/// stuck search is never an ODE objective's ([`exact_search_stuck`]), so the certificate's
/// FD Hessian is taken on an exact objective (its gradient may still be finite differences).
///
/// The Newton certificate can accept a point by its resolution arm alone, where the objective
/// cannot resolve the last decrease but the gradient still exceeds `tol`. Such a point is
/// treated as a certified Nelder–Mead fallback is (#2539): converged, and on its mode for the
/// profile's adjoint level gradient (`profile::off_mode`), whose error there the resolution
/// arm bounds. `used_fallback` stays false: no restart ran.
fn certified_stuck_partial(
    exit: InnerExit, cert: &FallbackCertifier, obj: &dyn Fn(&[f64]) -> f64, x: &mut Vec<f64>,
) -> bool {
    #[cfg(test)]
    if STUCK_PARTIAL_CERT_OFF.with(|o| o.get()) {
        return false;
    }
    let certified = exit == InnerExit::Stuck && cert.certifies_partial_at_mode(obj, x);
    #[cfg(test)]
    if certified {
        STUCK_CERTIFIED.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    }
    certified
}

/// An ODE-based model that also carries IOV (`κ`) random effects. The inner EBE path for
/// these models is the expensive one this module special-cases (per-vertex ODE +
/// steady-state work), so both the Nelder-Mead skip and the start-rejection gate key off
/// this single classifier (#603 review #8).
///
/// A closed-form transit/IG model with IOV counts too (#814): `n_kappa > 0` routes every one
/// of its subjects to the ODE twin (`effective_for`, #719), so its inner EBE carries the same
/// per-vertex ODE cost as a hand-written `[odes]` IOV model even though the primary's own
/// `ode_spec` is `None`. The reroute is subject-static here (driven by `n_kappa`, not by data),
/// so the model-only classifier is exact.
pub(crate) fn is_ode_iov(model: &CompiledModel) -> bool {
    model.n_kappa > 0 && (model.ode_spec.is_some() || model.absorption_ode_equivalent.is_some())
}

/// Nelder-Mead is a useful last-resort recovery for low-dimensional closed-form EBEs, but
/// it is not a practical recovery strategy for ODE+IOV. A single bad outer line-search
/// point can otherwise launch simplex searches where each vertex is a full ODE and
/// steady-state prediction. Keep the BFGS partial and report the subject unconverged
/// instead; the outer EBE guard can then reject the trial.
fn skip_ode_iov_nm_fallback(model: &CompiledModel) -> bool {
    is_ode_iov(model)
}

const ODE_IOV_START_REJECT_NLL_PER_OBS: f64 = 250.0;
const ODE_IOV_START_REJECT_NLL_MIN: f64 = 1_000.0;

fn reject_ode_iov_inner_start(model: &CompiledModel, n_obs: usize, nll: f64) -> bool {
    if !is_ode_iov(model) {
        return false;
    }
    if !nll.is_finite() {
        return true;
    }
    let threshold =
        ODE_IOV_START_REJECT_NLL_MIN.max(ODE_IOV_START_REJECT_NLL_PER_OBS * n_obs.max(1) as f64);
    nll > threshold
}

/// Whether the inner BFGS objective-stall convergence stop should be enabled for this subject.
///
/// The stall stop (`#555`) exists to tolerate the adaptive-RK45 gradient-noise floor of an ODE
/// objective, which can sit above `tol` and block the pure `gnorm < tol` criterion. It must key
/// off the **effective** model, not the raw one: a closed-form transit/IG subject rerouted to its
/// ODE twin (TV-cov / `TIME` / IOV — `effective_for`, #719/#814) evaluates its objective on the
/// twin's RK45 integration and so carries that same noise floor, even though the primary model is
/// analytic (`ode_spec == None`). Basing the flag on `model.ode_spec` left it `false` for every
/// rerouted subject, so one that dropped to the FD inner gradient could run to `MAX_INNER` and
/// return an under-converged EBE.
///
/// The reroute considered here is subject-static (TV-cov / `TIME` / IOV via `effective_for`), so
/// a non-rerouted subject — including a constant-parameter, in-domain subject of a twin-carrying
/// model, or a purely analytic model — keeps the exact `gnorm < tol` stop and never stalls out.
/// (Its steps are not those of releases before #2270: an exact objective's search takes
/// gradient-verified sub-resolution steps and the relative curvature-pair gate — see
/// [`choose_step`] and [`curvature_pair_accepted`].) `effective_for` returns `self` without
/// building the twin for those, so this adds no cost on the common path.
///
/// **This is the subject-static half only**, and no solve calls it any more: the non-IOV inner
/// solve reads `EvalRoute::at` (the test seam `inner_stall_enabled_at`) and the IOV solve [`inner_stall_enabled_at_iov`],
/// because since #1560 an IOV transit/IG subject is no longer on its twin subject-statically —
/// the absorption walk serves it exactly unless its per-occasion parameters put a (dose,
/// interval) pair in flip-flop. Kept for the tests that assert this half is blind to that.
#[cfg(test)]
fn inner_stall_enabled(model: &CompiledModel, subject: &Subject) -> bool {
    model.effective_for(subject).ode_spec.is_some()
}

/// [`inner_stall_enabled`] extended with the **parameter-dependent** flip-flop reroute
/// (#1519).
///
/// `effective_for` sees only the subject-static reroutes. An IG closed form is *also*
/// rerouted to its ODE twin whenever the individual parameters leave the exponential-tilting
/// domain (`ke ≥ 1/(2·MAT·CV²)`) — the flip-flop regime, decided per `(θ, η)` by
/// [`crate::pk::effective_model_for_eval`]. (Transit was too, `ke ≥ KTR`, until #3258 served
/// every rate in closed form; the measurements below are of that transit reroute.) That reroute is the one the outer
/// loop walks into: the fit starts in-domain and closed form, then `θ` drifts across the
/// abscissa and every likelihood evaluation for the subject becomes an RK45 solve.
///
/// Keying the stall stop on `effective_for` alone left it `false` for exactly those subjects, so
/// they were held to the exact `gnorm < tol` criterion against an objective carrying the RK45
/// noise floor — a target they cannot reach. Measured on `examples/one_cpt_transit.ferx` +
/// `data/datsim_oral.csv` (100 subjects, FOCEI, `inner_tol = 1e-5`), instrumenting every one of
/// the fit's 19,924 inner solves:
///
/// | | n | exits on `gnorm < tol` | ‖∂l/∂η‖ median | analytic-vs-FD gradient |
/// |---|---|---|---|---|
/// | closed form (in domain) | 1,529 | **1,529 (100%)** | 1.3e-6 | 6.9e-9 |
/// | flip-flop → ODE twin | 18,395 | 9,626 (52%) | up to 3.5e0 | 1.2e-4 … 4.0e-4 |
///
/// **Every** non-converged exit in the fit — 4,957 that exhausted `inner_maxiter = 200` and
/// 3,812 whose line search found no representable decrease — was a flip-flop-rerouted solve, and
/// none of the in-domain closed-form solves failed. Each of those 8,769 failures then bought a
/// Nelder–Mead recovery of up to `5 · inner_maxiter` iterations, which is where the fit's wall
/// clock went: 142.6 s before, 3.5 s after (41×), OFV 1215.9771 → 1215.9777.
///
/// **This is a predicate on one iterate, not a property of the solve.** The flip-flop regime
/// is η-dependent and the search moves η, so a solve can start inside the closed form's domain
/// and cross the abscissa partway through — at which point its objective is an RK45 integration
/// and needs the stall stop just as much as one that started there. The first cut of this fix
/// read the predicate once, at the start point, and missed exactly that case (PR #1521 review):
/// on the fixture below, `TVCL = 4.0` starts at `ke = 0.0364 < KTR = 0.0417` and walks `η_CL` to
/// `+0.255`, where `ke = 0.0470`, and the solve still bought the Nelder–Mead recovery. So
/// [`dense_bfgs_core`] and [`lbfgs_core`] call this at the current iterate each pass and latch
/// the result; see the latch comment there for why it is monotone rather than a fresh read. The
/// value at the *start* point still decides the two policies that have to be fixed before the
/// search runs (`short_line_search`, `certify_partial`).
///
/// Bit-identical wherever the flip-flop reroute cannot fire: `effective_model_for_eval` returns
/// the structural model unchanged when the model has no `absorption_ode_equivalent` (every
/// non-transit/IG model), when the subject is already on an ODE twin, and when the parameters
/// are in domain — so only a subject that *is* being integrated numerically changes behaviour,
/// which is the whole point.
#[cfg(test)]
fn inner_stall_enabled_at(
    model: &CompiledModel, subject: &Subject, theta: &[f64], eta: &[f64],
) -> bool {
    EvalRoute::at(model, subject, theta, eta).ode
}

/// What the model *actually evaluated* at one `(θ, η)` is, decided once per point from one
/// [`crate::pk::effective_model_for_eval`] (a transit/IG closed form leaves its domain and is
/// rerouted to its ODE twin): the inner solve's stall stop and the fused value's memo both read
/// it, and each used to ask again at every iterate.
#[derive(Clone, Copy)]
struct EvalRoute {
    /// The objective is numerical (an ODE, or a twin the search has crossed into).
    ode: bool,
    /// The fused gradient pass's value is bit-equal to the native objective there: closed form
    /// and one the plan scores bit-equal (`plan_value_bit_equal`).
    fused_native: bool,
    /// The objective steps an ODE by a method that may stay explicit ([`steps_explicitly`]): the
    /// pass's value is the native one's bits where its run did ([`explicit_run`]).
    explicit: bool,
}

impl EvalRoute {
    fn of(eff: &CompiledModel, subject: &Subject) -> Self {
        let ode = eff.ode_spec.is_some();
        EvalRoute {
            ode,
            fused_native: !ode && crate::stats::likelihood::plan_value_bit_equal(eff, subject),
            explicit: ode && steps_explicitly(eff) && fixed_timeline(eff, subject),
        }
    }

    /// `pass`, a gradient pass here that leaves its value in `value`, and whether that value is
    /// the native objective's, bit for bit.
    fn value_is_native<R>(self, pass: impl FnOnce() -> R) -> (R, bool) {
        if !self.explicit {
            return (pass(), self.fused_native);
        }
        let (r, stats) = crate::ode::solver::with_solver_stats(pass);
        (r, explicit_run(&stats))
    }
}

/// Whether `model`'s `[odes]` objective is stepped by an explicit method, or by `auto`, which
/// stays explicit until its probe says otherwise. The compiled steps are then the native ones
/// operation for operation; a Rosenbrock stage's exact Jacobian takes another tangent rule for a
/// division and `ln` (~1e-15), and the matrix exponential's onset arithmetic is its own.
fn steps_explicitly(model: &CompiledModel) -> bool {
    use crate::ode::OdeMethod::{Auto, Rk45, Vern7};
    !model.is_sde()
        && model
            .ode_spec
            .as_ref()
            .is_some_and(|o| matches!(o.effective_solver_opts().method, Auto | Rk45 | Vern7))
}

/// Whether `subject`'s events lie at times no parameter moves, and none starts from a steady state.
/// Only then do the plan's steps start and end on the native ones' very times: a lag moves the
/// value by up to 9e-13 of itself, and a steady state is found to its own tolerance (5e-5).
fn fixed_timeline(model: &CompiledModel, subject: &Subject) -> bool {
    !model.has_dose_lag()
        && !(model.has_bioavailability() && subject.has_rate_defined_infusion())
        && !subject.doses.iter().any(|d| d.ss || d.rate_mode != RateMode::Fixed)
}

/// Whether what `stats` counted is integrations by explicit steps alone, none of which the
/// objective's own walk would have to report ([`clean_run`]).
fn explicit_run(stats: &crate::ode::OdeSolverStats) -> bool {
    stats.attempted_steps > 0 && stats.auto_stiff_segments == 0 && clean_run(stats)
}

/// Whether nothing was counted that a later reader of the counters must meet again: an
/// unfinished segment, a clamped step (the finite-difference gradient, [`ebe_gradient_fd`]) or an
/// abandoned timeline (the fit's report).
fn clean_run(stats: &crate::ode::OdeSolverStats) -> bool {
    stats.kept_unfinished_segments() == 0
        && stats.kept_clamped_steps() == 0
        && stats.abandoned_non_finite_timeline == 0
}

#[cfg(test)]
thread_local! {
    /// Fused IOV gradient-pass values put into the IOV EBE search's objective memo (#3088).
    pub(crate) static IOV_MEMO_FUSED_PUTS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

#[cfg(test)]
thread_local! {
    /// The points [`EvalRoute::at`] decided on this thread, in order (a test asserts the solve
    /// asks once per point, not once per consumer).
    pub(crate) static EVAL_ROUTE_LOG: RefCell<Vec<Vec<u64>>> = const { RefCell::new(Vec::new()) };
}

impl EvalRoute {
    fn at(model: &CompiledModel, subject: &Subject, theta: &[f64], eta: &[f64]) -> Self {
        #[cfg(test)]
        EVAL_ROUTE_LOG.with(|l| l.borrow_mut().push(eta.iter().map(|v| v.to_bits()).collect()));
        let eff = crate::pk::effective_model_for_eval(model, subject, theta, eta);
        EvalRoute::of(eff, subject)
    }
}

/// `inner_stall_enabled_at` for the IOV inner solve, at one stacked iterate
/// `[η_bsv, κ_g0.., κ_g1..]` (η in true space, not ψ).
///
/// Before #1560 this was constant for the whole solve, because `n_kappa > 0` sent every
/// transit/IG subject to its ODE twin subject-statically (#814). The absorption walk now serves
/// those subjects exactly, so their objective is exact and must keep the `gnorm < tol` stop —
/// and whether the walk serves them is decided per (dose, interval) pair at the *current* κ, so
/// a solve can cross into the twin partway through, exactly as in the non-IOV case. The IOV
/// solve therefore latches this per iterate, like `inner_stall_enabled_at`.
///
/// Identical to `effective_for` for every subject the walk cannot take
/// (`effective_model_for_eval_iov` returns `effective_for` for them), so only a walk-eligible
/// transit/IG subject changes behaviour.
#[cfg(test)]
fn inner_stall_enabled_at_iov(
    model: &CompiledModel, subject: &Subject, theta: &[f64], stacked_eta: &[f64],
) -> bool {
    iov_eval_route(model, subject, theta, stacked_eta).ode
}

/// The IOV inner solve's [`EvalRoute`] at one stacked iterate `[η_bsv, κ_g0.., κ_g1..]` (η in
/// true space).
fn iov_eval_route(
    model: &CompiledModel, subject: &Subject, theta: &[f64], stacked_eta: &[f64],
) -> EvalRoute {
    let eff = crate::pk::effective_model_for_eval_iov(model, subject, theta, stacked_eta);
    EvalRoute::of(eff, subject)
}

/// Find Empirical Bayes Estimates (EBEs) for a single subject via BFGS.
///
/// When `mu_k` is provided (mu-referencing active), the inner optimizer works
/// in psi-space where `psi = eta_true + mu_k`.  The objective is evaluated as
/// `individual_nll(psi - mu_k)`, so the model always receives `eta_true`.
/// Warm starts (in `eta_true` space) are converted to psi-space on entry;
/// the returned EbeResult always holds `eta_true = psi - mu_k`.
///
/// When `mu_k` is None every shift is zero and the behaviour is identical to
/// the original (eta-space) implementation.
/// The per-subject [`pk::event_driven::EventSchedule`] that may be built **once** and
/// reused across many evaluations at differing `eta`, or `None` when no such reuse is
/// sound. The schedule pre-computes the merged event timeline and the per-interval
/// infusion bounds; those are subject-static — and so cacheable — only when nothing
/// eta-dependent can move a baked-in break time:
///
/// - **lagtime** can be eta-dependent and the schedule bakes per-dose times in, so a
///   cached schedule goes stale as eta varies. The non-cached path
///   (`event_driven_predictions`) rebuilds it per call from the current per-dose
///   `PkParams` (which carry lagtime).
/// - **bioavailability `F`** scales a *rate*-defined infusion's duration (#419), which
///   likewise moves the baked-in window as eta varies. Duration-defined infusions keep
///   the cache (`F` scales their rate, not the window).
///
/// Only subjects that actually take the event-driven analytical path can use a schedule at
/// all; the static fast path never calls `event_driven_predictions`, so `None` costs it
/// nothing. **The routing predicate has three arms, not two**: the dispatcher in
/// `pk::compute_predictions_with_tv_recycle_with_schedule` takes the event-driven branch on
/// `has_tv || has_resets || model_uses_time_anywhere`, so a subject with only *baseline*
/// covariates in a model whose `[individual_parameters]` (or `[odes]` RHS) reads `TIME`
/// walks event-driven too. That third arm was missing here until #1452's review: such a
/// subject rebuilt its schedule inside every likelihood call while the gate said it had no
/// use for one. `TIME` does not enter `EventSchedule::for_subject` — it is built from the
/// subject's dose times and durations — so admitting those subjects changes nothing about
/// the staleness argument above, only about who gets the reuse.
///
/// Shared by the inner EBE loop ([`find_ebe`]) and the AGQ node sweep
/// ([`crate::estimation::agq`]), which both hold `eta` variable over one subject — so the
/// staleness rules above cannot drift between them.
pub(crate) fn cacheable_schedule(
    model: &CompiledModel, subject: &Subject,
) -> Option<pk::event_driven::EventSchedule> {
    (schedule_stays_fresh(model, subject)
        && crate::sens::provider::closed_form_walks(model, subject))
    .then(|| subject_schedule(model, subject))
}

/// Per-coordinate "weakly-identified random effect" detector for the guarded
/// multi-start inner EBE (#891).
///
/// A random effect whose individual objective is *flat* in its own direction has
/// a posterior that is barely tighter than the prior (high per-subject
/// shrinkage). That flatness is exactly what lets a distant, lower posterior mode
/// hide from a single warm/cold BFGS descent, so these are the coordinates worth
/// re-seeding — and, conversely, a well-informed coordinate can be skipped so the
/// multi-start cost is paid only where a missed mode is plausible.
///
/// The signal is a cheap central-difference of the inner objective at the
/// converged mode `eta`. Because `obj` already carries the prior term
/// `½·ηᵀΩ⁻¹η`, the second difference along coordinate `i` estimates the posterior
/// curvature `Hᵢᵢ = data_infoᵢ + (Ω⁻¹)ᵢᵢ`. The prior curvature `(Ω⁻¹)ᵢᵢ` is known
/// exactly, so `data_infoᵢ = Hᵢᵢ − (Ω⁻¹)ᵢᵢ`. A coordinate is flagged weakly
/// identified when the data adds *less* curvature than the prior already carries
/// (`data_infoᵢ < (Ω⁻¹)ᵢᵢ`, i.e. `Hᵢᵢ < 2·(Ω⁻¹)ᵢᵢ`) — a conditional shrinkage of
/// roughly ≳0.3.
///
/// Two degeneracy cases are handled differently. A non-finite objective *at the
/// mode* (`nll`) makes every per-coordinate difference meaningless, so the probe
/// is disabled entirely and returns all-`false` (no coordinate scanned). A
/// non-finite or non-positive *per-coordinate curvature* (numerical noise, or a
/// genuinely flat / non-minimum direction) instead flags that one coordinate as
/// weakly identified, so a pathological direction is scanned rather than skipped.
///
/// Cost: two `obj` evaluations per non-fixed coordinate, on the cold start only.
fn weakly_identified_coords(
    obj: &dyn Fn(&[f64]) -> f64, eta: &[f64], nll: f64, omega: &OmegaMatrix, n_eta: usize,
) -> Vec<bool> {
    weakly_identified_axes(obj, eta, nll, &omega_prior_diag(omega, n_eta))
}

/// One coordinate of a search vector as its prior sees it: the variance and `(Ω⁻¹)ᵢᵢ`.
#[derive(Debug, Clone, Copy, PartialEq)]
struct AxisPrior {
    var: f64,
    inv: f64,
}

/// The first `n` coordinates' priors under `omega`.
fn omega_prior_diag(omega: &OmegaMatrix, n: usize) -> Vec<AxisPrior> {
    (0..n).map(|i| AxisPrior { var: omega.matrix[(i, i)], inv: omega.inv[(i, i)] }).collect()
}

/// The priors of the IOV inner loop's flat vector, in its order: `Ω` for the BSV block, then
/// `Ω_iov` for each occasion's κ, or for each group of each level under nested levels
/// (#1082). A model with no `omega_iov` has no κ prior, so its κ coordinates read as fixed.
fn iov_prior_diag(
    n_eta: usize, n_kappa: usize, k_occasions: usize,
    nested: Option<&crate::stats::nested_levels::NestedLayout>, params: &ModelParameters,
) -> Vec<AxisPrior> {
    let n_flat = nested.map_or(stacked_width(n_eta, n_kappa, k_occasions), |n| n.n_compact());
    let mut out = omega_prior_diag(&params.omega, n_eta);
    if let Some(oi) = params.omega_iov.as_ref() {
        let of = |k: usize| AxisPrior { var: oi.matrix[(k, k)], inv: oi.inv[(k, k)] };
        match nested {
            Some(n) => {
                for (l, _) in n.blocks(&vec![0.0; n_flat]) {
                    out.extend(n.kappas_at(l).into_iter().map(of));
                }
            }
            None => (0..k_occasions).for_each(|_| out.extend((0..n_kappa).map(of))),
        }
    }
    out.resize(n_flat, AxisPrior { var: 0.0, inv: f64::INFINITY });
    out
}

/// Whether the objective rises and falls again on the way from the mode `x` to `seed`: the
/// midpoint is at least as high as the seed. A function convex along that segment, with its
/// minimum at `x`, has its midpoint below the seed, so this proves a barrier. It is
/// deliberately not the chord test, which a saturating response fails with no second mode.
/// Non-finite values prove nothing.
fn section_has_barrier(obj: &dyn Fn(&[f64]) -> f64, x: &[f64], seed: &[f64]) -> bool {
    let mid: Vec<f64> = x.iter().zip(seed).map(|(a, b)| 0.5 * (a + b)).collect();
    let (at_mid, at_seed) = (obj(&mid), obj(seed));
    at_mid.is_finite() && at_seed.is_finite() && at_mid >= at_seed
}

/// The starts of the guarded multi-start's axis scan: `base` with one scanned coordinate
/// replaced by `centre[i] ± (m + 1)·sd[i]` for `m` in `1..=restarts`, coordinate by
/// coordinate, the negative seed of each pair first. A coordinate of zero prior SD has none.
///
/// With `omega` (the BSV Ω, over the leading coordinates it covers), a seed moves the
/// coordinates correlated with `i` too, by their conditional mean `Ω_ji/Ω_ii · Δ` for the
/// move `Δ` of coordinate `i` — along Ω's own column for `i`, so the seed's move is the
/// `(m + 1)` prior SDs it is meant to be (#2788). Holding them, as without `omega`, crosses
/// the prior's ridge: on the melphalan model at a FOCEI plateau (ρ(η_CL, η_V) = 0.9995) a
/// two-SD η_CL seed with η_V held sat at `ηᵀΩ⁻¹η ≈ 6e5`, objective 3e5, and the descents from
/// those seeds — into `V2 = 1e-60 … 1e110`, a hopelessly stiff ODE — made that plateau's cold
/// solve of 68 subjects take 78 s; it takes 1.3 s on the same optimizer path now. A
/// coordinate uncorrelated with `i` (every one, for a diagonal Ω) is not touched, so its seeds
/// are bit-identical. The IOV scan passes the BSV Ω, which covers the leading η block of its
/// flat vector: a κ coordinate (past `Ω`'s rows) is neither shifted nor shifts anything.
fn axis_seed_starts(
    base: &[f64], centre: &[f64], scan: &[bool], sd: &[f64], restarts: usize,
    omega: Option<&DMatrix<f64>>,
) -> Vec<Vec<f64>> {
    let mut starts = Vec::new();
    for i in 0..base.len() {
        if !scan[i] || sd[i] == 0.0 {
            continue;
        }
        for m in 1..=restarts {
            let step = (m as f64 + 1.0) * sd[i];
            for k in [-step, step] {
                let mut start = base.to_vec();
                start[i] = centre[i] + k;
                if let Some(om) = omega.filter(|om| i < om.nrows() && om[(i, i)] > 0.0) {
                    let delta = start[i] - base[i];
                    for (j, sj) in start.iter_mut().enumerate().take(om.nrows()) {
                        if j != i && om[(j, i)] != 0.0 {
                            *sj += om[(j, i)] / om[(i, i)] * delta;
                        }
                    }
                }
                starts.push(start);
            }
        }
    }
    starts
}

/// [`weakly_identified_coords`] over any search vector, each coordinate against its own
/// [`AxisPrior`].
fn weakly_identified_axes(
    obj: &dyn Fn(&[f64]) -> f64, eta: &[f64], nll: f64, prior: &[AxisPrior],
) -> Vec<bool> {
    // Prior variances below this are effectively fixed effects. `from_matrix`
    // floors a zero-variance diagonal to a 1e-8 eigenvalue (it must stay PD for
    // the cached Cholesky/inverse), so an exactly-zero test never survives; this
    // floor sits above that regularisation yet far below any genuinely free
    // random effect (a 1% CV is variance ~1e-4), so a pinned effect is skipped
    // without ever excluding a real one.
    const FIXED_VAR_FLOOR: f64 = 1e-7;
    let mut flags = vec![false; prior.len()];
    if !nll.is_finite() {
        return flags;
    }
    for (i, axis) in prior.iter().enumerate() {
        let var_prior = axis.var.max(0.0);
        let sd = var_prior.sqrt();
        // Fixed / effectively-zero-variance effect: it cannot move, so never
        // scan it (the prior pins it at 0 regardless of seed).
        if var_prior <= FIXED_VAR_FLOOR {
            continue;
        }
        let prior_curv = axis.inv;
        if !prior_curv.is_finite() || prior_curv <= 0.0 {
            continue;
        }
        // Central second difference at a one-prior-SD step — the scale at which a
        // flat coordinate is measured against its own prior.
        let h = sd;
        let mut plus = eta.to_vec();
        let mut minus = eta.to_vec();
        plus[i] += h;
        minus[i] -= h;
        let post_curv = (obj(&plus) + obj(&minus) - 2.0 * nll) / (h * h);
        // Degenerate curvature (numerical noise / genuinely flat) → scan.
        if !post_curv.is_finite() || post_curv <= 0.0 {
            flags[i] = true;
            continue;
        }
        // Weakly identified when the data curvature is below the prior curvature.
        flags[i] = post_curv < 2.0 * prior_curv;
    }
    flags
}

pub fn find_ebe(
    model: &CompiledModel, subject: &Subject, params: &ModelParameters, max_iter: usize, tol: f64,
    eta_init: Option<&[f64]>, mu_k: Option<&[f64]>, restarts: usize,
) -> EbeResult {
    let schedule = cacheable_schedule(model, subject);
    find_ebe_impl(
        model,
        subject,
        params,
        max_iter,
        tol,
        eta_init,
        mu_k,
        restarts,
        schedule.as_ref(),
        InnerSolvePolicy::default(),
    )
}

/// [`find_ebe`] under a given residual-variance convention ([`EbeVariance`], #1722) and
/// no #2013 screen: what a test uses to set one convention against another. Production
/// callers use [`find_ebe_for_stage`], which also runs the stage's screen.
#[cfg(test)]
#[allow(clippy::too_many_arguments)]
pub(crate) fn find_ebe_with_variance(
    model: &CompiledModel, subject: &Subject, params: &ModelParameters, max_iter: usize, tol: f64,
    eta_init: Option<&[f64]>, mu_k: Option<&[f64]>, restarts: usize, ebe_variance: EbeVariance,
) -> EbeResult {
    let schedule = cacheable_schedule(model, subject);
    find_ebe_impl(
        model,
        subject,
        params,
        max_iter,
        tol,
        eta_init,
        mu_k,
        restarts,
        schedule.as_ref(),
        InnerSolvePolicy { ebe_variance, ..InnerSolvePolicy::default() },
    )
}

/// [`find_ebe`] under the stage `options` describe: its residual-variance convention
/// ([`EbeVariance`], #1722), its `inner_screen` (#2013) and its `inner_twin_seed` (#2095),
/// with the historical BFGS seed.
///
/// The public [`find_ebe`] is the generic conditional EBE search and stays that way; a
/// caller that scores the result with a FOCE marginal — a covariance stencil, a
/// per-subject FD salvage, a mixture class solve — re-solves here, so the EBE it gets is
/// the mode of the objective that marginal is linearised around, found the way the fit
/// found it. Every production caller uses this, so neither is a value a call site picks.
#[allow(clippy::too_many_arguments)]
pub(crate) fn find_ebe_for_stage(
    model: &CompiledModel, subject: &Subject, params: &ModelParameters, max_iter: usize, tol: f64,
    eta_init: Option<&[f64]>, mu_k: Option<&[f64]>, restarts: usize,
    stage: &crate::types::FitOptions,
) -> EbeResult {
    find_ebe_for_stage_with_prev(
        model,
        subject,
        params,
        max_iter,
        tol,
        eta_init,
        mu_k,
        restarts,
        stage,
        PrevEtas::Placeholder,
    )
}

/// [`find_ebe_for_stage`] from an `eta_init` that is `prev` ([`PrevEtas`]): a mixture class
/// solve warm from the previous evaluation's class modes passes [`PrevEtas::Solved`], so an
/// exactly-zero one is not re-solved as a cold start.
#[allow(clippy::too_many_arguments)]
pub(crate) fn find_ebe_for_stage_with_prev(
    model: &CompiledModel, subject: &Subject, params: &ModelParameters, max_iter: usize, tol: f64,
    eta_init: Option<&[f64]>, mu_k: Option<&[f64]>, restarts: usize,
    stage: &crate::types::FitOptions, prev: PrevEtas,
) -> EbeResult {
    let schedule = cacheable_schedule(model, subject);
    find_ebe_impl(
        model,
        subject,
        params,
        max_iter,
        tol,
        eta_init,
        mu_k,
        restarts,
        schedule.as_ref(),
        // The historical seed, as `find_ebe_with_variance` uses; only the convention, the
        // #2013 screen, the #2095 twin seed and the #3159 kicks come from the stage.
        InnerSolvePolicy {
            ebe_variance: EbeVariance::for_options(stage, model),
            screen: stage.inner_screen,
            twin_seed: stage.inner_twin_seed,
            skip_refused: skips_refused_subjects(stage),
            kick: stage.inner_kick,
            ..InnerSolvePolicy::default()
        }
        .with_prev_etas(prev),
    )
}

/// Same as [`find_ebe`], but takes an already-resolved [`EventSchedule`](pk::event_driven::EventSchedule)
/// instead of rebuilding one via [`cacheable_schedule`] on every call.
///
/// `cacheable_schedule`'s result depends only on `model` + `subject` — never on `params`/`eta`
/// — so it is identical on every outer-loop evaluation of the same subject, not just across the
/// BFGS steps of one `find_ebe` call. A caller that re-solves the same subject many times over a
/// fit (the FOCEI/AGQ/Laplace outer hot loop) builds a `Vec<Option<EventSchedule>>` once via
/// [`build_schedule_cache`] and passes each subject's entry here instead of paying the merged
/// dose/event-timeline rebuild on every one of those calls.
pub(crate) fn find_ebe_cached(
    model: &CompiledModel, subject: &Subject, params: &ModelParameters, max_iter: usize, tol: f64,
    eta_init: Option<&[f64]>, mu_k: Option<&[f64]>, restarts: usize,
    schedule: Option<&pk::event_driven::EventSchedule>, policy: InnerSolvePolicy,
) -> EbeResult {
    find_ebe_cached_from(
        model, subject, params, max_iter, tol, eta_init, mu_k, restarts, schedule, policy, None,
    )
}

/// Where a predicted warm start came from (#2549): the subject's mode at the incumbent, which
/// the prediction extrapolates, and the exact inner Hessian there, carried from the
/// incumbent's gradient pass — the warm solve's seed in place of a fresh one when the policy
/// seeds exactly.
#[derive(Clone, Copy)]
pub(crate) struct PredictedFrom<'a> {
    pub(crate) mode: &'a [f64],
    pub(crate) seed: Option<&'a DMatrix<f64>>,
}

/// The population's [`PredictedFrom`]s: every subject's mode, and the carried Hessians when
/// the incumbent's pass formed them.
#[derive(Clone, Copy)]
pub(crate) struct PredictedFromAll<'a> {
    pub(crate) modes: &'a [DVector<f64>],
    pub(crate) seeds: Option<&'a [Option<DMatrix<f64>>]>,
}

impl<'a> PredictedFromAll<'a> {
    /// Subject `i`'s.
    pub(crate) fn subject(&self, i: usize) -> PredictedFrom<'a> {
        PredictedFrom {
            mode: self.modes[i].as_slice(),
            seed: self.seeds.and_then(|h| h.get(i)).and_then(Option::as_ref),
        }
    }
}

/// [`find_ebe_cached`] from a **predicted** start `eta_init`, with the mode it was predicted
/// from in `predicted_from`: a predicted start whose objective is not usable (a first-order
/// step carried out of the model's domain) is replaced by that mode before the search begins
/// (#2549 review r2 #3). The check is the search's own first evaluation, memoised, so a
/// finite start costs nothing extra and is solved bit for bit as without a fallback.
#[allow(clippy::too_many_arguments)]
pub(crate) fn find_ebe_cached_from(
    model: &CompiledModel, subject: &Subject, params: &ModelParameters, max_iter: usize, tol: f64,
    eta_init: Option<&[f64]>, mu_k: Option<&[f64]>, restarts: usize,
    schedule: Option<&pk::event_driven::EventSchedule>, policy: InnerSolvePolicy,
    predicted_from: Option<PredictedFrom<'_>>,
) -> EbeResult {
    #[cfg(test)]
    EBE_SOLVES_STARTED.with(|n| n.set(n.get() + 1));
    find_ebe_impl_from(
        model,
        subject,
        params,
        max_iter,
        tol,
        eta_init,
        mu_k,
        restarts,
        schedule,
        policy,
        predicted_from,
    )
}

// Solves entered through `find_ebe_cached` on this thread, so a test can observe which
// subjects an inner pass actually solved rather than which it finished (#574 review).
#[cfg(test)]
thread_local! {
    /// Plan values `find_ebe_solve` has put in an objective memo.
    pub(crate) static MEMO_PLAN_PUTS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
    /// Those of [`MEMO_PLAN_PUTS`] where the evaluated model was an ODE: the point and the value,
    /// which must be the native objective's bits.
    pub(crate) static MEMO_ODE_PUTS: RefCell<Vec<(Vec<f64>, f64)>> = const { RefCell::new(Vec::new()) };
    pub(crate) static EBE_SOLVES_STARTED: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

/// The inner tolerance every reconverged finite-difference *gradient* stencil, whose probes
/// warm-start at the base mode, re-solves at, at most: the FD gradients the optimizer is
/// handed (`reconverged_fd_gradient` and the per-subject salvages), the reporting gradient,
/// the AGQ FD score of the outer gradient, and the profile's gradient probes and level
/// stencil (`PROFILE_INNER_TOL`). [`stencil_inner_tol`] applies it.
///
/// A probe at `x ± h` that starts at the base mode starts within a loose `inner_tol` of its
/// own mode, so its solve can stop almost where it began, and the difference loses part of
/// the EBE's response to `h` (#2261). On `main` κ restarted at 0 in these probes, which made
/// them travel and hid the stall; once they start at the joint mode, a loose tolerance shows
/// it. Worst relative error of the reconverged FD gradient against an `inner_tol = 1e-12`
/// reference (macOS arm64, release), `η̂`-only start / joint start:
///
/// | fixture | `1e-5` | `1e-7` |
/// |---|---|---|
/// | `warfarin_iov` | 2.5e-6 / 9.0e-7 | 1.9e-8 / 4.5e-9 |
/// | `nested_levels_3` | 2.7e-4 / 9.2e-4 | 1.1e-5 / 1.2e-5 |
/// | `warfarin_iov` + `ar1` | 8.0e-7 / 1.9e-6 | 2.1e-8 / 2.0e-9 |
///
/// (`nested_levels_3`'s reference agrees with itself across starts to 7e-6.) At `1e-7` the
/// start no longer matters. The tolerance is not free: it makes `nested_levels_3`'s
/// `gradient = fd` fit +55% (959,385 → 1,485,981 IOV evaluations, 11.7 → 17.8 s, macOS
/// arm64, #2374); the joint start alone makes it 7.4 s, so the tolerance itself costs
/// ~2.4× there. `mbma_placebo`'s `gradient = fd` fit is −1%.
///
/// The non-IOV stencils stall the same way and keep the same rule (#2376). Measured on Linux
/// aarch64 (`ci-fast`, one thread): wall time and estimates are `39c48f29` (`1e-5`) against
/// `d66c0c51` (`1e-7`); the gradient errors are from a measurement-only tolerance override
/// at one fixed point (for the salvage, the `1e-5` fit's optimum), one fixture each:
///
/// | site, fixture | gradient error vs a `1e-11` reference | fit wall time | estimates |
/// |---|---|---|---|
/// | reported gradient, `warfarin` + BOBYQA | worst rel 4.3e-3 → 1.8e-4 | +1.4% | bit-identical |
/// | declined-subject salvage, simulated: 8 of 24 subjects on an SS infusion under a lag | population gradient, worst abs 2.3e-5 → 3.9e-6 (`1e-8`: 2.6e-6) | 2.9× | ≤ 6.8e-6 rel, ΔOFV 7.8e-9 |
/// | `reconverge_gradient_interval = 1`, `warfarin` | — | +64% | ≤ 7.0e-8 rel, ΔOFV 8.8e-10 |
///
/// The salvage's cost is per-solve iterations, not more solves (3576 both), and it falls only
/// on subjects no analytic recorder serves: the fix for it is fewer declines, not a looser
/// probe. A looser probe hands L-BFGS a population gradient 35% off on one component; on
/// this fit the estimates moved ≤ 6.8e-6 either way, so what the rule buys is one tolerance
/// per probe mechanism and gradient fidelity, not a measured change of estimate. Tighter is not
/// better: at `1e-9` 37% of the profile's re-solves ended in the Nelder–Mead fallback, the
/// BFGS stop being unreachable there (`PROFILE_INNER_TOL`, #1065).
///
/// A stencil whose probes start cold (the identity-scale pre-flight, the mixture FD
/// gradient, the mixture covariance) has no stall to remove and keeps its own tolerance.
///
/// The covariance step keeps `cov_inner_tol` too, though its points also start at the mode.
/// Measured on `nested_levels_3` and `mbma_placebo` (#2261), the stencil tolerance there
/// moved no standard error by more than 1e-9 relative beyond what the joint start alone did,
/// at up to 2.3× the IOV objective evaluations (20× on VI's covariance), and tightening every
/// model's covariance reconvergence is what #486 declined. The FD gradients are where it
/// buys accuracy: `nested_levels_3`'s worst gradient error goes from 9.2e-4 to 1.2e-5. On an
/// ODE + IOV fit (`iov_pk_only_ode_focei` at the default tolerances, Linux, #2376) the FD
/// R-matrix's SEs are within 5.3e-6 relative of a `cov_inner_tol = 1e-10` reference at the
/// default and 6.5e-7 at `1e-7`, for +30% covariance time; the FD and analytic routes
/// themselves differ by 1.8e-4.
pub(crate) const STENCIL_INNER_TOL: f64 = 1e-7;

/// `tol`, tightened to at most [`STENCIL_INNER_TOL`]: the inner tolerance of a reconverged
/// stencil whose probes warm-start at the base mode.
pub(crate) fn stencil_inner_tol(tol: f64) -> f64 {
    tol.min(STENCIL_INNER_TOL)
}

/// One IOV start as `find_ebe_iov` built it (#2217, #2261).
#[cfg(test)]
#[derive(Debug, Clone)]
pub(crate) struct IovStart {
    /// The population pass ([`PassRecord::pass`]) the solve ran in; `None` for a solve
    /// outside one (a per-subject finite-difference re-solve, say).
    pub(crate) pass: Option<usize>,
    pub(crate) subject: String,
    /// Whether the start was certified a mode (`InnerSolvePolicy::init_is_mode`).
    pub(crate) certified: bool,
    /// The BSV block in ψ-space (`η + μ`).
    pub(crate) psi: Vec<f64>,
    /// The `μ` the BSV block was shifted by.
    pub(crate) mu: Vec<f64>,
    /// The per-cell κ vectors.
    pub(crate) kappas: Vec<Vec<f64>>,
    /// How many [`InnerRecording::ends`] were recorded before this start: the modes it can
    /// have been warm-started from.
    pub(crate) ends_before: usize,
}

/// The mode one IOV solve returned (#2261).
#[cfg(test)]
#[derive(Debug, Clone)]
pub(crate) struct IovEnd {
    pub(crate) subject: String,
    pub(crate) eta: Vec<f64>,
    pub(crate) kappas: Vec<Vec<f64>>,
}

/// One subject of one population pass (`run_inner_loop_warm_map_impl`): the warm start it
/// was handed and the EBE it returned (#2261).
#[cfg(test)]
#[derive(Debug, Clone)]
pub(crate) struct PassRecord {
    /// The pass's index among the passes of the recording, from 0.
    pub(crate) pass: usize,
    pub(crate) subject: String,
    /// Whether the pass's warm starts were certified modes (`InnerSolvePolicy::init_is_mode`).
    pub(crate) certified: bool,
    pub(crate) init: Option<Vec<f64>>,
    pub(crate) eta: Vec<f64>,
    /// Per-cell κ̂; empty for a subject with no κ.
    pub(crate) kappas: Vec<Vec<f64>>,
    /// [`EbeResult::iov_scan_moved`].
    pub(crate) scan_moved: bool,
}

/// What [`record_inner_solves`] saw.
#[cfg(test)]
#[derive(Debug, Default)]
pub(crate) struct InnerRecording {
    pub(crate) starts: Vec<IovStart>,
    /// Every IOV solve's returned mode, in order.
    pub(crate) ends: Vec<IovEnd>,
    /// Every inner solve, IOV or not: its subject and the tolerance it ran at.
    pub(crate) solve_tols: Vec<(String, f64)>,
    /// Every cold multi-start entered (non-IOV solves): its subject.
    pub(crate) multistarts: Vec<String>,
    /// The pass each `multistarts` entry ran in, parallel to it (#2691 CI trace). `None` where
    /// no pass index was set. Pushed on the recording thread with the entry, so complete when
    /// `multistarts` is.
    pub(crate) multistart_passes: Vec<Option<usize>>,
    pub(crate) passes: Vec<PassRecord>,
    /// Every warm-start prediction the outer loop handed a pass (#2549).
    pub(crate) predictions: Vec<PredictionRecord>,
    /// Every terminal η-Jacobian [`ebe_h_matrix`] recorded afresh on the analytic route (no
    /// held or captured rows to reuse): its subject.
    pub(crate) fresh_jacobians: Vec<String>,
    /// Every solve that ran [`kink::kick_restarts`], IOV or not: its subject (#3219).
    pub(crate) kicked: Vec<String>,
    n_passes: usize,
    current_pass: Option<usize>,
}

/// One first-order warm-start prediction `η̂ + (dη̂/dx)(x − x₀)` and the pass it seeded.
#[cfg(test)]
#[derive(Debug)]
pub(crate) struct PredictionRecord {
    /// The index of the pass the prediction was handed to.
    pub(crate) pass: usize,
    pub(crate) modes: Vec<DVector<f64>>,
    pub(crate) jac: Vec<Vec<DVector<f64>>>,
    pub(crate) anchor: Vec<f64>,
    pub(crate) x: Vec<f64>,
}

/// Record a prediction for the next pass of the recording on this thread, if any.
#[cfg(test)]
pub(crate) fn record_prediction(
    modes: &[DVector<f64>], jac: &[Vec<DVector<f64>>], anchor: &[f64], x: &[f64],
) {
    with_recording(|r| {
        let pass = r.n_passes;
        r.predictions.push(PredictionRecord {
            pass,
            modes: modes.to_vec(),
            jac: jac.to_vec(),
            anchor: anchor.to_vec(),
            x: x.to_vec(),
        })
    });
}

// The recording [`record_inner_solves`] runs on this thread; `None` (nothing recorded)
// outside it, so the inner loops of every other test leave nothing behind. A handle, so a
// fit that moves onto a pool of its own can carry it there (`recording_handle`).
#[cfg(test)]
pub(crate) type RecordingHandle = std::sync::Arc<std::sync::Mutex<InnerRecording>>;

#[cfg(test)]
thread_local! {
    static INNER_RECORDING: std::cell::RefCell<Option<RecordingHandle>> =
        const { std::cell::RefCell::new(None) };
}

/// Run `f`, recording every IOV start and every population pass on this thread, so a
/// test can read where an outer evaluation's inner solves started and what the previous
/// one returned (#2217, #2261). Call it on a one-thread pool: the solves of a pass run on
/// the pool's workers, and only this thread's are seen. A `fit()` with `threads = 1` is
/// seen too: `FitScope::armed` carries the recording onto the thread that runs the fit.
#[cfg(test)]
pub(crate) fn record_inner_solves<R>(f: impl FnOnce() -> R) -> (R, InnerRecording) {
    let handle = RecordingHandle::default();
    let out = with_recording_handle(Some(handle.clone()), f);
    let recording = std::sync::Arc::try_unwrap(handle)
        .unwrap_or_else(|_| panic!("the recording outlives `f`"))
        .into_inner()
        .unwrap();
    (out, recording)
}

/// The recording this thread writes to, if any.
#[cfg(test)]
pub(crate) fn recording_handle() -> Option<RecordingHandle> {
    INNER_RECORDING.with(|r| r.borrow().clone())
}

#[path = "inner_kink.rs"]
mod kink;

/// Run `f` with this thread writing to `handle`, then restore what it wrote to before — on
/// every exit path, a panic included, so a recorded fit that panics on a cached pool worker
/// cannot leave its handle armed there (#2379).
#[cfg(test)]
pub(crate) fn with_recording_handle<R>(
    handle: Option<RecordingHandle>, f: impl FnOnce() -> R,
) -> R {
    struct Restore(Option<RecordingHandle>);
    impl Drop for Restore {
        fn drop(&mut self) {
            let previous = self.0.take();
            INNER_RECORDING.with(|r| *r.borrow_mut() = previous);
        }
    }
    let _restore = Restore(INNER_RECORDING.with(|r| r.replace(handle)));
    f()
}

#[cfg(test)]
#[path = "inner_optimizer_test_helpers.rs"]
pub(crate) mod test_helpers;

#[cfg(test)]
fn with_recording(f: impl FnOnce(&mut InnerRecording)) {
    if let Some(handle) = recording_handle() {
        f(&mut handle.lock().unwrap());
    }
}

// Solves on this thread that entered the guarded cold-start multi-start in `find_ebe_solve`,
// so a test can observe which callers pay for it (#2014 review).
#[cfg(test)]
thread_local! {
    /// Descents this thread has started from an IOV axis seed (#2730).
    pub(crate) static IOV_AXIS_SEEDS_RUN: std::cell::Cell<usize> =
        const { std::cell::Cell::new(0) };
    /// The largest `ΔᵀΩ⁻¹Δ` of an IOV axis seed's move `Δ` of the BSV block away from the
    /// incumbent, on this thread; `NaN` once any was non-finite (#2788).
    pub(crate) static IOV_SEED_MAX_BSV_MAHA: std::cell::Cell<f64> =
        const { std::cell::Cell::new(0.0) };
    pub(crate) static EBE_MULTISTARTS_STARTED: std::cell::Cell<usize> =
        const { std::cell::Cell::new(0) };
    /// This thread's [`MULTISTART_PROFILE`] moves — twin seed, screen, axis scan — so a test
    /// can count them exactly while other tests' solves share the process-wide counters.
    pub(crate) static MULTISTART_MOVES: std::cell::Cell<[usize; 3]> =
        const { std::cell::Cell::new([0; 3]) };
    /// Inner-solve seed Hessians formed from scratch on this thread and handed to the
    /// search (not carried, and not declined; #2549).
    pub(crate) static FRESH_SEEDS_FORMED: std::cell::Cell<usize> =
        const { std::cell::Cell::new(0) };
    /// The metric the last inner search on this thread started from, carried or fresh
    /// (`None`: unseeded), so a test can see which one a solve used (#2585 review #2).
    pub(crate) static LAST_INITIAL_HESSIAN: std::cell::RefCell<Option<DMatrix<f64>>> =
        const { std::cell::RefCell::new(None) };
    /// #2095 flip-flop twin seeds that ran a descent: a model or subject the seed declines
    /// leaves this untouched.
    pub(crate) static TWIN_SEEDS_RUN: std::cell::Cell<usize> =
        const { std::cell::Cell::new(0) };
    /// #2013 screen descents that came back lower than the incumbent but within
    /// `SCREEN_MIN_OMEGA_DIST` of it, so the distance gate alone turned them away.
    pub(crate) static SCREEN_SAME_BASIN_REJECTS: std::cell::Cell<usize> =
        const { std::cell::Cell::new(0) };
    /// Axis-scan seeds that replaced the incumbent, so a test of the twin seed or the screen
    /// can tell a cell where the axis scan, run after them, had the last word (#2598 review).
    pub(crate) static AXIS_SWAPS: std::cell::Cell<usize> =
        const { std::cell::Cell::new(0) };
}

/// Build the per-subject [`EventSchedule`](pk::event_driven::EventSchedule) cache once per
/// fit, for reuse across every outer-loop evaluation via [`find_ebe_cached`]. Mirrors the
/// once-per-population `schedules` cache `bayes.rs`'s chain loop already builds — the schedule
/// is fit-invariant (see [`cacheable_schedule`]'s own doc for the staleness analysis), so
/// building it once here instead of once per `find_ebe` call is always sound.
pub(crate) fn build_schedule_cache(
    model: &CompiledModel, population: &Population,
) -> Vec<Option<pk::event_driven::EventSchedule>> {
    population.subjects.iter().map(|subject| cacheable_schedule(model, subject)).collect()
}

/// `policy.capture_terminal_hessian` asks for `EbeResult::terminal_hessian` — the exact
/// conditional η-Hessian at the returned mode — which costs a full second-order provider pass
/// per subject. Only the objective-only Laplace/AGQ evaluation under the exact anchor reads it
/// (see `outer_optimizer::run_inner_loop_and_nll_prepared`); every other caller leaves it off.
#[allow(clippy::too_many_arguments)]
fn find_ebe_impl(
    model: &CompiledModel, subject: &Subject, params: &ModelParameters, max_iter: usize, tol: f64,
    eta_init: Option<&[f64]>, mu_k: Option<&[f64]>, restarts: usize,
    schedule: Option<&pk::event_driven::EventSchedule>, policy: InnerSolvePolicy,
) -> EbeResult {
    find_ebe_impl_from(
        model, subject, params, max_iter, tol, eta_init, mu_k, restarts, schedule, policy, None,
    )
}

/// [`find_ebe_impl`] with a fallback for a predicted start ([`find_ebe_cached_from`]).
#[allow(clippy::too_many_arguments)]
fn find_ebe_impl_from(
    model: &CompiledModel, subject: &Subject, params: &ModelParameters, max_iter: usize, tol: f64,
    eta_init: Option<&[f64]>, mu_k: Option<&[f64]>, restarts: usize,
    schedule: Option<&pk::event_driven::EventSchedule>, policy: InnerSolvePolicy,
    predicted_from: Option<PredictedFrom<'_>>,
) -> EbeResult {
    let ebe = find_ebe_routed(
        model,
        subject,
        params,
        max_iter,
        tol,
        eta_init,
        mu_k,
        restarts,
        schedule,
        policy,
        predicted_from,
    );
    // Every consumer sizes κ̂ by the occasion groups (`stacked_mode`, the R-matrix, fitrx),
    // so the route must hand back exactly that many blocks or the subject is silently
    // declined to FD (#3233). Checked at the exit so it covers both routes. Any
    // `hard_reject` is exempt: the outer loop never stacks one (the nested `unprepared`
    // placeholder carries no κ; the ODE-IOV start reject and the cancelled placeholder
    // carry theirs). The flag is read rather than `unprepared` itself, which would build
    // the subject's layout once more
    // (`an_ebe_search_builds_the_subject_layout_a_fixed_number_of_times`).
    debug_assert!(
        ebe.hard_reject || ebe.kappas.len() == kappa_group_count(model, subject),
        "subject {}: {} κ blocks returned, {} occasion groups",
        subject.id,
        ebe.kappas.len(),
        kappa_group_count(model, subject),
    );
    ebe
}

/// The body of [`find_ebe_impl_from`]: picks the IOV or the η-only search.
#[allow(clippy::too_many_arguments)]
fn find_ebe_routed(
    model: &CompiledModel, subject: &Subject, params: &ModelParameters, max_iter: usize, tol: f64,
    eta_init: Option<&[f64]>, mu_k: Option<&[f64]>, restarts: usize,
    schedule: Option<&pk::event_driven::EventSchedule>, policy: InnerSolvePolicy,
    predicted_from: Option<PredictedFrom<'_>>,
) -> EbeResult {
    if inner_profile_enabled() {
        PROFILE_INNER_SOLVES.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    }
    #[cfg(test)]
    with_recording(|r| r.solve_tols.push((subject.id.clone(), tol)));
    // Every evaluation below is this subject under this model, so the `$PK` sharing index
    // is built once for the search instead of once per evaluation (#2558).
    let _share = pk::sharing_scope::SharingScope::enter(model, subject);

    // A nested-level subject that was never given its cells (#1082): refused, never
    // estimated as one-level IOV or with κ dropped. `hard_reject` keeps the outer loop
    // from averaging the placeholder into an objective.
    if crate::stats::nested_levels::unprepared(model, subject) {
        return EbeResult {
            eta: DVector::zeros(model.n_eta),
            h_matrix: DMatrix::zeros(subject.obs_times.len(), model.n_eta),
            fd_h_redone: false,
            terminal_hessian: None,
            ipreds: None,
            converged: false,
            used_fallback: false,
            nm_polished: false,
            nll: SUBJECT_SENTINEL_NLL,
            kappas: Vec::new(),
            hard_reject: true,
            screen_moved: false,
            twin_moved: false,
            kink_stall: false,
            iov_scan_moved: false,
        };
    }

    // ── IOV branch ─────────────────────────────────────────────────────────
    // When the model has kappa declarations AND this subject has an occasion group (a
    // dose-only occasion counts, #3233),
    // optimize over the flat vector [bsv_eta (n_eta), kappa_1 (n_kappa), ..., kappa_K (n_kappa)].
    if iov_route(model, subject) {
        let refused = crate::stats::likelihood::iov_refuses_frem(model, subject);
        if policy.skip_refused && refused {
            return refused_iov_ebe(model, subject);
        }
        let ebe = find_ebe_iov_seeded(
            model,
            subject,
            params,
            max_iter,
            tol,
            eta_init,
            mu_k,
            restarts,
            policy.ebe_variance,
            policy.init_is_mode,
            // A refused subject's zeros are `refused_iov_ebe`'s placeholder, not a solve.
            policy.init_is_warm && !refused,
            if policy.unseeded_iov_warm { InnerHessianSeed::None } else { policy.seed },
            policy.kick,
            policy.settling,
        );
        #[cfg(test)]
        with_recording(|r| {
            r.ends.push(IovEnd {
                subject: subject.id.clone(),
                eta: ebe.eta.as_slice().to_vec(),
                kappas: ebe.kappas.iter().map(|k| k.as_slice().to_vec()).collect(),
            })
        });
        return ebe;
    }

    // The two cold solves screen the same Sobol starts on the same objective, and a screen
    // descent reads neither solve's incumbent: the first one's descents are handed to the
    // second, with the values both have walked, through this, local to the call, so nothing
    // outlives it (an unwind included) or reaches another subject.
    let cold_share = ColdShare::default();
    let solve = |cold_seed: bool, share: Option<&ColdShare>| {
        find_ebe_solve(
            model,
            subject,
            params,
            max_iter,
            tol,
            eta_init,
            mu_k,
            restarts,
            schedule,
            policy,
            cold_seed,
            share,
            predicted_from,
        )
    };
    // The Hessian seed is a *local* model of the individual objective. Near the mode it
    // describes (a genuine warm start: the previous outer iteration's η̂) its Newton-scaled
    // first step is the speedup it exists for. From a cold start the same full step *selects
    // the η̂ basin* on a multimodal individual objective, and neither metric picks the right
    // one everywhere: on a covariate-NN model the seeded step put 23 of 30 subjects into a
    // prior-unlikely mode (~950 OFV, #1474), while on `warfarin_if` it is the unseeded step
    // that lands two subjects in the worse mode, and every warm solve after it stays there
    // (3.3 OFV above the seeded fit under gradient outer optimizers, #1504). So a cold start
    // under a seeded policy runs both metrics and keeps the lower objective. Ties go to the
    // unseeded solve, so a unimodal subject is bit-identical to the historical cold solve.
    //
    // Cost: one extra inner solve per subject on cold evaluations only (the first outer
    // evaluation and #833's final cold re-solve), none on the warm hot path. It also keeps
    // that final re-solve an honest start-dependence probe: it disagrees with the trajectory
    // only when *neither* cold metric reaches the warm optimum, not merely because the
    // seeding policy differs between the two solves.
    //
    // An all-zero "warm" start is a cold placeholder (the outer loop's first evaluation and
    // `freeze_flat_thetas` both pass zeros as `prev_etas`), so it counts as cold unless the
    // policy says it came from a solve.
    let genuinely_warm = policy.is_warm(eta_init);
    let both = !(genuinely_warm || policy.seed == InnerHessianSeed::None);
    let share = both.then_some(&cold_share);
    let normal = solve(false, share).expect("an unforced solve always returns a result");
    if !both {
        return normal;
    }
    let seeded = solve(true, share);
    match seeded {
        Some(seeded) if seeded.nll + COLD_SEED_TIE_TOL < normal.nll => seeded,
        _ => normal,
    }
}

/// One screen descent's outcome: its end point, convergence flag and objective there
/// (`None` for a non-finite end point).
type ScreenDescent = Option<(Vec<f64>, InnerExit, f64)>;

/// Whether `eta_init` is a genuine warm start: a mode carried in from an earlier solve.
/// `None` and an all-zero vector are both cold. The outer loop's first evaluation, the
/// pre-flight solve and `freeze_flat_thetas` pass zeros as a placeholder for "no previous
/// mode", so testing `is_none()` alone misreads every one of them as warm. The guarded
/// multi-start did exactly that until #2014, and never ran before an estimating fit's final
/// cold re-solve. Every cold/warm decision in the inner solve goes through this one test.
///
/// `init_is_mode` is the caller's certificate that `eta_init` came from a solve, which makes
/// any `Some` warm, zeros included: a converged mode at these parameters
/// ([`InnerSolvePolicy::init_is_mode`], #2076) or a mode an earlier inner pass returned
/// ([`InnerSolvePolicy::init_is_warm`]); the solve's start gates pass either
/// ([`InnerSolvePolicy::is_warm`]), the IOV solve's start certificates the first.
fn is_warm_start(eta_init: Option<&[f64]>, init_is_mode: bool) -> bool {
    eta_init.is_some_and(|w| init_is_mode || w.iter().any(|&v| v != 0.0))
}

/// Minimum objective improvement for a cold seeded solve to replace the unseeded one (see
/// `find_ebe_impl`). Two solves reaching the *same* mode by different paths agree far below
/// this; the second modes it exists for are separated by O(1).
const COLD_SEED_TIE_TOL: f64 = 1e-9;

/// The walks an EBE solve keeps for reading the mode's predictions back (#3042): the first point
/// to reach the lowest value scored, and the latest point tied with it bit for bit. The mode can
/// tie a point an ulp beside it, walked before it (macOS arm64, `mm_oral` subject 1) or after it
/// (a line-search trial), so one slot keeps the earlier of a tie and the other the later, and the
/// mode is found either way. The mode is not always the lowest value: a candidate scoring lower
/// by under the multistart's `1e-9` is rejected, yet takes the first slot. A tie between three
/// points, or a mode that is not the lowest, is walked again: only a copy is lost, never a value.
#[derive(Default)]
struct KeptWalks([Option<(Vec<u64>, f64, Vec<f64>)>; 2]);

impl KeptWalks {
    /// The value of a kept walk at exactly `e`.
    fn held(&self, e: &[f64]) -> Option<f64> {
        self.0.iter().flatten().find(|(k, ..)| same_bits(k, e)).map(|w| w.1)
    }

    /// Keep `(e, v, preds)` if `v` is a real value that is a new lowest or ties it.
    fn offer(&mut self, e: &[f64], v: f64, preds: &[f64]) {
        let slot = match &self.0[0] {
            _ if !crate::stats::likelihood::is_usable_subject_nll(v) => return,
            None => 0,
            Some(b) if v < b.1 => 0,
            Some(b) if v == b.1 => 1,
            Some(_) => return,
        };
        let (k, bv, p) = self.0[slot].get_or_insert_with(Default::default);
        k.clear();
        k.extend(e.iter().map(|x| x.to_bits()));
        *bv = v;
        p.clear();
        p.extend_from_slice(preds);
    }

    /// The predictions kept at exactly `mode`, if `n_obs` long.
    fn take_at(self, mode: &[f64], n_obs: usize) -> Option<Vec<f64>> {
        self.0
            .into_iter()
            .flatten()
            .find(|(k, _, p)| same_bits(k, mode) && p.len() == n_obs)
            .map(|w| w.2)
    }
}

fn same_bits(k: &[u64], e: &[f64]) -> bool {
    k.len() == e.len() && k.iter().zip(e).all(|(&b, &x)| b == x.to_bits())
}

/// The value of every walk a search integrated, by the exact bits of its point: the objective is a
/// pure function of the point there, so a point met again (a screened start, a probe) is not
/// integrated again. A walk that kept an unfinished segment or a clamped step is not held: the
/// finite-difference gradient reads those counters ([`ebe_gradient_fd`]) and must meet them again.
/// Nor is one that abandoned a timeline: the fit reports how many did.
/// It goes with the solve, and a full one takes no more.
#[derive(Default)]
struct Walked(RefCell<std::collections::HashMap<Vec<u64>, f64>>);

impl Walked {
    /// A memory bound only: 0.3 MB at 30 random effects.
    const MAX: usize = 1024;

    /// The value held for `e`, or `walk`'s. A model whose value drives no solver
    /// ([`crate::stats::likelihood::plan_value_bit_equal`]) is evaluated again for less than
    /// holding its values costs.
    fn or_walk(
        &self, model: &CompiledModel, subject: &Subject, e: &[f64], walk: impl FnOnce() -> f64,
    ) -> f64 {
        if crate::stats::likelihood::plan_value_bit_equal(model, subject) {
            return walk();
        }
        let key: Vec<u64> = e.iter().map(|x| x.to_bits()).collect();
        if let Some(&v) = self.0.borrow().get(&key) {
            return v;
        }
        let (v, stats) = crate::ode::solver::with_solver_stats(walk);
        let mut held = self.0.borrow_mut();
        if clean_run(&stats) && held.len() < Self::MAX {
            held.insert(key, v);
        }
        v
    }
}

/// What the two cold solves of [`find_ebe_routed`] share.
#[derive(Default)]
struct ColdShare {
    /// The first one's screen descents.
    screen: RefCell<Option<Vec<ScreenDescent>>>,
    walked: Walked,
}

/// One inner solve. `cold_seed = false` is the normal solve: the policy's Hessian seed is
/// used only on a genuinely warm start. `cold_seed = true` forces the seed onto a cold start,
/// and returns `None` without solving when the seed declines (a policy without one, not the
/// dense-BFGS route, out of scope, or a failed factorization) — that solve would only
/// reproduce the `cold_seed = false` one.
#[allow(clippy::too_many_arguments)]
fn find_ebe_solve(
    model: &CompiledModel,
    subject: &Subject,
    params: &ModelParameters,
    max_iter: usize,
    tol: f64,
    eta_init: Option<&[f64]>,
    mu_k: Option<&[f64]>,
    restarts: usize,
    schedule: Option<&pk::event_driven::EventSchedule>,
    policy: InnerSolvePolicy,
    cold_seed: bool,
    // `find_ebe_impl`'s two cold solves share one screen, the first filling the cell with its
    // descents and the second taking them, and their walks. `None`: for this solve alone.
    share: Option<&ColdShare>,
    // Where a predicted `eta_init` came from ([`find_ebe_cached_from`]).
    predicted_from: Option<PredictedFrom<'_>>,
) -> Option<EbeResult> {
    let n_eta = model.n_eta;
    let fallback_start = predicted_from.map(|p| p.mode);
    let carried_seed = predicted_from.and_then(|p| p.seed);

    // mu: shift vector (zeros when no mu-referencing)
    // The inner EBE is optimised directly in eta_true space. Mu-referencing is a
    // pure reparametrisation of the search frame (`psi = eta_true + mu`) — it does
    // NOT change the EBE, since the minimum of `individual_nll(eta) + eta'Ω⁻¹eta`
    // is invariant to the constant shift. Searching the offset psi-space mis-scaled
    // the FD gradient step (`~|psi|`) for **additive** mu-refs, where `mu = TVx` is
    // large (e.g. 8) while the curvature lives at `eta ~ O(1)`; the biased gradient
    // drove the inner loop to a wrong eta and a degenerate marginal (issue #302).
    // mu-referencing's real benefit (the H-column gradient reuse) lives in the
    // OUTER loop, so dropping the shift here is correct and leaves the AD inner
    // path bit-identical (an exact gradient is shift-invariant).
    let _ = mu_k;
    let mut eta: Vec<f64> = match eta_init {
        Some(warm) => warm.to_vec(),
        // The cold seed is FREM-aware; see [`cold_eta_seed`]. A warm start already
        // carries good covariate etas.
        None => cold_eta_seed(model, subject, params, n_eta),
    };

    // Diagonal preconditioner for the inner BFGS. FREM posteriors are extremely
    // multi-scale: PK etas have curvature ~1e2 and scale ~0.1, covariate
    // pseudo-obs etas have curvature ~1e6 (EPSCOV variance) and scale ~±40, and
    // near-fixed etas reach ~1e10. With the default H0 = I the search direction
    // is mis-scaled by up to ~1e8 per dimension and BFGS never reaches the true
    // joint mode — the returned η̂ then has an absurd obs-NLL, which makes the
    // IMP/IMPMAP importance proposal (centred on that mode) collapse to ~0 ESS
    // and diverge (issue #406). The preconditioner sets H0 = diag(precondᵢ) with
    // precondᵢ ≈ posterior variance of etaᵢ = 1/(Ω⁻¹ᵢᵢ + dataᵢ), where dataᵢ is
    // the analytic FREM pseudo-obs precision (J=1, R=EPSCOV²); covariate dims
    // get a near-Newton step in one iteration, PK dims fall back to the prior
    // conditional scale. `None` for non-FREM models → identity H0 (unchanged).
    let precond: Option<Vec<f64>> = build_inner_preconditioner(model, subject, params, n_eta);
    // The preconditioner accelerates the inner search (it is the BFGS H0), but it
    // drives the convergence *test* only for FREM, where the raw L2 gradient norm
    // is dominated by the sharp covariate pseudo-obs dims and never reaches `tol`
    // (issue #406). For general FOCE/FOCEI fits the stop test stays raw L2, so the
    // converged EBE — and the estimates — are independent of H0: preconditioning
    // changes only the path to the mode, not the mode itself.
    let stop_precond: Option<&[f64]> =
        if model.frem_config.is_some() { precond.as_deref() } else { None };

    // Per-subject scratch buffers, built once and reused across every
    // BFGS line-search obj call and every Jacobian perturbation. The
    // EventSchedule pre-computes the merged event timeline + per-interval
    // infusion-bound construction (subject-static, doesn't depend on
    // theta/eta) so the event_driven_predictions hot path doesn't have
    // to re-sort + re-allocate on every call. The EventPkParams scratch
    // recycles the per-event Vec<PkParams> backing storage.
    //
    // Event parameter storage is allocated lazily by per-event prediction paths.
    // The schedule is built only when cacheable_schedule permits reuse; a static
    // fast path needs neither event storage nor a merged schedule. It is now a
    // parameter (see `find_ebe_cached`/`build_schedule_cache`) rather than being
    // rebuilt here on every call.
    let pk_scratch_cell = RefCell::new(pk::EventPkParams::default());
    // Custom / time-varying residual-magnitude (#484/#576): η-independent, so
    // computed once per subject here — not inside `agrad`, which BFGS calls on
    // every inner step (and every line-search trial) — instead of re-walking
    // every magnitude expression on each of those calls (#486 review).
    let mult = model.ruv_obs_mult(subject, &params.theta);
    // #658: per-observation residual endpoint keys — η-independent, same hoist as
    // `mult` (a `Selected` error spec's `obs_keys` allocates a fresh `Vec<usize>`,
    // so this avoids re-allocating it on every inner BFGS step).
    let err_keys = model.error_spec.obs_keys(subject);
    // Per-subject `ObsGrad` buffer, reused across every inner BFGS step the same
    // way `pk_scratch_cell` is: `analytic_eta_nll_gradient_with_schedule` takes its
    // previous contents as a reuse hint and stores the fresh result back, so the
    // unified recorder (`exact_obs_grads_into`) overwrites its `ObsGrad`s'
    // `df_deta` allocations in place instead of allocating one `Vec<f64>` per
    // observation on every call.
    let obs_grad_recycle = RefCell::new(Vec::<crate::sens::provider::ObsGrad>::new());
    // The η (bits) whose exact rows `obs_grad_recycle` holds — set by a successful analytic
    // gradient, cleared by anything else that writes the buffer — so the terminal Jacobian at
    // the solve's own end point reuses them instead of recording the subject again (#1564).
    let rows_at: RefCell<Option<Vec<u64>>> = RefCell::new(None);
    // What the last gradient pass yielded beside its rows, at the same η.
    let extras = RefCell::new(PassExtras::default());
    let pred_recycle = RefCell::new(Vec::<f64>::new());
    // `obj`'s own scratch.
    let eta_work = RefCell::new(DVector::zeros(n_eta));
    let prior_work = RefCell::new(DVector::zeros(n_eta));
    // `agrad`'s scratch for its analytic-gradient call, kept separate from `obj`'s above.
    // The `match analytic_eta_nll_gradient_with_schedule(...) { ... }` below has its
    // scrutinee's `&mut …borrow_mut()` temporaries live for the *whole* match — including
    // the `None` arm, which calls `fd` and so re-enters `obj` while
    // those borrows are still outstanding. Sharing one RefCell pair between `obj` and
    // `agrad` would panic there with "already borrowed"; separate cells keep the fallback
    // re-entrant.
    let grad_eta_work = RefCell::new(DVector::zeros(n_eta));
    let grad_prior_work = RefCell::new(DVector::zeros(n_eta));
    // Non-interaction FOCE (#1722): the residual variance is held at the population
    // prediction `f(η = 0)` for the whole search — computed once here, η-independent.
    // `None` (every other estimator, and additive error) is the conditional objective.
    let frozen_var_preds: Option<Vec<f64>> = match policy.ebe_variance {
        EbeVariance::Population => crate::stats::likelihood::population_variance_preds(
            model,
            subject,
            &params.theta,
            n_eta,
        ),
        EbeVariance::Conditional => None,
    };
    let frozen = frozen_var_preds.as_deref();
    if crate::stats::likelihood::variance_preds_missing(model, subject, frozen) {
        return Some(undefined_ebe(model, subject, &eta, Vec::new()));
    }

    // Objective evaluated directly at eta_true (the optimiser variable).
    //
    // A deterministic function of `e` within this solve (θ, Ω, σ, the schedule and the frozen
    // variance are fixed; the cells only recycle allocations), so the last few values are
    // kept by the exact bits of `e`: re-scoring a point the search already evaluated — the
    // converged η, a multi-start candidate — returns that value instead of solving again.
    // The η (bits) whose predictions `pred_recycle` holds, handed to the marginal at the mode.
    let preds_at: RefCell<Vec<u64>> = RefCell::new(Vec::new());
    let obj_uncached = |e: &[f64]| -> f64 {
        let mut scratch = pk_scratch_cell.borrow_mut();
        let mut at = preds_at.borrow_mut();
        at.clear();
        at.extend(e.iter().map(|x| x.to_bits()));
        individual_nll_into_prepared_with_schedule_frozen(
            model,
            subject,
            &params.theta,
            e,
            &params.omega,
            &params.sigma.values,
            // The live `block_sigma` off-diagonals (#847). FOCE/FOCEI estimate
            // ρ, so the inner objective must see the optimizer's current value —
            // reading `model.residual_correlations` here would hold the EBE
            // search at the declared correlation while the outer loop moved it.
            model.residual_cov_at(params),
            &mut scratch,
            schedule,
            err_keys.as_ref(),
            mult.as_deref(),
            &mut pred_recycle.borrow_mut(),
            &mut eta_work.borrow_mut(),
            &mut prior_work.borrow_mut(),
            frozen,
        )
    };
    let memo: RefCell<Vec<(Vec<u64>, f64)>> = RefCell::new(Vec::with_capacity(OBJ_MEMO));
    let memo_get = |e: &[f64]| -> Option<f64> {
        memo.borrow().iter().find_map(|(k, v)| {
            (k.len() == e.len() && k.iter().zip(e).all(|(&b, &x)| b == x.to_bits())).then_some(*v)
        })
    };
    let memo_put = |e: &[f64], v: f64| {
        let mut m = memo.borrow_mut();
        // The evicted entry's key buffer is reused for the new one (#2549 W1).
        let mut key = if m.len() == OBJ_MEMO { m.remove(0).0 } else { Vec::with_capacity(e.len()) };
        key.clear();
        key.extend(e.iter().map(|x| x.to_bits()));
        m.push((key, v));
    };
    // The best points the walk has scored this solve, with the predictions they left: the 4-slot
    // memo above decides which value a lookup returns (a fused gradient pass's value can sit
    // beside the walk's), and only on its miss is the walk's own, a pure function of η, read
    // back from here instead of walked again. The solve reads back one point's predictions —
    // the mode's, normally the lowest value it scored — so [`KeptWalks`] holds two entries, not
    // a vector per η the search and its finite-difference probes visited. An ODE walk is what a
    // repeat is worth skipping; a closed form re-walks for less than the lookup costs.
    let best_walk: RefCell<KeptWalks> = RefCell::new(KeptWalks::default());
    let track_walks = model.ode_spec.is_some();
    let own = Walked::default();
    let walked = share.map_or(&own, |s| &s.walked);
    let obj = |e: &[f64]| -> f64 {
        if let Some(v) = memo_get(e) {
            return v;
        }
        if !track_walks {
            let v = obj_uncached(e);
            memo_put(e, v);
            return v;
        }
        let held = best_walk.borrow().held(e);
        let v = held.unwrap_or_else(|| {
            walked.or_walk(model, subject, e, || {
                let v = obj_uncached(e);
                best_walk.borrow_mut().offer(e, v, &pred_recycle.borrow());
                v
            })
        });
        memo_put(e, v);
        v
    };
    // No random effects: the mode is the empty vector and `H` has no columns, so there is
    // nothing to search, seed or certify — only the objective at it. Without this the solve
    // still ran its seed, gradient and `H` passes per subject per evaluation, each on an
    // empty η (a binary or CTMM model without random effects paid twice the base's fit time).
    if n_eta == 0 {
        let nll = obj(&[]);
        return Some(EbeResult {
            eta: DVector::zeros(0),
            h_matrix: DMatrix::zeros(subject.obs_times.len(), 0),
            fd_h_redone: false,
            terminal_hessian: policy.capture_terminal_hessian.then(|| DMatrix::zeros(0, 0)),
            ipreds: None,
            converged: true,
            used_fallback: false,
            nm_polished: false,
            nll,
            kappas: Vec::new(),
            hard_reject: false,
            screen_moved: false,
            twin_moved: false,
            kink_stall: false,
            iov_scan_moved: false,
        });
    }

    // BFGS with the exact analytic η-gradient from the adjoint's recorder when
    // in scope (Almquist et al. 2015): one recorder evaluation per inner step
    // instead of the FD gradient's ~2·n_eta+1 predictions, and exact → fewer
    // steps. Per-point FD fallback if the provider can't serve a given (θ, η).
    //
    // Enable the objective-stall convergence stop only when the objective carries the adaptive
    // RK45 gradient-noise floor that can sit above `tol` (#555) — i.e. when the *effective*
    // model for this subject is ODE, which includes a closed-form transit/IG subject rerouted to
    // its ODE twin (TV-cov / `TIME`; #719/#814). Analytical/event-driven objectives are exact, so
    // they keep the pure `gnorm < tol` criterion (since #2270 with a relative BFGS pair gate and
    // gradient-verified sub-resolution steps, which ODE objectives do not take).
    // Evaluated at whatever iterate the search is standing on — see the latch in
    // [`dense_bfgs_core`] / [`lbfgs_core`]. The value at the *start* point still drives the
    // two pre-solve policies below (`short_line_search`, `certify_partial`), which have to
    // be decided before the search runs.
    // One decision per evaluated point, shared by the stall stop below and the fused-value
    // checks: the search asks about the same iterate several times (the driver's per-iterate
    // stall test, then the gradient and the fused trial there), keyed by the point's bits.
    let route_cache: RefCell<Option<(Vec<u64>, EvalRoute)>> = RefCell::new(None);
    let route_at = |e: &[f64]| -> EvalRoute {
        let mut c = route_cache.borrow_mut();
        if let Some((k, r)) = c.as_ref() {
            if k.len() == e.len() && k.iter().zip(e).all(|(&b, &x)| b == x.to_bits()) {
                return *r;
            }
        }
        let r = EvalRoute::at(model, subject, &params.theta, e);
        *c = Some((e.iter().map(|v| v.to_bits()).collect(), r));
        r
    };
    let stall_at = |e: &[f64]| route_at(e).ode;
    // Whether the gradient pass's fused value at `e` is bit-equal to the native objective there:
    // the model *actually evaluated* at `e` is closed form (not a transit/IG twin the search has
    // crossed into) and one the plan scores bit-equal (`plan_value_bit_equal`). The memo must
    // hold one engine's values for the line search to compare.
    let fused_value_native_at = |e: &[f64]| -> bool { route_at(e).fused_native };
    // Single gradient closure used by *both* the optimizer and the fallback's stationarity
    // check, so the two agree on convergence: the exact analytic η-gradient (Almquist 2015,
    // one provider eval per step) when in scope with a per-point FD fallback, else FD
    // throughout. Checking the fallback with a *different* (FD) gradient than the analytic
    // one the BFGS converged on mislabels weakly-identified flat-basin EBEs (#587 review).
    let use_analytic = analytic_inner_grad_supported(model, subject);
    let opted_out = inner_analytic_opted_out(model);
    let profile = inner_profile_enabled();
    let fused_first_gradient = RefCell::new(None::<Vec<f64>>);
    // Central differences, both FD arms below (#2868).
    let integrating_step = model_integrating_fd_step(model);
    // Finite-difference gradients this solve has taken: the provenance the gradient-verified
    // ODE step reads ([`GradExact`], #3282 review).
    let fd_taken = std::cell::Cell::new(0usize);
    let fd = |e: &[f64]| {
        fd_taken.set(fd_taken.get() + 1);
        #[cfg(test)]
        INNER_AGRAD_ROUTE.with(|c| c.set((c.get().0, c.get().1, c.get().2 + 1)));
        if !has_value(&obj, e) {
            return no_gradient(n_eta);
        }
        ebe_gradient_fd(&obj, e, None, n_eta, integrating_step.filter(|_| stall_at(e)))
    };
    // The gradient a fused pass ([`PrimeFn`]) took at the exact bits of its point.
    let primed: RefCell<Option<(Vec<u64>, Vec<f64>)>> = RefCell::new(None);
    let agrad = |e: &[f64]| -> Vec<f64> {
        if let Some(g) = fused_first_gradient.borrow_mut().take() {
            return g;
        }
        {
            let mut held = primed.borrow_mut();
            if held.as_ref().is_some_and(|(k, _)| {
                k.len() == e.len() && k.iter().zip(e).all(|(&b, &x)| b == x.to_bits())
            }) {
                return held.take().map(|(_, g)| g).unwrap_or_default();
            }
        }
        let exact = || {
            if opted_out {
                return None;
            }
            let g = crate::sens::ode_provider::adjoint::exact_inner_gradient(
                model, subject, params, e, frozen,
            );
            // Counted here, branch-free, so both callers below share one count (#2209).
            #[cfg(test)]
            INNER_AGRAD_ROUTE
                .with(|c| c.set((c.get().0, c.get().1 + usize::from(g.is_some()), c.get().2)));
            g
        };
        if !use_analytic {
            return exact().unwrap_or_else(|| fd(e));
        }
        let t0 = GRADIENT_TIMINGS.start();
        // Invalidated by emptying, so the key buffer survives for the refill below.
        if let Some(k) = rows_at.borrow_mut().as_mut() {
            k.clear();
        }
        let mut extras = extras.borrow_mut();
        let pass = || {
            analytic_eta_nll_value_gradient_with_schedule(
                model,
                subject,
                &params.theta,
                e,
                &params.omega,
                &params.sigma.values,
                // Live ρ (#847) — the same value `obj` above scores, so the BFGS
                // gradient and objective can never disagree about the residual R.
                model.residual_cov_at(params),
                schedule,
                mult.as_deref(),
                err_keys.as_ref(),
                &mut obs_grad_recycle.borrow_mut(),
                &mut grad_eta_work.borrow_mut(),
                &mut grad_prior_work.borrow_mut(),
                frozen,
                Some(&mut *extras),
            )
        };
        let (g, native) = route_at(e).value_is_native(pass);
        match g {
            Some(g) => {
                // The objective's value at `e`, from the pass that just took its gradient:
                // the search's next `obj(e)` is a memo hit instead of a second walk.
                //
                // Where the pass took an implicit step the two engines differ in the last bits
                // ([`steps_explicitly`]), and the memo must hold one engine's values for the
                // line search to compare: aligning the rules instead costs mm +19% instructions
                // and moves its iterates. Decided at this evaluation, not once per solve: `auto`
                // probes each segment, and a transit/IG solve can cross into its ODE twin.
                if let Some(v) = extras.value.filter(|_| native) {
                    #[cfg(test)]
                    {
                        MEMO_PLAN_PUTS.with(|c| c.set(c.get() + 1));
                        if route_at(e).ode {
                            MEMO_ODE_PUTS.with(|c| c.borrow_mut().push((e.to_vec(), v)));
                        }
                    }
                    memo_put(e, v);
                }
                {
                    // The held key's buffer is refilled, not reallocated (#2549 W1).
                    let mut held = rows_at.borrow_mut();
                    let key = held.get_or_insert_with(Vec::new);
                    key.clear();
                    key.extend(e.iter().map(|v| v.to_bits()));
                }
                #[cfg(test)]
                INNER_AGRAD_ROUTE.with(|c| c.set((c.get().0 + 1, c.get().1, c.get().2)));
                GRADIENT_TIMINGS.record_analytic(t0);
                if profile {
                    PROFILE_INNER_ANALYTIC_GRAD.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                }
                g
            }
            None => {
                if let Some(g) = exact() {
                    GRADIENT_TIMINGS.record_analytic(t0);
                    return g;
                }
                let g = fd(e);
                GRADIENT_TIMINGS.record_fd(t0);
                if profile {
                    PROFILE_INNER_FD_FALLBACK.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                }
                g
            }
        }
    };
    // Value/gradient fusion: where the recorder pass that takes `∇f(x)` also scores `f(x)`
    // ([`analytic_eta_nll_value_gradient_with_schedule`]), the line search's full-step trial runs
    // that one pass — value for the Armijo test, gradient parked in `primed` for the driver's
    // next `grad(x)` — instead of the native objective walk followed by the recorder pass.
    //
    // Closed-form objectives only (`!enable_stall`: the effective model is not an ODE). There the
    // native walk is a few exps and the recorder's first-order pass costs about the same, so the
    // fused trial saves one walk per accepted step (release, pk2_cov −4% instructions, pk1_agq3
    // −2%). On an ODE objective the recorder's first-order integration costs more than the
    // native value integration, and a rejected full step pays it for nothing: measured with the
    // fused trial on, mm +19% instructions (232.7e9 → 277.4e9) and pk2_ode +3%. Those keep the
    // native value-only trial and take only the free direction, the gradient pass's value
    // landing in the objective memo.
    //
    // Re-measured for #2968 (fused trial on ODE, its plan value in the memo and the Armijo test;
    // `RAYON_NUM_THREADS=1`, release, macOS arm64, whole-fit instructions retired, OFV
    // unchanged): mm_oral 10.24e9 → 11.55e9 (+12.8%), warfarin_ode 0.990e9 → 1.023e9 (+3.4%),
    // transit_2cpt 29.72e9 → 29.88e9 (+0.5%). It loses even on transit_2cpt, whose full step
    // #2968 counted as accepted 84% of the time, so a per-subject acceptance-rate rule would not
    // rescue it.
    let fuse_eligible = use_analytic
        && !opted_out
        && !model.residual_cov_at(params).is_dense()
        && model.frem_config.is_none()
        && !matches!(model.bloq_in_force(), crate::types::BloqMethod::M3)
        && subject.obs_records.is_empty()
        && subject.fremtype.iter().all(|&ft| ft == 0);
    let prime_fn = |e: &[f64]| -> Option<f64> {
        // A point the effective model serves with an ODE twin is scored natively; the gradient
        // pass the driver takes anyway is not run early.
        if !fused_value_native_at(e) {
            return None;
        }
        let g = agrad(e);
        {
            let mut held = primed.borrow_mut();
            let key = held.get_or_insert_with(|| (Vec::new(), Vec::new()));
            key.0.clear();
            key.0.extend(e.iter().map(|v| v.to_bits()));
            key.1 = g;
        }
        // The value `agrad` just memoised (absent when its pass could not score `e`: the
        // gradient stays parked for the `grad(e)` the driver takes anyway).
        memo_get(e)
    };
    let gauss_newton = GaussNewton {
        model,
        subject,
        params,
        mult: mult.as_deref(),
        err_keys: err_keys.as_ref(),
        frozen,
        prior_inv: params.omega.inv.as_slice(),
        densities: &model.eta_densities,
    };
    let metric_fn = |e: &[f64], h: &mut [f64]| {
        let held = rows_at.borrow().as_ref().is_some_and(|k| same_bits(k, e));
        (held && gauss_newton.metric(e, &obs_grad_recycle.borrow(), &extras.borrow().dense_m, h))
            .then_some(gauss_newton.prior_inv)
    };
    let metric: Option<Metric<'_, '_>> =
        serves_metric(model, subject, use_analytic, policy.kick).then(|| Metric::of(&metric_fn));
    // nlmixr2est's `warm="calc"` idea: seed dense BFGS from the conditional
    // Gauss–Newton metric at the current warm EBE and population parameters.
    // The common path obtains that metric and the first gradient in one light
    // first-order sensitivity pass; special cases retain the full provider.
    // A failed/out-of-scope factorization falls through to the historical
    // identity/diagonal metric.
    //
    // Only the dense BFGS consumes the seed: skip the provider pass outright when the
    // stage routes this subject to Nelder–Mead or to L-BFGS (`inner_minimize_with_grad`),
    // where the matrix would be computed and dropped.
    //
    // A cold start is seeded only when `find_ebe_impl` asks for it (`cold_seed`),
    // as the second of the two cold solves it compares. An all-zero "warm" start
    // is a cold placeholder.
    let seed_kind = policy.seed;
    let dense_bfgs_route =
        !matches!(inner_optimizer_mode(), crate::types::InnerOptimizer::NelderMead)
            && !inner_use_lbfgs(n_eta, metric.is_some());
    let warm_start = policy.is_warm(eta_init);
    let seeded =
        seed_kind != InnerHessianSeed::None && dense_bfgs_route && (warm_start || cold_seed);
    // The Hessian carried from the mode this warm start was predicted from, where it seeds.
    let carried_seed = carried_seed.filter(|h| {
        seed_kind == InnerHessianSeed::Exact
            && warm_start
            && !cold_seed
            && h.nrows() == n_eta
            && h.ncols() == n_eta
    });
    // Whether a seed's own pass takes the start's gradient below.
    let fresh_seed = seeded && carried_seed.is_none();
    // A predicted start out of the model's domain starts at the mode it was predicted from
    // ([`find_ebe_cached_from`]); memoised, so the search's first evaluation reuses it. Out of
    // the domain is what the objective reports there: not finite, or on the
    // `SUBJECT_SENTINEL_NLL` rail it maps an undefined point to.
    if let Some(fallback) = fallback_start.filter(|f| f.len() == eta.len()) {
        // The search takes the gradient here whatever the value is, unless the start is given up:
        // taken first, its pass answers for the value too. Whether it was differenced says
        // nothing of a search from another start.
        let taken = fd_taken.get();
        if route_at(&eta).explicit && use_analytic && !fresh_seed {
            let g = agrad(&eta);
            *primed.borrow_mut() = Some((eta.iter().map(|v| v.to_bits()).collect(), g));
        }
        if start_at_fallback_if_unusable(obj(&eta), &mut eta, fallback) {
            fd_taken.set(taken);
        }
    }
    let enable_stall = stall_at(&eta);
    let prime: Option<&PrimeFn<'_>> =
        (fuse_eligible && !enable_stall).then_some(&prime_fn as &PrimeFn<'_>);
    // Every Nelder–Mead end point below is certified on stationarity with the gradient,
    // metric and stall predicate this BFGS used — never on NM's own simplex spread (#1527).
    let cert = FallbackCertifier {
        grad: &agrad,
        precond: precond.as_deref(),
        stop_precond,
        stall_at: &stall_at,
        may_kink: kink::may_kink(model, subject, policy.kick),
        n: n_eta,
        max_iter,
        tol,
    };
    // #2279: a warm start the certificate already accepts is returned as it stands, with no
    // seed pass and no search (`InnerSolvePolicy::keep_certified_start`).
    let start_certified =
        policy.keep_certified_start && warm_start && cert.certifies_in_place(&obj, &eta);
    let seed = (!start_certified && seeded)
        .then(|| {
            // The incumbent's exact inner Hessian at the mode this warm start was predicted
            // from, carried from its gradient pass (#2549), stands in for a fresh one at the
            // start: an SPD metric of the same objective at a point O(Δx) away, so the first
            // step is still the Newton step the prediction approximates and the search ends
            // at the same mode, without a second-order recording per warm solve.
            // It honours the same declines as a fresh one (`inner_seed_declined`).
            if let Some(h) = carried_seed {
                return (!inner_seed_declined(model, subject)).then(|| (h.clone(), None));
            }
            let fresh = analytic_inner_seed_hessian(
                model,
                subject,
                params,
                &eta,
                schedule,
                mult.as_deref(),
                err_keys.as_ref(),
                &mut obs_grad_recycle.borrow_mut(),
                seed_kind == InnerHessianSeed::Exact,
                frozen,
            );
            #[cfg(test)]
            if fresh.is_some() {
                FRESH_SEEDS_FORMED.with(|n| n.set(n.get() + 1));
            }
            fresh
        })
        .flatten();
    // A seed that hands back a fused first gradient took it on the light path, whose rows in
    // the buffer are the `exact_obs_grads_in` recording at exactly this `eta`, the one
    // `ebe_h_matrix` would repeat. They are held for the terminal Jacobian like an analytic
    // gradient's, so a warm solve that returns its start records the subject once, not
    // twice. Any other pass (the full one, a light one that declined after writing) leaves rows
    // that are not this point's, or none: the key is cleared. The carried Hessian takes no pass.
    {
        let fused_rows = use_analytic && matches!(seed, Some((_, Some(_))));
        let mut held = rows_at.borrow_mut();
        if fused_rows {
            let key = held.get_or_insert_with(Vec::new);
            key.clear();
            key.extend(eta.iter().map(|v| v.to_bits()));
        } else if let Some(k) = held.as_mut().filter(|_| fresh_seed) {
            k.clear();
        }
    }
    let initial_hessian = seed.map(|(hessian, gradient)| {
        if use_analytic {
            *fused_first_gradient.borrow_mut() = gradient;
        }
        hessian
    });
    #[cfg(test)]
    LAST_INITIAL_HESSIAN.with(|h| *h.borrow_mut() = initial_hessian.clone());
    if cold_seed && initial_hessian.is_none() {
        return None;
    }
    let short_line_search = policy.accelerate_exact_outer
        && use_analytic
        && !enable_stall
        && model.frem_config.is_none();
    let result = if start_certified {
        InnerExit::Converged
    } else {
        inner_minimize_with_prime(
            &obj,
            prime,
            &agrad,
            &mut eta,
            n_eta,
            max_iter,
            tol,
            precond.as_deref(),
            initial_hessian.as_ref(),
            stop_precond,
            &stall_at,
            short_line_search,
            &|| !kink::kink_suspected(model, kink::everywhere(policy.kick)) && fd_taken.get() == 0,
            // Not on every model (#3159 land): on by default it fired 390 times in a smooth
            // transit fit, and the EBEs it moved broke BOBYQA's convergence.
            kink::kink_escape_allowed(model, use_analytic, kink::everywhere(policy.kick)),
            metric,
        )
    };

    // If BFGS failed, fall back to Nelder-Mead. The recovery policy depends on whether the
    // objective carries a gradient-noise floor (ODE) or is exact (analytical / event-driven /
    // FREM):
    //   * ODE (#555): the "failure" is usually a *certification* failure — the adaptive RK45
    //     gradient-noise floor blocks `gnorm < tol` at a genuine mode. Keep the lower-objective
    //     of {BFGS partial, NM-from-0} so a correct, lower-objective partial is never discarded
    //     for a worse NM basin (the #555 bug). See [`argmin_inner_fallback`].
    //   * Exact objectives: there is no noise floor, so a BFGS failure is genuine
    //     non-convergence and the partial may be a non-stationary, merely-low-objective point
    //     (e.g. run out along a FREM covariate pseudo-obs flat direction). Keeping it would
    //     mis-center the FREM/IMP proposal, so recover with NM from η=0 (or the warm partial)
    //     exactly as prior releases — bit-identical for analytical/FREM fits.
    // A search stuck at its mode is converged ([`certified_stuck_partial`], #2497), FREM
    // excepted: its restart is what re-centers the proposal (above).
    let result =
        if model.frem_config.is_none() && certified_stuck_partial(result, &cert, &obj, &mut eta) {
            InnerExit::Converged
        } else {
            result
        };
    let bfgs_converged = result.converged();
    let (nm_converged, mut used_fallback) = if !bfgs_converged {
        let partial = eta.clone();
        // A final BFGS update can meet the requested tolerance exactly as the iteration
        // budget expires. Avoid a redundant cold recovery only when the same analytical
        // gradient used by BFGS certifies that final point at the caller's tolerance.
        // FD, ODE/FREM, and genuinely non-stationary partials retain recovery.
        let certify_partial = !enable_stall
            && model.frem_config.is_none()
            && policy.accelerate_exact_outer
            && use_analytic
            && certifies_analytic_partial(grad_norm_metric(&agrad(&partial), stop_precond), tol);
        if certify_partial {
            (true, false)
        } else {
            let cold = cold_eta_seed(model, subject, params, n_eta);
            let outcome = if enable_stall {
                let (best, ok) = argmin_inner_fallback(&obj, &partial, &cold, &cert);
                eta = best;
                (ok, true)
            } else if model.frem_config.is_some() {
                // FREM: the BFGS partial can be a *non-stationary*, merely-low-objective point (run
                // out along a covariate pseudo-obs flat direction) that would mis-center the
                // FREM/IMP proposal, so the restart is what re-centers it. The restart itself now
                // starts from the FREM-aware `cold` seed rather than a plain zero vector (#1349) —
                // NM cannot travel the ±40 a covariate eta needs from η=0, so the "re-centred"
                // point it returned had its covariate etas still at zero and its PK etas carrying
                // the resulting block-Ω⁻¹ force.
                let warm = ebe_warm_start_enabled() && partial.iter().all(|v| v.is_finite());
                let seed = if warm { partial } else { cold };
                let (recovered, ok) = cert.nelder_mead_recover(&obj, seed, &|_| true);
                eta = recovered;
                (ok, true)
            } else {
                // Non-FREM exact objective (#378): a BFGS "failure" is often a *near-stationary*
                // partial that merely could not reach a tightened `inner_tol` — on a multimodal
                // subject the closed-form BFGS finds the *better* mode but stalls at a gradient norm
                // just above `tol` (e.g. 3-cpt proportional subject-14: partial at the global mode,
                // gnorm ≈ 2e-5 > tol 1e-5). Recovering with a cold NM then *discarded* that global
                // partial for a worse local basin, and the tightened inner tol (#330: 1e-4→1e-5)
                // flipped exactly this subject from "converged" to "failed→worse fallback" — the
                // ODE↔analytical marginal-OFV divergence in #378. Keep the lower-objective of
                // {partial, NM} instead, so a good partial is never traded for a worse NM basin —
                // the same guard the ODE path already uses (#555).
                let (best, ok) = argmin_inner_fallback(&obj, &partial, &cold, &cert);
                eta = best;
                (ok, true)
            };
            outcome
        }
    } else {
        (false, false)
    };

    let mut ebe_exit = if bfgs_converged { result } else { InnerExit::certified(nm_converged) };
    let mut nll = obj(&eta);
    let primary_end = eta.clone();

    // ── Guarded multi-start inner EBE (`[fit_options] inner_restarts`) ──────
    // A multimodal individual objective traps a single warm-started BFGS in
    // whichever basin the start point sits in. Two families produce this:
    //   1. Saturable / reset dynamics (a high-V/low-conc basin vs a low-V/high-
    //      conc basin) on the event-driven path — subjects with system resets or
    //      time-varying covariates. These are scanned on *every* random effect.
    //   2. Weakly-identified random effects on a nonlinear readout (#891): a flat
    //      individual objective in some η direction admits a distant, lower mode
    //      that a warm/cold BFGS descent silently misses (e.g. fluconazole's
    //      poorly-identified V1, ~48% shrinkage — η̂≈+0.5 vs the global −2.0).
    //      These subjects carry no resets / TV-covariates, so family 1's gate
    //      never scanned them; we now detect the flat coordinate directly and
    //      scan only it.
    // When `inner_restarts > 0` a scanned coordinate re-solves from `inner_restarts`
    // Ω-scaled alternate seeds (`±2·sd`, `±3·sd`, …) and keeps the lowest-objective
    // mode. Gated on a COLD start (`!is_warm_start`: no `eta_init`, or the all-zero
    // placeholder the outer loop's first evaluation passes): the outer loop warm-starts
    // the inner EBE from the previous iteration's mode, so once the basin is picked at
    // iteration 0 the warm start carries it forward — no re-scan every outer eval
    // (~12× slower). So the scan runs on cold solves only, and not again where it found
    // nothing ([`CleanScan`]): the pre-flight
    // (`freeze_flat_thetas`), the first evaluation of each optimizer leg (a #1565 basin
    // restart is a new leg, from a fresh all-zero cache) and the final cold re-solve, each
    // under both Hessian metrics when the policy is seeded (`find_ebe_impl`). A fit's first
    // leg skips its scan when the pre-flight froze nothing: it starts at the same point,
    // from the pre-flight's EBEs (#2076), which removes two of the six scans per subject
    // per fit that #2014 measured on `examples/schnider.ferx` with no restart. The
    // `global_search` pre-search's probes start from zeros too, but run with
    // `inner_restarts = 0` (`presearch_probe_options`). A subject whose η̂ is
    // exactly zero (no observations: the prior alone) hands zeros back as its next start,
    // so it is re-scanned each evaluation; its seeds solve the prior's quadratic and
    // reconverge to zero.
    // An alternate seed replaces the warm-start mode only when it reaches a
    // meaningfully lower objective (`cand_nll + MODE_SLACK < nll`); a seed that merely
    // reconverges to the same basin is rejected by that guard. So a scanned
    // coordinate's EBE is unchanged from `inner_restarts = 0` unless a seed finds a
    // strictly better mode.
    // A candidate that replaces the incumbent replaces its convergence flag too
    // (`ebe_exit = ok`, in both the screen and the axis scan): a descent that stopped
    // at `inner_maxiter` below a converged incumbent is not a mode, and keeping the
    // incumbent's `true` reported it as one and hid it from `max_unconverged_frac` (#2100).
    // It is still taken — it is strictly lower, so likely in the better basin. Likewise
    // `used_fallback`: a candidate is a primary-search descent, so it clears the flag a
    // replaced fallback point set, and `n_fallback` counts the points a fallback returned
    // rather than the solves in which one ran (#2589).
    let mut screen_moved = false;
    let mut twin_moved = false;
    // A multi-start an earlier pass of the fit ran at this point, and that kept this mode, is
    // not run again ([`CleanScan`]). A mode this search did not certify is always checked.
    let certified = ebe_exit.is_mode();
    let scan = (restarts > 0 && !policy.is_warm(eta_init)).then(|| {
        let scan = Scan::new(model, params, &eta, restarts, &policy, max_iter, tol);
        (CleanScan::of(model, subject), scan)
    });
    if let Some((clean, scan)) =
        scan.filter(|(clean, scan)| !(certified && clean.answers(scan, &params.omega)))
    {
        #[cfg(test)]
        {
            EBE_MULTISTARTS_STARTED.with(|n| n.set(n.get() + 1));
            with_recording(|r| {
                r.multistarts.push(subject.id.clone());
                let p = r.current_pass;
                r.multistart_passes.push(p);
            });
        }
        // The modes found so far: a descent on its way to one of them stops ([`Metric::known`]).
        // A twin seed's is not asked: it is built to end at another mode.
        let mut known = Vec::new();
        note_mode(&mut known, ebe_exit, &eta, nll);
        // ── Flip-flop twin seed (`[fit_options] inner_twin_seed`, #2095) ────────
        // The commonest off-axis mode the screen below exists for has a closed form: on a
        // one-compartment oral model, `(CL, V, ka)` and `(CL, V·k/ka, k)` with `k = CL/V`
        // give the same concentration curve. So one descent from the incumbent's twin
        // reaches it by construction, where the screen reaches it only when a Sobol point
        // lands in its basin. [`flip_flop_twin_start`] declines every model on which the
        // twin is not an exact `η` translation, and the descent is kept under the screen's
        // acceptance, so a declined or unimodal subject is bit-identical to
        // `inner_twin_seed = false`.
        if policy.twin_seed {
            if let Some(start) = flip_flop_twin_start(model, subject, &params.theta, &eta) {
                #[cfg(test)]
                TWIN_SEEDS_RUN.with(|n| n.set(n.get() + 1));
                let mut cand = start;
                // No kink escape on this probe (#3159 review): it is a short, independent
                // exploration of the flip-flop twin, not the primary solve.
                let ok = inner_minimize_with_grad(
                    &obj,
                    prime,
                    &agrad,
                    &mut cand,
                    n_eta,
                    max_iter,
                    tol,
                    precond.as_deref(),
                    None,
                    stop_precond,
                    &stall_at,
                    false,
                    false,
                    metric,
                );
                if cand.iter().all(|v| v.is_finite()) {
                    let cand_nll = obj(&cand);
                    if cand_nll + MODE_SLACK < nll
                        && omega_distance(&cand, &eta, &params.omega) > SCREEN_MIN_OMEGA_DIST
                    {
                        nll = cand_nll;
                        eta = cand;
                        ebe_exit = ok;
                        used_fallback = false;
                        twin_moved = true;
                    }
                }
            }
        }
        // ── Sobol screen (`[fit_options] inner_screen`, #2013) ──────────────
        // The axis scan below re-seeds one coordinate at a time, so it cannot reach a
        // mode that lies off every axis: the flip-flop twin of a one-compartment oral
        // subject sits where `η_ka` and `η_V` move together (`ka ↔ CL/V`), and a cold
        // BFGS from η = 0 and every axis seed descend into the same shallower basin.
        // The screen scores `policy.screen` quasi-random points from `N(0, 4Ω)`, keyed
        // by the subject's ID, and descends from spread-out starts among the lowest until
        // three descents end apart or `SCREEN_MAX_DESCENTS` have run (#3178). A descent
        // replaces the incumbent only when it is lower by more than the same `1e-9` the
        // axis scan uses AND lies more than `SCREEN_MIN_OMEGA_DIST` from it in the Ω⁻¹
        // metric: a descent that reconverges to the incumbent's basin, whatever its
        // objective, never moves the EBE. So a unimodal subject is bit-identical to
        // `inner_screen = 0`, at the price of `N` objective evaluations and up to
        // `SCREEN_MAX_DESCENTS` descents per cold solve.
        if policy.screen > 0 {
            let shared = share.and_then(|c| c.screen.borrow_mut().take());
            let descents: Vec<ScreenDescent> = match shared {
                Some(d) => d,
                None => {
                    let d = screen_descents(
                        &obj,
                        &agrad,
                        &params.omega,
                        n_eta,
                        policy.screen,
                        &subject.id,
                        max_iter,
                        tol,
                        precond.as_deref(),
                        stop_precond,
                        &stall_at,
                        prime,
                        metric,
                        &mut known,
                    );
                    if let Some(c) = share {
                        *c.screen.borrow_mut() = Some(d.clone());
                    }
                    d
                }
            };
            for (cand, ok, cand_nll) in descents.into_iter().flatten() {
                if cand_nll + MODE_SLACK < nll {
                    if omega_distance(&cand, &eta, &params.omega) > SCREEN_MIN_OMEGA_DIST {
                        nll = cand_nll;
                        eta = cand;
                        ebe_exit = ok;
                        used_fallback = false;
                        screen_moved = true;
                    } else {
                        #[cfg(test)]
                        SCREEN_SAME_BASIN_REJECTS.with(|n| n.set(n.get() + 1));
                    }
                }
            }
        }
        // Reset / TV-covariate subjects (family 1) scan every coordinate, exactly
        // as before — bit-identical; an inert first-record reset does not count (#2081).
        // Everyone else (family 2) is probed per
        // coordinate and scans only the weakly-identified ones, so well-informed
        // subjects pay just `2·n_eta` cheap objective evaluations and their EBE
        // stays bit-identical to `inner_restarts = 0` (no seed solve runs).
        let scan_all = subject.has_effective_resets() || subject.has_tv_covariates();
        let scan_coord: Vec<bool> = if scan_all {
            vec![true; n_eta]
        } else {
            weakly_identified_coords(&obj, &eta, nll, &params.omega, n_eta)
        };
        let sds: Vec<f64> =
            omega_prior_diag(&params.omega, n_eta).iter().map(|p| p.var.max(0.0).sqrt()).collect();
        let mut axis_moved = false;
        for mut cand in axis_seed_starts(
            &eta,
            &vec![0.0; n_eta],
            &scan_coord,
            &sds,
            restarts,
            Some(&params.omega.matrix),
        ) {
            // No kink escape on this probe (#3159 review): a restart seed already starts at a
            // sizeable step, not on the search's own mode.
            let ok = inner_minimize_with_grad(
                &obj,
                prime,
                &agrad,
                &mut cand,
                n_eta,
                max_iter,
                tol,
                precond.as_deref(),
                None,
                stop_precond,
                &stall_at,
                false,
                false,
                metric.map(|m| m.after(&known)),
            );
            if cand.iter().all(|v| v.is_finite()) {
                let cand_nll = obj(&cand);
                note_mode(&mut known, ok, &cand, cand_nll);
                if cand_nll + MODE_SLACK < nll {
                    nll = cand_nll;
                    eta = cand;
                    ebe_exit = ok;
                    used_fallback = false;
                    axis_moved = true;
                    #[cfg(test)]
                    AXIS_SWAPS.with(|n| n.set(n.get() + 1));
                }
            }
        }
        MULTISTART_PROFILE.record(twin_moved, screen_moved, axis_moved);
        if !(twin_moved || screen_moved || axis_moved) {
            clean.keep(scan);
        }
    }

    // Kick restarts around the incumbent (#3159): a second mode a barrier away. Each probe is
    // capped and cheap; the walk's end point is re-descended to the search's own tolerance
    // before it is compared and adopted (`kink::kick_restarts`'s `finish`, #3159 review).
    if kink::kicks_allowed(model, use_analytic, policy.kick, policy.settling) {
        #[cfg(test)]
        with_recording(|r| r.kicked.push(subject.id.clone()));
        let sds: Vec<f64> =
            omega_prior_diag(&params.omega, n_eta).iter().map(|p| p.var.max(0.0).sqrt()).collect();
        let probe = |cand: &mut Vec<f64>| {
            inner_minimize_with_grad(
                &obj,
                prime,
                &agrad,
                cand,
                n_eta,
                max_iter.min(kink::KICK_MAX_ITER),
                tol,
                precond.as_deref(),
                None,
                stop_precond,
                &stall_at,
                false,
                false,
                metric,
            );
        };
        let finish = |cand: &mut Vec<f64>| {
            inner_minimize_with_grad(
                &obj,
                prime,
                &agrad,
                cand,
                n_eta,
                max_iter,
                tol,
                precond.as_deref(),
                None,
                stop_precond,
                &stall_at,
                false,
                use_analytic,
                metric,
            )
        };
        if let Some((cand, cand_nll, ok)) =
            kink::kick_restarts(&eta, nll, &sds, &obj, probe, finish)
        {
            nll = cand_nll;
            eta = cand;
            ebe_exit = ok;
            used_fallback = false;
        }
    }

    if cert.certify_adopted(&obj, &primary_end, &mut eta, &mut ebe_exit) {
        nll = obj(&eta);
    }

    // ── Runaway-EBE guard (#958) ───────────────────────────────────────────
    // A gradient the search cannot trust can march the inner BFGS tens of prior
    // SDs away from η = 0 and then *certify* the point it lands on: the objective
    // stops improving (the steps are noise, not descent) and the gradient norm
    // plateaus, which is exactly the objective-stall stop's acceptance condition
    // (#555). Nothing downstream re-checks the result, so the subject contributes
    // a mode that is not a mode to the FOCE/FOCEI objective, and the reported OFV
    // becomes gradient-path-dependent.
    //
    // The trigger is not exotic. Finite-difference inner gradients difference an
    // objective whose value carries the ODE solver's local error (~`ode_abstol`),
    // amplified in the residual term by `1/R`. Once a prediction is driven toward
    // zero under a proportional error model, `R` falls as `f²` toward zero while
    // the noise stays at `ode_abstol` (1e-9 by default), so the differenced signal
    // is ~1e8 × smaller than the noise riding on it and the FD gradient can come
    // back with the wrong *sign*. No FD step size repairs that — too small and it
    // is noise, too large and it truncates on a very curved objective — so the
    // inner loop needs a correctness backstop rather than a better step.
    //
    // `ηᵀΩ⁻¹η` is the natural detector: it is the prior's own metric (χ²(n_eta) at
    // the truth), it is scale-free, and it is already what the objective penalises.
    // The threshold is deliberately far out — [`RUNAWAY_EBE_MAHA_PER_ETA`] is 10
    // prior SDs per random effect — so a merely-unusual subject never trips it and
    // every fit whose EBEs are plausible stays bit-identical.
    //
    // Recovery is Nelder–Mead from the prior mean: derivative-free, so it is immune
    // to the noise that produced the runaway in the first place (the objective's
    // *value* is fine — only its finite difference is not).
    //
    // The guard is deliberately **strictly objective-improving**: it swaps in the
    // recovered point only when that point has a lower objective, and it leaves the
    // convergence flag alone otherwise. A far-out EBE is not by itself proof of a
    // numerical artifact — a grossly misspecified subject can have its true posterior
    // mode tens of prior SDs out, and if a derivative-free search from the prior mean
    // cannot beat that point then it *is* the objective's minimum and there is no
    // evidence against it. So a distance check alone never demotes a result or
    // rewrites one; only actually finding something better does. That keeps every fit
    // whose inner loop was already right bit-identical, whether its EBEs are plausible
    // or merely extreme.
    let runaway_limit = RUNAWAY_EBE_MAHA_PER_ETA * n_eta as f64;
    if ebe_prior_maha(&eta, &params.omega) > runaway_limit {
        // Certified on stationarity (#1527), and a certifying polish may not march back past
        // the runaway limit — the gradient is exactly what this guard does not trust.
        let (cold, cold_ok) = cert.nelder_mead_recover(&obj, vec![0.0; n_eta], &|e| {
            ebe_prior_maha(e, &params.omega) <= runaway_limit
        });
        if cold.iter().all(|v| v.is_finite()) {
            let cold_nll = obj(&cold);
            if cold_nll < nll {
                nll = cold_nll;
                eta = cold;
                ebe_exit = InnerExit::certified(cold_ok);
                used_fallback = true;
            }
        }
    }

    // The optimiser variable already is eta_true (mean-zero, NONMEM-compatible).
    let eta_true: Vec<f64> = eta;

    let terminal_work = (policy.capture_terminal_hessian && terminal_hessian_reuse_enabled())
        .then(|| analytic_terminal_work(model, subject, params, &eta_true))
        .flatten();
    let terminal_hessian = terminal_work.as_ref().map(|(_, h)| h.clone());
    // The last analytic gradient's rows, when it was taken at exactly this η: the same
    // `exact_obs_grads_into` recording `ebe_h_matrix` would repeat, so the same Jacobian.
    // Built only when the terminal work carries no Jacobian of its own.
    let held_jac = || {
        rows_at
            .borrow()
            .as_ref()
            // An empty key holds no rows (η is never empty here: the no-random-effect
            // case returned above).
            .filter(|bits| {
                !bits.is_empty() && bits.iter().copied().eq(eta_true.iter().map(|v| v.to_bits()))
            })
            .and_then(|_| {
                let rows = obs_grad_recycle.borrow();
                (rows.len() == subject.obs_times.len()
                    && rows.iter().all(|r| r.df_deta.len() == n_eta))
                .then(|| DMatrix::from_fn(rows.len(), n_eta, |j, k| rows[j].df_deta[k]))
            })
    };
    let redone_before = fd_h_redone_on_this_thread();
    let h_matrix = ebe_h_matrix(
        model,
        subject,
        params,
        &eta_true,
        terminal_work.map(|(jac, _)| jac).or_else(held_jac),
        &mut pk_scratch_cell.borrow_mut(),
        schedule,
    );
    let fd_h_redone = fd_h_redone_on_this_thread() > redone_before;
    // The forward the solve's last gradient (or this Jacobian) took at `η̂`, for the outer
    // gradient's reverse at the same point.
    if use_analytic {
        crate::sens::ode_provider::adjoint::keep_forward(model, subject, &params.theta, &eta_true);
    }
    let at_mode = |k: &[u64]| k.iter().copied().eq(eta_true.iter().map(|v| v.to_bits()));
    let n_obs = subject.obs_times.len();
    let ipreds = if at_mode(&preds_at.borrow()) && pred_recycle.borrow().len() == n_obs {
        Some(pred_recycle.take())
    } else {
        // The last walk was another point (a line-search trial beside the mode).
        let kept = best_walk.take().take_at(&eta_true, n_obs);
        #[cfg(test)]
        BEST_WALK_RESTORES.with(|c| c.set(c.get() + usize::from(kept.is_some())));
        kept
    };

    Some(EbeResult {
        eta: DVector::from_column_slice(&eta_true),
        h_matrix,
        fd_h_redone,
        terminal_hessian,
        ipreds,
        converged: ebe_exit.converged(),
        used_fallback,
        nm_polished: ebe_exit == InnerExit::NmMoved,
        nll,
        kappas: Vec::new(),
        hard_reject: false,
        screen_moved,
        twin_moved,
        kink_stall: ebe_exit == InnerExit::KinkStall,
        iov_scan_moved: false,
    })
}

/// The `H` matrix (`∂f/∂η`, `n_obs × n_eta`) a non-IOV EBE solve reports at `eta`.
///
/// Match the gradient path, so the H matrix is consistent with the gradient that drove
/// convergence. Inner half of the gradient-path policy ("gradient-based optimizers use
/// sensitivities, FD fallback"): the exact analytic `∂f/∂η` Jacobian when the model is in
/// the supported analytical scope, else the FD Jacobian. `captured_jac` is the Jacobian an
/// `analytic_terminal_work` pass already produced; it is taken under exactly the
/// conditions the dedicated light call would run (same scope predicate, same finiteness
/// filter), so capturing a Hessian never widens which subjects get an analytic Jacobian.
///
/// A function of `(model, subject, θ, η)` alone — `pk_scratch` and `schedule` are reused
/// buffers — which is what lets [`ebe_h_matrices_at`] rebuild the H of EBEs a fit
/// reported (#2026). A `captured_jac` is the same `∂f/∂η` out of the full sensitivity
/// pass rather than the light one, equal to it to about one ULP, not bit for bit.
fn ebe_h_matrix(
    model: &CompiledModel, subject: &Subject, params: &ModelParameters, eta: &[f64],
    captured_jac: Option<DMatrix<f64>>, pk_scratch: &mut pk::EventPkParams,
    schedule: Option<&pk::event_driven::EventSchedule>,
) -> DMatrix<f64> {
    let n_eta = model.n_eta;
    let t_jac = GRADIENT_TIMINGS.start();
    let analytic_jac: Option<DMatrix<f64>> = if analytic_inner_grad_supported(model, subject) {
        #[cfg(test)]
        if captured_jac.is_none() {
            with_recording(|r| r.fresh_jacobians.push(subject.id.clone()));
        }
        match captured_jac {
            Some(jac) => Some(jac),
            None => crate::sens::ode_provider::adjoint::exact_obs_grads(
                model,
                subject,
                &params.theta,
                &params.sigma.values,
                eta,
            )
            .filter(|rows| rows.len() == subject.obs_times.len())
            .map(|rows| DMatrix::from_fn(rows.len(), n_eta, |j, k| rows[j].df_deta[k])),
        }
        .filter(|j| j.iter().all(|v| v.is_finite()))
    } else {
        None
    };
    if analytic_jac.is_some() {
        GRADIENT_TIMINGS.record_jac_analytic(t_jac);
    }

    // When the exact analytic Jacobian is available, skip the FD fallback
    // entirely — previously it was always computed and then discarded by an
    // `unwrap_or`, a full O(n_eta) sweep per subject per outer iteration that
    // directly undercut the speed premise (PR #381 review finding #10).
    match analytic_jac {
        Some(j) => j,
        // The exact Jacobian from the adjoint's recording (every engine it serves).
        None => match (!inner_analytic_opted_out(model))
            .then(|| {
                crate::sens::ode_provider::adjoint::exact_eta_jacobian(
                    model,
                    subject,
                    &params.theta,
                    &params.sigma.values,
                    eta,
                )
            })
            .flatten()
        {
            Some(mut j) => {
                overwrite_frem_pseudo_obs_rows(&mut j, model, subject, n_eta);
                j
            }
            None => {
                // FD Jacobian fallback for models no exact provider covers.
                let t0 = GRADIENT_TIMINGS.start();
                let j = if model.is_sde() {
                    sde_jacobian_fd(model, subject, params, eta)
                } else {
                    compute_jacobian_fd(model, subject, &params.theta, eta, pk_scratch, schedule)
                };
                GRADIENT_TIMINGS.record_jac_fd(t0);
                j
            }
        },
    }
}

/// The `H` matrices the inner loop reports alongside `etas` and `kappas` — one per subject,
/// built at those EBEs by the same per-subject rule the solve finishes with
/// ([`ebe_h_matrix`], or [`iov_ebe_h_matrix`] under IOV), without solving anything.
///
/// For a caller holding EBEs whose curvature was not kept: `run_covariance` on a fit that
/// reported a non-cold EBE candidate (#2026), where the score cross-product reads `H`.
/// Bit for bit the `H` of any solve that captured no terminal Hessian; to about one ULP
/// that of a Laplace/AGQ objective-only evaluation that did.
/// `kappas` is indexed like the inner loop's own (an empty slot for a subject with no
/// occasions). A `[mixture]` fit's MIXEST H comes from its class solves, not from here.
pub(crate) fn ebe_h_matrices_at(
    model: &CompiledModel, population: &Population, params: &ModelParameters,
    etas: &[DVector<f64>], kappas: &[Vec<DVector<f64>>],
) -> Vec<DMatrix<f64>> {
    let subjects = &population.subjects;
    crate::par::map(subjects.len(), |i| {
        ebe_h_matrix_of(model, &subjects[i], params, etas[i].as_slice(), &kappas[i])
    })
}

/// One subject's `H` at its EBE, by the rule the inner loop finishes with and with no captured
/// Jacobian. `kappas` is read on the IOV route only.
fn ebe_h_matrix_of(
    model: &CompiledModel, subject: &Subject, params: &ModelParameters, eta: &[f64],
    kappas: &[DVector<f64>],
) -> DMatrix<f64> {
    if iov_route(model, subject) {
        iov_ebe_h_matrix(model, subject, params, eta, kappas)
    } else {
        let schedule = cacheable_schedule(model, subject);
        ebe_h_matrix(
            model,
            subject,
            params,
            eta,
            None,
            &mut pk::EventPkParams::default(),
            schedule.as_ref(),
        )
    }
}

#[cfg(test)]
thread_local! {
    /// `(analytic, finite-difference)` gradient steps `find_ebe_iov`'s `agrad` has taken on
    /// this thread when the analytic inner route is in scope. The FD arm is a silent
    /// per-iterate fallback — the fit still reports the analytic route — so a test that
    /// means "the search ran on the analytic gradient" reads this (#2053 review 1).
    pub(crate) static IOV_AGRAD_ROUTE: std::cell::Cell<(usize, usize)> =
        const { std::cell::Cell::new((0, 0)) };
    /// `(analytic, exact, fd)` inner-gradient evaluations of `find_ebe` on this thread: the
    /// legacy analytic η-gradient (`analytic_eta_nll_gradient_with_schedule`, in scope only),
    /// the adjoint kernel's exact gradient (the out-of-scope arm, or the in-scope arm's
    /// per-point fallback), or central differences. Counting all three keeps "the search ran
    /// on the analytic route" distinguishable from "no step ran" (#2209).
    pub(crate) static INNER_AGRAD_ROUTE: std::cell::Cell<(usize, usize, usize)> =
        const { std::cell::Cell::new((0, 0, 0)) };
    /// The integrating step taken (`None`: the roundoff step) and the `origin` of every
    /// `ebe_gradient_fd` call on this thread, so a test can read which step and which origin
    /// each inner solve differenced with (#2868, #3145). `None` until a
    /// test arms it ([`arm_ebe_fd_calls`]), so the worker threads of the cached fit pools,
    /// which nothing arms, do not grow it across the lib test run.
    pub(crate) static EBE_FD_CALLS: RefCell<Option<Vec<EbeFdCall>>> = const { RefCell::new(None) };
}

/// One `ebe_gradient_fd` call: the integrating step it took, if it did, and its `origin`.
#[cfg(test)]
pub(crate) type EbeFdCall = (Option<f64>, Option<Vec<f64>>);

/// Start recording [`EBE_FD_CALLS`] on this thread, from empty.
#[cfg(test)]
pub(crate) fn arm_ebe_fd_calls() {
    EBE_FD_CALLS.with(|c| *c.borrow_mut() = Some(Vec::new()));
}

/// The calls recorded on this thread since [`arm_ebe_fd_calls`], disarming it.
#[cfg(test)]
pub(crate) fn take_ebe_fd_calls() -> Vec<EbeFdCall> {
    EBE_FD_CALLS.with(|c| c.borrow_mut().take()).expect("arm_ebe_fd_calls before take_ebe_fd_calls")
}

/// IOV inner optimizer: optimizes [bsv_psi, kappa_1, ..., kappa_K] jointly,
/// where bsv_psi = bsv_eta + mu (matches the non-IOV path's mu-referencing
/// shift). Kappas are zero-centered IOV draws and are not mu-shifted.
/// Forces FD gradient (no AD path for IOV in Option A).
///
/// When `mu_k` is provided the BSV block is optimised in psi-space
/// (`psi = eta_true + mu_k`) so mu-referencing benefits also apply to the BSV
/// etas when IOV is active.  The returned `EbeResult.eta` is always `eta_true`.
#[cfg(test)]
#[allow(clippy::too_many_arguments)]
fn find_ebe_iov(
    model: &CompiledModel, subject: &Subject, params: &ModelParameters, max_iter: usize, tol: f64,
    eta_init: Option<&[f64]>, mu_k: Option<&[f64]>, ebe_variance: EbeVariance, init_is_mode: bool,
) -> EbeResult {
    find_ebe_iov_seeded(
        model,
        subject,
        params,
        max_iter,
        tol,
        eta_init,
        mu_k,
        0,
        ebe_variance,
        init_is_mode,
        false,
        InnerHessianSeed::GaussNewton,
        InnerKick::Never,
        false,
    )
}

/// The IOV inner solve, its warm start seeded per `seed` (the stage's
/// [`InnerSolvePolicy::seed`]).
#[allow(clippy::too_many_arguments)]
fn find_ebe_iov_seeded(
    model: &CompiledModel, subject: &Subject, params: &ModelParameters, max_iter: usize, tol: f64,
    eta_init: Option<&[f64]>, mu_k: Option<&[f64]>, restarts: usize, ebe_variance: EbeVariance,
    init_is_mode: bool, init_is_warm: bool, seed: InnerHessianSeed, kick: InnerKick,
    settling: bool,
) -> EbeResult {
    let n_eta = model.n_eta;
    let n_kappa = model.n_kappa;

    let k_occasions = crate::stats::stacked_layout::group_count(subject);

    // #1082: under nested levels the search runs over the compact vector — one κ block
    // per group of each level — and each candidate is expanded to the per-cell κ vectors
    // the prediction reads. Without nested levels the compact vector *is* the
    // per-occasion stack, and every line below reads exactly as before.
    //
    // The subject's layout is built once here and shared by every objective and gradient
    // evaluation of the search (#2037); `None` only for a nested-level subject never given
    // its cells, whose objective is the refusal sentinel at every point.
    let layout = crate::stats::stacked_layout::StackedLayout::sens_of_cached(model, subject);
    let nested = layout.as_ref().and_then(|l| l.nested());
    let n_flat = match &nested {
        Some(n) => n.n_compact(),
        None => stacked_width(n_eta, n_kappa, k_occasions),
    };
    let to_kappas = |p: &[f64]| -> Vec<Vec<f64>> {
        match &nested {
            Some(n) => n.expand(p),
            None => (0..k_occasions).map(|k| p[kappa_range(n_eta, n_kappa, k)].to_vec()).collect(),
        }
    };

    // BSV mu shift (zeros when no mu-referencing). Kappas are not shifted.
    let mu: Vec<f64> = mu_k.map(|m| m.to_vec()).unwrap_or_else(|| vec![0.0; n_eta]);

    // A joint warm start arrives in the per-occasion layout (`η̂` then each cell's κ̂,
    // as `EbeResult` reports them); under nested levels it is compacted first. Any other
    // width is a caller that lost the layout: below, it would be silently cut to `η̂`
    // with κ restarted at 0 (#2261), so it is loud in debug on both paths.
    let joint_width = stacked_width(n_eta, n_kappa, k_occasions);
    debug_assert!(
        eta_init.is_none_or(|w| w.len() == n_eta || w.len() == joint_width),
        "subject {}: IOV warm start of width {} is neither η̂ ({n_eta}) nor η̂ and every \
         cell's κ̂ ({joint_width})",
        subject.id,
        eta_init.map_or(0, <[f64]>::len),
    );
    let nested_warm: Option<Vec<f64>> = match (&nested, eta_init) {
        (Some(n), Some(w)) if w.len() == joint_width => {
            let cells: Vec<&[f64]> =
                (0..k_occasions).map(|k| &w[kappa_range(n_eta, n_kappa, k)]).collect();
            // `compact` refuses only cells off this layout, and the guard above makes them
            // its own by construction: both counts are `iov_occasion_groups(subject)`, and
            // `kappa_level` is parallel to `kappa_names` (#2382). Loud in debug should that
            // ever drift; in release the search still starts at η̂.
            debug_assert!(
                n.n_cells() == k_occasions && n.n_kappa() == n_kappa,
                "#2382: subject {}: nested layout has {} cells of {} κ, the warm start {} of {}",
                subject.id,
                n.n_cells(),
                n.n_kappa(),
                k_occasions,
                n_kappa,
            );
            Some(nested_warm_start(n, &w[..n_eta], &cells))
        }
        (Some(_), Some(w)) => Some(w[..n_eta.min(w.len())].to_vec()),
        _ => None,
    };
    let warm = match &nested {
        Some(_) => nested_warm.as_deref(),
        None => eta_init,
    };
    let mut x = iov_initial_vector(n_eta, n_flat, &mu, warm);
    if warm.is_none() && model.frem_config.is_some() {
        // A cold start has each FREM η at its covariate row's own value; see [`cold_eta_seed`].
        let seed = cold_eta_seed(model, subject, params, n_eta);
        x.iter_mut().zip(&seed).for_each(|(x, s)| *x += s);
    }
    // A solved start is warm only when it carries κ̂ too (#2900): an all-zero η̂-only one (the
    // ODE+IOV cache's, a nested subject's) restarts κ at 0, which the multi-start still scans.
    let joint = warm.is_some_and(|w| w.len() == n_flat);
    let warm_start = is_warm_start(eta_init, init_is_mode || (init_is_warm && joint));
    #[cfg(test)]
    with_recording(|r| {
        r.starts.push(IovStart {
            pass: r.current_pass,
            subject: subject.id.clone(),
            certified: init_is_mode,
            psi: x[..n_eta].to_vec(),
            mu: mu.clone(),
            kappas: to_kappas(&x),
            ends_before: r.ends.len(),
        })
    });

    let omega_iov_ref = params.omega_iov.as_ref();
    // One buffer set per EBE solve, shared by its serial objective/line-search/FD
    // probes. Each probe rewrites every event; no parameter values are cached.
    let pk_scratch = RefCell::new(pk::EventPkParams::default());
    // Non-interaction FOCE (#1722): residual variance held at f(η = 0, κ = 0) — the
    // augmented marginal's `R⁰` — for the whole search. See `find_ebe_solve`.
    let frozen_var_preds: Option<Vec<f64>> = match ebe_variance {
        EbeVariance::Population => crate::stats::likelihood::population_variance_preds_iov(
            model,
            subject,
            &params.theta,
            n_eta,
            n_kappa,
            k_occasions,
        ),
        EbeVariance::Conditional => None,
    };
    let frozen = frozen_var_preds.as_deref();
    if crate::stats::likelihood::variance_preds_missing(model, subject, frozen) {
        let eta: Vec<f64> = x[..n_eta].iter().zip(&mu).map(|(p, m)| p - m).collect();
        let kappas = to_kappas(&x).iter().map(|k| DVector::from_column_slice(k)).collect();
        return undefined_ebe(model, subject, &eta, kappas);
    }
    let schedule_cached = cacheable_schedule_iov_cached(model, subject);
    let schedule = schedule_cached.as_ref().as_ref();

    let obj_uncached = |p: &[f64]| -> f64 {
        // Recover bsv_eta = psi - mu; kappas pass through unchanged.
        let eta_t: Vec<f64> = p[..n_eta].iter().zip(mu.iter()).map(|(pi, mi)| pi - mi).collect();
        let Some(layout) = &layout else {
            return SUBJECT_SENTINEL_NLL;
        };
        let kappas = to_kappas(p);
        individual_nll_iov_frozen_in(
            model,
            subject,
            layout,
            &params.theta,
            &eta_t,
            &kappas,
            &params.omega,
            omega_iov_ref,
            &params.sigma.values,
            // The live `block_sigma` off-diagonals (#847, #979), as `find_ebe_solve`'s
            // objective: the outer loop moves ρ, so the EBE search must see it.
            model.residual_cov_at(params),
            &mut pk_scratch.borrow_mut(),
            schedule,
            frozen,
        )
    };
    // The objective memo of `find_ebe_solve` (#3088): the native values the search scored, and
    // the values the gradient pass scored with them where those are bit-equal to the native
    // objective (`EvalRoute::value_is_native`), so the line search's `obj(x)` after a `grad(x)` is a
    // lookup instead of a second walk of the subject.
    let memo: RefCell<Vec<(Vec<u64>, f64)>> = RefCell::new(Vec::with_capacity(OBJ_MEMO));
    let memo_get = |p: &[f64]| -> Option<f64> {
        memo.borrow().iter().find_map(|(k, v)| {
            (k.len() == p.len() && k.iter().zip(p).all(|(&b, &x)| b == x.to_bits())).then_some(*v)
        })
    };
    let memo_put = |p: &[f64], v: f64| {
        let mut m = memo.borrow_mut();
        let mut key = if m.len() == OBJ_MEMO { m.remove(0).0 } else { Vec::with_capacity(p.len()) };
        key.clear();
        key.extend(p.iter().map(|x| x.to_bits()));
        m.push((key, v));
    };
    let walked = Walked::default();
    let obj = |p: &[f64]| -> f64 {
        if let Some(v) = memo_get(p) {
            return v;
        }
        let v = walked.or_walk(model, subject, p, || obj_uncached(p));
        memo_put(p, v);
        v
    };

    // IOV models are not FREM, so no inner preconditioner (identity H0). Use the exact
    // analytic stacked-η gradient when the ODE IOV provider serves this model (one
    // provider eval per inner step vs ~2·n_flat+1 predictions for FD, and exact → fewer
    // steps); per-step FD fallback if a given (θ, stacked-η) is out of provider scope.
    // Covers both the ODE (RHS-program models) and the closed-form engines — both
    // expose the exact stacked-η inner gradient through the adjoint recorder
    // (`adjoint::exact_obs_grads_in`, called by `analytic_eta_nll_gradient_iov_frozen`).
    // Mirror the non-IOV inner bails (#466 review #1/#2/#3): the IOV `Dual2`/`Dual2`
    // kernels share the same limitations, so route to the FD inner loop when the model
    // hits a common bail (escape hatch, `gradient = fd`, SDE) or the subject carries
    // survival/TTE records (whose hazard term the analytic IOV gradient omits). An η-dependent `ExpressionScale` `obs_scale` is no longer a
    // common bail (#486 made the non-IOV inner serve it analytically). For IOV it is
    // now served analytically too (#575): the IOV scope (pre-#2093 `ode_iov_supported` /
    // `iov_sens_supported`, now the adjoint's `recorder_in_scope`) admits a non-LTBS
    // `ExpressionScale` divisor, so the
    // `analytic_iov_inner` path applies the per-occasion-group post-walk quotient (the
    // recorders' per-group scale in `record_ode_iov` / `record_analytic_events`). A constant
    // `ScalarScale` divisor is now analytic under IOV on both engines (#486 parity — the
    // closed-form `closed_form_finish` divides the taped prediction by `k`; the ODE readout
    // `apply_output_transform` already divides `p/k` in-walk over the stacked dual).
    // **LTBS × IOV is analytic here too as of #486** — the closed-form event recorder applies
    // `ltbs_log_g` last over the stacked axes, so `log_transform` is no
    // longer a common bail at any κ count. (Before #2093, ODE-IOV × LTBS still routed to
    // FD, via the retired `iov_sens_supported` / `ode_iov_supported` scope, not via the
    // bail.) Without these guards a joint IOV + TTE / `gradient = fd` fit would
    // converge EBEs against an incomplete gradient.
    // The `H` Jacobian (`iov_ebe_h_matrix`) stays analytic under a residual correlation:
    // it is `∂f/∂η`, which `R` does not enter. Only the gradient of the (dense) objective
    // declines (#1082 PR5).
    let analytic_iov_inner = analytic_iov_inner_supported(model, subject, params);
    // ODE objectives carry the adaptive-solver gradient-noise floor; enable the objective-stall
    // stop only for them — including a closed-form transit/IG + IOV subject the absorption walk
    // cannot serve at this iterate, whose objective is evaluated on the ODE twin (#719/#814,
    // #1560). Evaluated per iterate and latched in the cores: κ moves the walk's per-pair
    // flip-flop domain. See `inner_stall_enabled_at_iov`.
    //
    // One decision per evaluated point ([`iov_eval_route`]), shared by the stall stop and the
    // fused-value checks, as `find_ebe_solve`'s `route_at`.
    let route_cache: RefCell<Option<(Vec<u64>, EvalRoute)>> = RefCell::new(None);
    let route_at = |p: &[f64]| -> EvalRoute {
        let mut c = route_cache.borrow_mut();
        let same =
            |k: &[u64]| k.len() == p.len() && k.iter().zip(p).all(|(&b, &x)| b == x.to_bits());
        if let Some((_, r)) = c.as_ref().filter(|(k, _)| same(k)) {
            return *r;
        }
        let mut stacked_true = p.to_vec();
        for (k, st) in stacked_true.iter_mut().take(n_eta).enumerate() {
            *st = p[k] - mu[k];
        }
        if nested.is_some() {
            // The predicate reads the per-occasion stack the prediction sees.
            stacked_true.truncate(n_eta);
            stacked_true.extend(to_kappas(p).into_iter().flatten());
        }
        let r = iov_eval_route(model, subject, &params.theta, &stacked_true);
        *c = Some((p.iter().map(|v| v.to_bits()).collect(), r));
        r
    };
    let stall_at = |p: &[f64]| route_at(p).ode;
    // Custom / time-varying residual-magnitude (#484/#576): η-independent, so
    // computed once per subject here rather than inside `agrad` (see `find_ebe`).
    let mult = model.ruv_obs_mult(subject, &params.theta);
    // The recording's row buffer, reused by every analytic gradient of this search
    // (#3088), as `find_ebe_solve`'s `obs_grad_recycle`.
    let obs_grad_recycle = RefCell::new(Vec::<crate::sens::provider::ObsGrad>::new());
    // The point whose rows it holds.
    // What the last gradient pass yielded beside its rows, at the same point.
    let extras = RefCell::new(PassExtras::default());
    let rows_at: RefCell<Option<Vec<u64>>> = RefCell::new(None);
    // One gradient closure for both the optimizer and the fallback stationarity check
    // (analytic stacked-η IOV gradient when in scope, else FD), so they agree on
    // convergence — see the matching note in `find_ebe`.
    // The recording's exact stacked gradient, at η_true (identical in psi-space).
    let opted_out = inner_analytic_opted_out(model);
    let exact = |p: &[f64]| {
        if opted_out {
            return None;
        }
        let mut stacked_true = p.to_vec();
        for (k, st) in stacked_true.iter_mut().take(n_eta).enumerate() {
            *st = p[k] - mu[k];
        }
        if nested.is_some() {
            // The recording reads the per-cell stack, and returns the gradient over the
            // compact vector `p` lives in (#1082).
            stacked_true.truncate(n_eta);
            stacked_true.extend(to_kappas(p).into_iter().flatten());
        }
        crate::sens::ode_provider::adjoint::exact_inner_gradient_in(
            model,
            subject,
            layout.as_deref(),
            params,
            &stacked_true,
            frozen,
        )
    };
    // Central differences, every FD arm below: stepped from η, not ψ (#2868).
    let integrating_step = model_integrating_fd_step(model);
    // Finite-difference gradients this solve has taken: the provenance the gradient-verified
    // ODE step reads ([`GradExact`], #3282 review). Not `analytic_iov_inner`: a subject outside
    // it (a correlated residual) still takes the kernel's exact gradient below.
    let fd_taken = std::cell::Cell::new(0usize);
    let fd = |p: &[f64]| {
        fd_taken.set(fd_taken.get() + 1);
        #[cfg(test)]
        IOV_AGRAD_ROUTE.with(|c| c.set((c.get().0, c.get().1 + 1)));
        if !has_value(&obj, p) {
            return no_gradient(n_flat);
        }
        ebe_gradient_fd(&obj, p, Some(&mu), n_flat, integrating_step.filter(|_| stall_at(p)))
    };
    // The gradient a fused trial ([`PrimeFn`]) took at the exact bits of its point.
    let primed: RefCell<Option<(Vec<u64>, Vec<f64>)>> = RefCell::new(None);
    // Whether the gradient pass scores the objective too: under a residual correlation it does not.
    let want_value = !model.residual_cov_at(params).is_dense();
    let agrad = |p: &[f64]| -> Vec<f64> {
        {
            let mut held = primed.borrow_mut();
            if held.as_ref().is_some_and(|(k, _)| {
                k.len() == p.len() && k.iter().zip(p).all(|(&b, &x)| b == x.to_bits())
            }) {
                return held.take().map(|(_, g)| g).unwrap_or_default();
            }
        }
        if !analytic_iov_inner {
            // The kernel's exact gradient where it serves the subject, a cross-row
            // (dense) IOV residual included (#1082 PR5, #2101); central differences else.
            return match exact(p) {
                Some(g) => {
                    #[cfg(test)]
                    IOV_AGRAD_ROUTE.with(|c| c.set((c.get().0 + 1, c.get().1)));
                    g
                }
                None => fd(p),
            };
        }
        let Some(layout) = &layout else {
            // An unprepared nested subject (only a direct caller reaches it: `find_ebe_solve`
            // refuses it first): its objective is the constant refusal sentinel, whose
            // gradient is exactly zero.
            return vec![0.0; n_flat];
        };
        let omega_iov = omega_iov_ref.expect("analytic_iov_inner requires omega_iov");
        *rows_at.borrow_mut() = None;
        // Recover stacked_true = [η_true (= psi − mu), κ…] from the psi-space `p`; the
        // gradient is identical in psi- and η_true-space (constant `mu` shift).
        let mut stacked_true = p.to_vec();
        for (k, st) in stacked_true.iter_mut().take(n_eta).enumerate() {
            *st = p[k] - mu[k];
        }
        if nested.is_some() {
            // The walk reads the per-cell stack the prediction sees, and returns the
            // gradient over the compact vector `p` lives in (#1082 PR3).
            stacked_true.truncate(n_eta);
            stacked_true.extend(to_kappas(p).into_iter().flatten());
        }
        let mut extras = extras.borrow_mut();
        let pass = || {
            analytic_eta_nll_value_gradient_iov_frozen(
                model,
                subject,
                layout,
                &params.theta,
                &stacked_true,
                &params.omega,
                omega_iov,
                &params.sigma.values,
                mult.as_deref(),
                frozen,
                &mut obs_grad_recycle.borrow_mut(),
                model.residual_cov_at(params),
                Some(&mut *extras),
            )
        };
        let (g, native) = route_at(p).value_is_native(pass);
        match g {
            Some(g) => {
                // The objective's value at `p` from the pass that just took its gradient, where
                // it is the native value bit for bit: the search's next `obj(p)` is
                // a memo hit instead of a second walk (#3088).
                if let Some(v) = extras.value.filter(|_| native) {
                    #[cfg(test)]
                    IOV_MEMO_FUSED_PUTS.with(|c| c.set(c.get() + 1));
                    memo_put(p, v);
                }
                #[cfg(test)]
                IOV_AGRAD_ROUTE.with(|c| c.set((c.get().0 + 1, c.get().1)));
                *rows_at.borrow_mut() = Some(p.iter().map(|v| v.to_bits()).collect());
                g
            }
            None => match exact(p) {
                Some(g) => {
                    #[cfg(test)]
                    IOV_AGRAD_ROUTE.with(|c| c.set((c.get().0 + 1, c.get().1)));
                    g
                }
                None => fd(p),
            },
        }
    };

    let mut start_nll = obj(&x);
    // A joint warm start carries the previous evaluation's κ̂ (#2261). At a far outer
    // line-search point those κ̂ can be much worse than κ = 0 — a κ̂ that absorbed an
    // occasion's misfit under the old θ amplifies it under the new one — and push the
    // start over the rejection gate below, which then walls the whole trial for a point
    // the κ = 0 start (the pre-#2261 one) solves without trouble. The wall makes the
    // outer L-BFGS backtrack to a tiny step at every iteration: on busulfan (ODE + IOV)
    // the second evaluation, at DAY1_CL = −0.9, was walled from κ̂ and finite from κ = 0,
    // and the fit took 234 evaluations; with this retry alone, 118 (#2508). So the gate is
    // asked of the κ = 0 start too before it rejects, and the search starts there when
    // only that one passes.
    if !init_is_mode
        && x[n_eta..].iter().any(|&k| k != 0.0)
        && reject_ode_iov_inner_start(model, subject.obs_times.len(), start_nll)
    {
        let mut kappa_free = x.clone();
        kappa_free[n_eta..].fill(0.0);
        let kappa_free_nll = obj(&kappa_free);
        if !reject_ode_iov_inner_start(model, subject.obs_times.len(), kappa_free_nll) {
            x = kappa_free;
            start_nll = kappa_free_nll;
        }
    }
    let has_informative_warm_start =
        eta_init.map(|warm| warm.iter().any(|v| v.abs() > 1e-8)).unwrap_or(false);
    // A certified start (`InnerSolvePolicy::init_is_mode`, the pre-flight EBEs handed to the
    // first outer evaluation since #2202) is not a stale warm start, whatever its NLL. On an
    // IOV subject it is the pre-flight's whole mode (η̂, κ̂) at these `params` (#2217), so
    // it is the mode the cold start this guard already exempts converged to. Rejecting it
    // hard-rejected every subject of an ODE+IOV fit whose
    // initial estimate sits far from the data, so the fit never moved (#2212).
    if has_informative_warm_start
        && !init_is_mode
        && reject_ode_iov_inner_start(model, subject.obs_times.len(), start_nll)
    {
        let bsv_eta: Vec<f64> = x[..n_eta].iter().zip(mu.iter()).map(|(p, m)| p - m).collect();
        let kappas_vec: Vec<DVector<f64>> =
            to_kappas(&x).iter().map(|k| DVector::from_column_slice(k)).collect();
        // Degenerate placeholder: the η/κ here are the (un-optimized) warm start and the
        // H-matrix is zero — folding them into an OFV would corrupt the FOCEI curvature
        // term. `hard_reject` makes the outer guard reject the whole trial rather than
        // average this in, so the placeholder is never compared as a real OFV (#603 #1/#2).
        return EbeResult {
            eta: DVector::from_column_slice(&bsv_eta),
            h_matrix: DMatrix::zeros(subject.obs_times.len(), n_eta),
            fd_h_redone: false,
            terminal_hessian: None,
            ipreds: None,
            converged: false,
            used_fallback: false,
            nm_polished: false,
            nll: start_nll,
            kappas: kappas_vec,
            hard_reject: true,
            screen_moved: false,
            twin_moved: false,
            kink_stall: false,
            iov_scan_moved: false,
        };
    }

    // Seed the IOV BFGS with the stacked Gauss–Newton metric at the start point (#2287,
    // #2549), as the non-IOV FOCE/FOCEI solve is seeded, instead of the identity metric that
    // left η and κ (Ω vs Ω_IOV scales) to be learned step by step: on `warfarin_iov` 54
    // gradients per solve and 124 of 753 solves falling to Nelder–Mead before, 4.6× fewer
    // instructions per fit after, at an OFV 1e-8 lower. The seed changes only the path to the
    // mode; `None` (out of the recorder's scope, or a size mismatch) keeps the unseeded solve.
    // Like the non-IOV solve's, only a genuinely warm start is seeded: from a cold start the
    // metric's full first step selects the mode's basin (`find_ebe_impl`, #1474/#1504) —
    // measured on `iov_inner_fallback_keeps_bfgs_partial_over_worse_cold_nm`, a seeded cold
    // first step lands 28.8 above the mode where the unseeded one stops 3.0 short.
    // The same gates as the BSV seed (`analytic_inner_seed_hessian`): the stage's seed policy
    // (`FERX_NO_INNER_HESSIAN_SEED`), the analytic opt-outs, no `[covariate_nn]` (whose seeded
    // steps selected worse basins, #1474), and only on the dense-BFGS route that reads it.
    let seeded = seed != InnerHessianSeed::None
        && !analytic_inner_common_bail(model)
        && !model.has_covariate_nn()
        && !matches!(inner_optimizer_mode(), crate::types::InnerOptimizer::NelderMead)
        && !inner_use_lbfgs(n_flat, serves_metric(model, subject, analytic_iov_inner, kick));
    let iov_seed = (seeded && warm_start)
        .then(|| {
            let mut st: Vec<f64> = x[..n_eta].iter().zip(mu.iter()).map(|(p, m)| p - m).collect();
            for k in to_kappas(&x) {
                st.extend_from_slice(&k);
            }
            // The positive Gauss–Newton metric `H̃` (first-order duals only), the seed the
            // non-IOV FOCE/FOCEI solve already takes (#1389, #2287).
            crate::sens::ode_provider::adjoint::exact_htilde(model, subject, params, &st)
        })
        .flatten()
        .filter(|h| h.nrows() == n_flat && h.ncols() == n_flat);
    #[cfg(test)]
    LAST_INITIAL_HESSIAN.with(|h| *h.borrow_mut() = iov_seed.clone());
    // Value/gradient fusion on the line search's full-step trial, as in `find_ebe_solve`:
    // where the gradient pass also scores the value bit-equal to the native objective, the
    // trial runs that one pass — value for the Armijo test, gradient parked in `primed` for the
    // driver's next `grad(x)` — instead of the native walk followed by the gradient pass.
    // Closed-form objectives only, as there: on an ODE objective the gradient integration costs
    // more than the value integration, and a rejected full step would pay it for nothing.
    let fuse_eligible = analytic_iov_inner
        && !opted_out
        && layout.is_some()
        && nested.is_none()
        && !stall_at(&x)
        && want_value
        && model.frem_config.is_none()
        && !model.is_sde()
        && !matches!(model.bloq_in_force(), crate::types::BloqMethod::M3)
        && subject.obs_records.is_empty()
        && subject.fremtype.iter().all(|&ft| ft == 0);
    let prime_fn = |p: &[f64]| -> Option<f64> {
        if !route_at(p).fused_native {
            return None;
        }
        let g = agrad(p);
        {
            let mut held = primed.borrow_mut();
            let key = held.get_or_insert_with(|| (Vec::new(), Vec::new()));
            key.0.clear();
            key.0.extend(p.iter().map(|v| v.to_bits()));
            key.1 = g;
        }
        // The value `agrad` just memoised (absent when its pass could not score `p`: the
        // gradient stays parked for the `grad(p)` the driver takes anyway).
        memo_get(p)
    };
    let prime: Option<&PrimeFn<'_>> = fuse_eligible.then_some(&prime_fn as &PrimeFn<'_>);
    // The stacked prior with its densities, formed when the search first asks.
    let prior: std::cell::OnceCell<(Vec<f64>, std::borrow::Cow<'_, [_]>)> =
        std::cell::OnceCell::new();
    let err_keys = model.error_spec.obs_keys(subject);
    let metric_fn = |p: &[f64], h: &mut [f64]| {
        if !rows_at.borrow().as_ref().is_some_and(|k| same_bits(k, p)) {
            return None;
        }
        let (prior_inv, densities) = prior.get_or_init(|| {
            let densities = crate::stats::eta_density::subject_groups(model, subject);
            (stacked_prior_inverse(model, subject, params, n_flat), densities)
        });
        let gauss_newton = GaussNewton {
            model,
            subject,
            params,
            mult: mult.as_deref(),
            err_keys: err_keys.as_ref(),
            frozen,
            prior_inv,
            densities,
        };
        // Only the leading η enter by value (a residual-error or a non-normal one).
        let mut eta = p.to_vec();
        eta.iter_mut().zip(&mu).for_each(|(e, m)| *e -= m);
        gauss_newton
            .metric(&eta, &obs_grad_recycle.borrow(), &extras.borrow().dense_m, h)
            .then_some(gauss_newton.prior_inv)
    };
    let metric: Option<Metric<'_, '_>> =
        serves_metric(model, subject, analytic_iov_inner, kick).then(|| Metric::of(&metric_fn));
    let primary = inner_minimize_with_prime(
        &obj,
        prime,
        &agrad,
        &mut x,
        n_flat,
        max_iter,
        tol,
        None,
        iov_seed.as_ref(),
        None,
        &stall_at,
        false,
        &|| !kink::kink_suspected(model, kink::everywhere(kick)) && fd_taken.get() == 0,
        kink::kink_escape_allowed(model, analytic_iov_inner, kink::everywhere(kick)),
        metric,
    );
    // On BFGS failure, recover exactly as the non-IOV `find_ebe` does (cold seed = prior
    // mode `bsv_psi = μ`, κ = 0): keep the lower-objective of {BFGS partial, NM restart}
    // (`argmin_inner_fallback`). This holds for ODE objectives (#555, a gradient-noise floor
    // blocks certification at a genuine mode) AND for exact objectives (#378 for the non-IOV
    // path; #1327 here): a closed-form BFGS started far from the mode routinely arrives at it
    // and stalls at a gradient norm just above `tol` (busulfan DCM+IOV subject 261: partial
    // at the mode, NLL 94.6, |g| ≈ 7e-5 > 1e-5). Until #1327 this branch then replaced that
    // partial *unconditionally* with an 11-dimensional Nelder–Mead from the cold seed, which
    // stops at NLL ≈ 5030 with κ tens of prior SDs out — so every cold-started evaluation
    // (the final inner loop, an `outer_maxiter = 0` re-evaluation) scored a handful of
    // subjects thousands of −2LL units too high, while the warm-started trajectory (whose
    // BFGS converges within `tol` from the previous mode) never saw it. The reported OFV
    // sat 9 300 above the value the optimizer had minimised. IOV + FREM is unsupported
    // (`foce_subject_nll_iov` returns a sentinel for it), so the FREM-only "take NM
    // unconditionally to re-center the proposal" arm of the non-IOV path has no twin here.
    // Nelder–Mead end points are certified on stationarity with this solve's own gradient and
    // stall predicate, never on NM's simplex spread (#1527). No `stop_precond`: the IOV BFGS
    // above stops on the raw L2 norm.
    let cert = FallbackCertifier {
        grad: &agrad,
        precond: None,
        stop_precond: None,
        stall_at: &stall_at,
        may_kink: kink::may_kink(model, subject, kick),
        n: n_flat,
        max_iter,
        tol,
    };
    // #2497: a search stuck at its mode is converged, not a fallback — the same rule as
    // the non-IOV path ([`certified_stuck_partial`]).
    let primary = if certified_stuck_partial(primary, &cert, &obj, &mut x) {
        InnerExit::Converged
    } else {
        primary
    };
    let bfgs_converged = primary.converged();
    let (nm_converged, mut used_fallback) = if !bfgs_converged {
        let partial = x.clone();
        let mut cold = vec![0.0; n_flat];
        cold[..n_eta].copy_from_slice(&mu);
        if skip_ode_iov_nm_fallback(model) {
            (false, false)
        } else {
            let (best, ok) = argmin_inner_fallback(&obj, &partial, &cold, &cert);
            x = best;
            (ok, true)
        }
    } else {
        (false, false)
    };

    // ── Runaway-EBE guard (#958), IOV twin ─────────────────────────────────
    // Same failure and same detector as the non-IOV `find_ebe` (see the comment there):
    // a noise-dominated inner gradient can march the search tens of prior SDs out and
    // then satisfy the objective-stall stop, certifying a point that is not a mode. The
    // metric is the joint prior's, so it spans both blocks of the flat vector —
    // `bsv_etaᵀΩ⁻¹bsv_eta` plus each occasion's `κᵀΩ_iov⁻¹κ`.
    //
    // Recovery differs in one respect: an ODE+IOV model deliberately declines the
    // Nelder–Mead fallback, because every simplex vertex is a full ODE + steady-state
    // solve and one bad outer line-search point would launch a very expensive search
    // ([`skip_ode_iov_nm_fallback`]). That policy stands here, so such a subject keeps
    // whatever the BFGS returned.
    // One exit for the returned point, as in the non-IOV solve: the runaway swap below
    // replaces it whole, so "converged" and "moved" never describe two different points.
    let mut ebe_exit = if bfgs_converged { primary } else { InnerExit::certified(nm_converged) };
    // ── Guarded multi-start, IOV twin (`[fit_options] inner_restarts`, #2730) ───
    // The axis scan of `find_ebe_solve`, on the flat vector `[ψ, κ_1, …, κ_K]`: a mode that
    // differs in one occasion's κ is as invisible to a single descent as one in η, and the
    // reset / TV-covariate subjects whose individual objective is multimodal are the same
    // ones here. The same gates apply: cold starts only, every coordinate on a family-1
    // subject and the flat ones otherwise, seeds from each coordinate's own prior SD, an η
    // seed moving the correlated η along Ω's column (#2788).
    //
    // Three differences. A seed is placed about the prior's centre, which for ψ is `μ`, not
    // 0. A candidate must also lie more than `SCREEN_MIN_OMEGA_DIST` from the incumbent in
    // the joint prior's metric, as a Sobol screen descent must: this solve's descents stop
    // on a stall or at a loose gradient norm, so two of them on one mode can differ by more
    // than `1e-9`, and the objective guard alone would move a unimodal subject's EBE. And
    // a family-2 subject also scans a coordinate that is well curved at the incumbent but
    // has a barrier on the way to a seed ([`section_has_barrier`]): an occasion's κ with a
    // few informative samples and a second solution on the far side of a peak in the
    // response is sharp at both modes, so the flatness probe alone never sees it.
    //
    // Cost: `2·restarts` descents per scanned coordinate, so linear in the occasions, and
    // on cold solves only; the probes are objective evaluations, `2` per seed. The Sobol
    // screen and the twin seed stay off this path.
    let mut iov_scan_moved = false;
    let primary_end = x.clone();
    if restarts > 0 && !warm_start {
        #[cfg(test)]
        EBE_MULTISTARTS_STARTED.with(|n| n.set(n.get() + 1));
        let mut axis_moved = false;
        let mut nll = obj(&x);
        let mut known = Vec::new();
        note_mode(&mut known, ebe_exit, &x, nll);
        let prior = iov_prior_diag(n_eta, n_kappa, k_occasions, nested, params);
        // An inert first-record reset does not count, as in `find_ebe_solve` (#2081, #3094).
        let scan_all = subject.has_effective_resets() || subject.has_tv_covariates();
        let sds: Vec<f64> = prior.iter().map(|p| p.var.max(0.0).sqrt()).collect();
        let mut centre = vec![0.0; n_flat];
        centre[..n_eta].copy_from_slice(&mu);
        // The BSV block's seeds follow Ω's column (#2788); `axis_seed_starts` shifts only the
        // leading `n_eta` coordinates Ω covers, so a κ seed, and the κ block of an η seed, are
        // left to their own priors.
        let bsv_omega = Some(&params.omega.matrix);
        let scan_coord: Vec<bool> = if scan_all {
            vec![true; n_flat]
        } else {
            weakly_identified_axes(&obj, &x, nll, &prior)
                .into_iter()
                .enumerate()
                .map(|(i, flat)| {
                    let only_i: Vec<bool> = (0..n_flat).map(|j| j == i).collect();
                    flat || axis_seed_starts(&x, &centre, &only_i, &sds, restarts, bsv_omega)
                        .iter()
                        .any(|seed| section_has_barrier(&obj, &x, seed))
                })
                .collect()
        };
        for mut cand in axis_seed_starts(&x, &centre, &scan_coord, &sds, restarts, bsv_omega) {
            #[cfg(test)]
            {
                IOV_AXIS_SEEDS_RUN.with(|n| n.set(n.get() + 1));
                let moved: Vec<f64> = (0..n_eta).map(|j| cand[j] - x[j]).collect();
                let maha = ebe_prior_maha(&moved, &params.omega);
                IOV_SEED_MAX_BSV_MAHA.with(|c| {
                    if !(maha <= c.get()) {
                        c.set(maha);
                    }
                });
            }
            // No kink escape on this probe (#3159 review): a restart seed already starts at a
            // sizeable step, not on the search's own mode.
            let ok = inner_minimize_with_grad(
                &obj,
                prime,
                &agrad,
                &mut cand,
                n_flat,
                max_iter,
                tol,
                None,
                None,
                None,
                &stall_at,
                false,
                false,
                metric.map(|m| m.after(&known)),
            );
            if cand.iter().all(|v| v.is_finite()) {
                let cand_nll = obj(&cand);
                note_mode(&mut known, ok, &cand, cand_nll);
                // The difference, re-centred on `μ` because the metric takes a point in ψ.
                let gap: Vec<f64> =
                    cand.iter().zip(&x).zip(&centre).map(|((c, i), m)| c - i + m).collect();
                let dist =
                    iov_prior_maha(&gap, &mu, n_eta, n_kappa, k_occasions, nested, params).sqrt();
                if cand_nll + MODE_SLACK < nll && dist > SCREEN_MIN_OMEGA_DIST {
                    nll = cand_nll;
                    x = cand;
                    ebe_exit = ok;
                    used_fallback = false;
                    axis_moved = true;
                    #[cfg(test)]
                    AXIS_SWAPS.with(|n| n.set(n.get() + 1));
                }
            }
        }
        MULTISTART_PROFILE.record(false, false, axis_moved);
        // Only a move of the κ block is a κ mode the outer cache must hold (#3386): a scan
        // that found a deeper η mode alone leaves κ to a descent from 0, as before #3176.
        iov_scan_moved = axis_moved
            && kappa_block_moved(
                &primary_end,
                &x,
                &mu,
                n_eta,
                n_kappa,
                k_occasions,
                nested,
                params,
            );
    }

    // Kick restarts around the incumbent (#3159), on the flat `[ψ, κ_1, …, κ_K]`. Each probe is
    // capped and cheap; the walk's end point is re-descended to the search's own tolerance
    // before it is compared and adopted (`kink::kick_restarts`'s `finish`, #3159 review).
    if kink::kicks_allowed(model, analytic_iov_inner, kick, settling) {
        #[cfg(test)]
        with_recording(|r| r.kicked.push(subject.id.clone()));
        let nll = obj(&x);
        let sds: Vec<f64> = iov_prior_diag(n_eta, n_kappa, k_occasions, nested, params)
            .iter()
            .map(|p| p.var.max(0.0).sqrt())
            .collect();
        let probe = |cand: &mut Vec<f64>| {
            inner_minimize_with_grad(
                &obj,
                prime,
                &agrad,
                cand,
                n_flat,
                max_iter.min(kink::KICK_MAX_ITER),
                tol,
                None,
                None,
                None,
                &stall_at,
                false,
                false,
                metric,
            );
        };
        let finish = |cand: &mut Vec<f64>| {
            inner_minimize_with_grad(
                &obj,
                prime,
                &agrad,
                cand,
                n_flat,
                max_iter,
                tol,
                None,
                None,
                None,
                &stall_at,
                false,
                analytic_iov_inner,
                metric,
            )
        };
        if let Some((cand, _, ok)) = kink::kick_restarts(&x, nll, &sds, &obj, probe, finish) {
            x = cand;
            ebe_exit = ok;
            used_fallback = false;
        }
    }

    cert.certify_adopted(&obj, &primary_end, &mut x, &mut ebe_exit);

    let runaway_limit = RUNAWAY_EBE_MAHA_PER_ETA * n_flat as f64;
    if !skip_ode_iov_nm_fallback(model)
        && iov_prior_maha(&x, &mu, n_eta, n_kappa, k_occasions, nested, params) > runaway_limit
    {
        let mut seed = vec![0.0; n_flat];
        seed[..n_eta].copy_from_slice(&mu);
        // Certified on stationarity, polish held inside the runaway limit (#1527).
        let (cold, cold_ok) = cert.nelder_mead_recover(&obj, seed, &|p| {
            iov_prior_maha(p, &mu, n_eta, n_kappa, k_occasions, nested, params) <= runaway_limit
        });
        if cold.iter().all(|v| v.is_finite()) && obj(&cold) < obj(&x) {
            x = cold;
            ebe_exit = InnerExit::certified(cold_ok);
            used_fallback = true;
        }
    }

    let nll = obj(&x);
    // Recover bsv_eta = psi - mu (mean-zero, NONMEM-compatible output).
    let bsv_eta: Vec<f64> = x[..n_eta].iter().zip(mu.iter()).map(|(p, m)| p - m).collect();
    let kappas_vec: Vec<DVector<f64>> =
        to_kappas(&x).iter().map(|k| DVector::from_column_slice(k)).collect();

    let redone_before = fd_h_redone_on_this_thread();
    let h_matrix = iov_ebe_h_matrix(model, subject, params, &bsv_eta, &kappas_vec);
    let fd_h_redone = fd_h_redone_on_this_thread() > redone_before;
    // The forward the Jacobian just took at the mode, for the outer gradient's reverse at the
    // same stacked point (as the non-IOV solve keeps its own).
    if analytic_iov_inner {
        let mut stacked = bsv_eta.clone();
        for k in &kappas_vec {
            stacked.extend(k.iter().copied());
        }
        crate::sens::ode_provider::adjoint::keep_forward(model, subject, &params.theta, &stacked);
    }

    EbeResult {
        eta: DVector::from_column_slice(&bsv_eta),
        h_matrix,
        fd_h_redone,
        terminal_hessian: None,
        ipreds: None,
        converged: ebe_exit.converged() && nll.is_finite(),
        used_fallback,
        nm_polished: ebe_exit == InnerExit::NmMoved,
        nll,
        kappas: kappas_vec,
        hard_reject: false,
        screen_moved: false,
        twin_moved: false,
        kink_stall: ebe_exit == InnerExit::KinkStall,
        iov_scan_moved,
    }
}

/// The EBE reported for a subject the IOV marginal refuses when its search is skipped
/// ([`InnerSolvePolicy::skip_refused`]): the prior mode, η̂ = κ̂ = 0, with a zero `H` and the
/// refusal objective. Nothing was searched, so no gradient of either kind ran.
fn refused_iov_ebe(model: &CompiledModel, subject: &Subject) -> EbeResult {
    let k_occasions = crate::stats::stacked_layout::group_count(subject);
    EbeResult {
        eta: DVector::zeros(model.n_eta),
        h_matrix: DMatrix::zeros(subject.obs_times.len(), model.n_eta),
        fd_h_redone: false,
        terminal_hessian: None,
        ipreds: None,
        converged: true,
        used_fallback: false,
        nm_polished: false,
        nll: crate::stats::likelihood::IOV_FREM_REFUSAL_NLL,
        kappas: (0..k_occasions).map(|_| DVector::zeros(model.n_kappa)).collect(),
        hard_reject: false,
        screen_moved: false,
        twin_moved: false,
        kink_stall: false,
        iov_scan_moved: false,
    }
}

/// Is the IOV solve's η-gradient (and its H) analytic for this subject? The guards are
/// explained where `find_ebe_iov` reads this.
pub(crate) fn analytic_iov_inner_supported(
    model: &CompiledModel, subject: &Subject, params: &ModelParameters,
) -> bool {
    iov_inner_rule(model, subject, params.omega_iov.is_some())
}

/// The one rule behind both the search ([`analytic_iov_inner_supported`]) and the route report
/// ([`iov_inner_subject_route`]): whether an IOV subject's inner solve is analytic.
fn iov_inner_rule(model: &CompiledModel, subject: &Subject, has_omega_iov: bool) -> bool {
    // The inner recorder's scope, as the non-IOV inner (`analytic_inner_grad_supported`):
    // `model_in_scope` is the *outer* adjoint's, which refuses every non-Gaussian model —
    // a TTE + IOV model would then report an analytic label and run FD. A subject with no
    // Gaussian rows needs no recorder at all.
    (crate::sens::ode_provider::adjoint::recorder_in_scope(model) || subject.obs_times.is_empty())
        && has_omega_iov
        && !analytic_inner_common_bail(model)
        && non_gaussian_eta_grad_served(model, subject)
}

/// The `H` matrix an IOV EBE solve reports at `(bsv_eta, kappas)`: BSV columns only
/// (`∂f/∂η_bsv` with κ fixed at the EBE) — the BSV block of the exact stacked
/// η-Jacobian from the adjoint's recording, else the FD Jacobian. Like
/// [`ebe_h_matrix`], a function of the EBE alone (#2026).
fn iov_ebe_h_matrix(
    model: &CompiledModel, subject: &Subject, params: &ModelParameters, bsv_eta: &[f64],
    kappas: &[DVector<f64>],
) -> DMatrix<f64> {
    let n_eta = model.n_eta;
    let mut stacked_hat = bsv_eta.to_vec();
    for k in kappas {
        stacked_hat.extend(k.iter().copied());
    }
    let n_obs = subject.obs_times.len();
    match (!inner_analytic_opted_out(model))
        .then(|| {
            crate::sens::ode_provider::adjoint::exact_eta_jacobian(
                model,
                subject,
                &params.theta,
                &params.sigma.values,
                &stacked_hat,
            )
        })
        .flatten()
        .filter(|j| j.nrows() == n_obs && j.ncols() >= n_eta)
    {
        Some(j) => {
            let mut h = j.columns(0, n_eta).into_owned();
            // FREM covariate pseudo-obs rows carry the exact {0,1} Jacobian (#466 review #9).
            overwrite_frem_pseudo_obs_rows(&mut h, model, subject, n_eta);
            h
        }
        None => {
            let kappas_slices: Vec<Vec<f64>> =
                kappas.iter().map(|k| k.as_slice().to_vec()).collect();
            compute_jacobian_fd_iov(model, subject, &params.theta, bsv_eta, &kappas_slices)
        }
    }
}

/// The compact start of a nested-level joint warm start `(η̂, per-cell κ̂)`: compacted, or
/// `η̂` alone when `NestedLayout::compact` refuses `cells` — κ then restarts at 0, as for a
/// width-only warm start, but the search keeps η̂ rather than starting cold (#2382).
fn nested_warm_start(
    n: &crate::stats::nested_levels::NestedLayout, eta_hat: &[f64], cells: &[&[f64]],
) -> Vec<f64> {
    n.compact(eta_hat, cells).unwrap_or_else(|| eta_hat.to_vec())
}

/// Build the IOV optimizer seed in `[psi_bsv, kappa_1, ..., kappa_K]` order.
/// A legacy BSV-only warm start leaves kappas at their prior mode. A full joint
/// warm start preserves fitted kappas, which is required when covariance-score
/// finite differences reconverge the subject at nearby population parameters.
fn iov_initial_vector(n_eta: usize, n_flat: usize, mu: &[f64], warm: Option<&[f64]>) -> Vec<f64> {
    let mut x = vec![0.0; n_flat];
    x[..n_eta].copy_from_slice(mu);
    if let Some(warm) = warm {
        for i in 0..n_eta.min(warm.len()) {
            x[i] = warm[i] + mu[i];
        }
        if warm.len() == n_flat {
            x[n_eta..].copy_from_slice(&warm[n_eta..]);
        }
    }
    x
}

/// Jacobian d(pred)/d(bsv_eta) with kappas fixed. Returns an n_obs × n_eta
/// matrix.
///
/// Uses the continuous, per-occasion-aware prediction (`pk::predict_iov`), so a
/// BSV-eta perturbation flows through the whole timeline (it shifts every
/// occasion's clearance) and the column is dense across rows — consistent with
/// the NLL value in `individual_nll_iov`, which uses the same prediction. The
/// occasion list is recovered inside `predict_iov`, so `occ_groups` is no longer
/// needed here. See issue #104.
fn compute_jacobian_fd_iov(
    model: &CompiledModel, subject: &Subject, theta: &[f64], eta: &[f64], kappas: &[Vec<f64>],
) -> DMatrix<f64> {
    let n_obs = subject.obs_times.len();
    let n_eta = eta.len();

    let mut h = with_fd_jacobian_integration(model, n_obs, n_eta, |eps| {
        let mut h = DMatrix::zeros(n_obs, n_eta);
        let mut eta_pert = eta.to_vec();

        for col in 0..n_eta {
            let h_step = eps * (1.0 + eta[col].abs());
            eta_pert[col] = eta[col] + h_step;
            let preds_plus = pk::predict_iov(model, subject, theta, &eta_pert, kappas);
            eta_pert[col] = eta[col] - h_step;
            let preds_minus = pk::predict_iov(model, subject, theta, &eta_pert, kappas);
            eta_pert[col] = eta[col];

            let inv = 1.0 / (2.0 * h_step);
            for j in 0..n_obs {
                h[(j, col)] = (preds_plus[j] - preds_minus[j]) * inv;
            }
        }
        h
    });

    // Overwrite FREM pseudo-observation rows with exact analytical Jacobian.
    overwrite_frem_pseudo_obs_rows(&mut h, model, subject, n_eta);

    h
}

/// Overwrite FREM covariate pseudo-observation rows of an `n_obs × n_eta` BSV H-matrix
/// with their exact `{0, 1}` Jacobian (`∂(pseudo-obs)/∂η_k = δ_{k, eta_idx}`). Applied to
/// both the FD and the analytic IOV H-matrix so the analytic branch does not silently drop
/// the correction the FD path performs (#466 review #9). No-op when the model isn't FREM
/// or the subject carries no pseudo-obs rows.
pub(crate) fn overwrite_frem_pseudo_obs_rows(
    h: &mut DMatrix<f64>, model: &CompiledModel, subject: &Subject, n_eta: usize,
) {
    let Some(ref fc) = model.frem_config else {
        return;
    };
    if subject.fremtype.is_empty() {
        return;
    }
    for (i, &ft) in subject.fremtype.iter().enumerate() {
        if ft > 0 {
            if let Some(&(_theta_idx, eta_idx)) = fc.fremtype_to_indices.get(&ft) {
                for j in 0..n_eta {
                    h[(i, j)] = if j == eta_idx { 1.0 } else { 0.0 };
                }
            }
        }
    }
}

/// BFGS minimization with backtracking line search.
/// Uses analytical-style gradient via forward FD with small step.
/// L-BFGS two-loop recursion: the search direction `d = −H·g` from the bounded
/// `(s, y, ρ)` history, with implicit initial Hessian `H₀ = γI`,
/// `γ = sᵀy / yᵀy` of the most recent pair (Nocedal & Wright, Alg. 7.4). With an
/// empty history this returns `−H₀·g` (steepest descent) unscaled; `lbfgs_core` bounds it as
/// dense BFGS bounds its first step ([`h0_step_scale`] on the identity,
/// [`cap_curvature_free_step`] under a preconditioner), so the two starts match. A diagonal `precond` (FREM, issue #406) replaces the
/// scalar `γ` initial Hessian with `H₀ = diag(precond)`, so the central scaling
/// step is per-dimension instead of a single ill-scaled `γ`.
fn lbfgs_direction(
    g: &[f64], s_hist: &[Vec<f64>], y_hist: &[Vec<f64>], rho_hist: &[f64], n: usize,
    precond: Option<&[f64]>,
) -> Vec<f64> {
    let dotp = |a: &[f64], b: &[f64]| -> f64 { a.iter().zip(b).map(|(x, y)| x * y).sum() };
    let m = s_hist.len();
    let mut q = g.to_vec();
    let mut alpha = vec![0.0; m];
    for i in (0..m).rev() {
        let a = rho_hist[i] * dotp(&s_hist[i], &q);
        alpha[i] = a;
        for j in 0..n {
            q[j] -= a * y_hist[i][j];
        }
    }
    let gamma = if m > 0 {
        let sy = dotp(&s_hist[m - 1], &y_hist[m - 1]);
        let yy = dotp(&y_hist[m - 1], &y_hist[m - 1]);
        if yy > 1e-12 {
            sy / yy
        } else {
            1.0
        }
    } else {
        1.0
    };
    // Central H₀·q: a diagonal preconditioner (`H₀ = diag(precond)`) when supplied,
    // else the scalar `γI` of standard L-BFGS.
    let mut z: Vec<f64> = match precond {
        Some(p) => q.iter().zip(p).map(|(qi, pi)| pi * qi).collect(),
        None => q.iter().map(|qi| gamma * qi).collect(),
    };
    for i in 0..m {
        let b = rho_hist[i] * dotp(&y_hist[i], &z);
        for j in 0..n {
            z[j] += (alpha[i] - b) * s_hist[i][j];
        }
    }
    z.iter().map(|zi| -zi).collect()
}

/// Number of curvature pairs retained by the L-BFGS history.
const LBFGS_MEMORY: usize = 8;

/// Inner-problem dimension at/above which L-BFGS replaces dense BFGS in a search without a
/// structured metric (`inner_use_lbfgs`). Below it,
/// the dense `n×n` inverse-Hessian Newton-converges in a few steps and is faster
/// (benchmarked: dense wins for `n ≲ 8`, L-BFGS wins 2× at n=64, 17× at n=256 —
/// see `inner_solver_scaling_bench`). The threshold sits well above the typical
/// PK `n_eta` (≤ ~8) and modest IOV, so only genuinely high-dimensional inner
/// problems (large IOV: `n_eta + K·n_kappa`) take the L-BFGS path. Only consulted
/// in [`InnerOptimizer::Auto`]; an explicit `inner_optimizer` pins the solver.
pub const INNER_LBFGS_MIN_DIM: usize = 32;

// Where the settings live: one thread-local, and the pool that carries it — the same shape,
// for the same reasons, as the ODE solver override (`ode::solver::LOCAL_OVERRIDE`). They were
// process globals until #426, written by every `fit()` and never restored, so a fit in one
// thread could switch the inner solver of a fit, SIR or covariance step running in another,
// mid-run. The per-subject solves fan out over rayon, so arming the calling thread is not
// enough: a call with non-default settings runs on a pool whose workers were started with the
// same value installed (`pool::FitScope`), and a worker of the shared pool installs
// nothing and reads the default.
thread_local! {
    /// `None` outside any fit-scoped call (and on every worker of the shared pool), which
    /// reads as [`InnerSettings::default`].
    static LOCAL_INNER: std::cell::Cell<Option<InnerSettings>> =
        const { std::cell::Cell::new(None) };
}

/// The inner settings in force on this thread.
pub(crate) fn current_inner_settings() -> InnerSettings {
    LOCAL_INNER.get().unwrap_or_default()
}

fn inner_optimizer_mode() -> crate::types::InnerOptimizer {
    current_inner_settings().mode
}

fn ebe_warm_start_enabled() -> bool {
    current_inner_settings().warm
}

/// Install `s` for a pool worker's whole lifetime (its `start_handler`).
pub(crate) fn install_worker_inner_settings(s: InnerSettings) {
    LOCAL_INNER.set(Some(s));
}

/// Arms the inner settings on this thread until the guard drops, restoring whatever was in
/// force before — on every exit path, a panic included. Arming reaches this thread only; work
/// that fans out over rayon goes through `pool::with_fit_scope` or
/// `pool::install_on_fit_pool`, which also put it on a pool carrying the same value.
#[must_use = "the inner settings are disarmed as soon as this guard drops"]
pub(crate) struct InnerSettingsGuard {
    prev: Option<InnerSettings>,
}

/// See [`InnerSettingsGuard`]. A default `s` arms `Some(default)`, so a nested call that
/// expressed no opinion reads the default, not the enclosing call's settings.
pub(crate) fn arm_inner_settings(s: InnerSettings) -> InnerSettingsGuard {
    InnerSettingsGuard { prev: LOCAL_INNER.replace(Some(s)) }
}

impl Drop for InnerSettingsGuard {
    fn drop(&mut self) {
        LOCAL_INNER.set(self.prev);
    }
}

/// `FERX_PROFILE=1` attribution counters for the inner loop: how many EBE solves
/// run, and per inner gradient step whether the exact analytic gradient served it
/// or it fell back to the `~2·n_eta+1`-prediction FD gradient. A high fallback
/// rate is the prime suspect when inner value-eval (prediction) counts balloon.
/// Guarded cold-start multi-starts that ran, and how many of them moved the incumbent
/// through the twin seed, the screen or the per-coordinate scan (a solve can count under
/// several), process-wide (#2601). They count unconditionally — four relaxed atomic adds
/// per multi-start, against its dozens of descents — and [`profile_report`] prints them
/// under `FERX_PROFILE=1`. Crate-private: not part of the public API.
pub(crate) static MULTISTART_PROFILE: MultistartProfile = MultistartProfile {
    run: std::sync::atomic::AtomicU64::new(0),
    twin_moved: std::sync::atomic::AtomicU64::new(0),
    screen_moved: std::sync::atomic::AtomicU64::new(0),
    axis_moved: std::sync::atomic::AtomicU64::new(0),
};

/// The counters behind [`MULTISTART_PROFILE`].
pub(crate) struct MultistartProfile {
    pub(crate) run: std::sync::atomic::AtomicU64,
    pub(crate) twin_moved: std::sync::atomic::AtomicU64,
    pub(crate) screen_moved: std::sync::atomic::AtomicU64,
    pub(crate) axis_moved: std::sync::atomic::AtomicU64,
}

impl MultistartProfile {
    /// Record one multi-start and which of its searches moved the incumbent.
    fn record(&self, twin: bool, screen: bool, axis: bool) {
        use std::sync::atomic::Ordering::Relaxed;
        self.run.fetch_add(1, Relaxed);
        self.twin_moved.fetch_add(u64::from(twin), Relaxed);
        self.screen_moved.fetch_add(u64::from(screen), Relaxed);
        self.axis_moved.fetch_add(u64::from(axis), Relaxed);
        #[cfg(test)]
        MULTISTART_MOVES.with(|m| {
            let [twin_n, screen_n, axis_n] = m.get();
            m.set([
                twin_n + usize::from(twin),
                screen_n + usize::from(screen),
                axis_n + usize::from(axis),
            ]);
        });
    }

    /// The `FERX_PROFILE` report line, or `None` before any multi-start has run.
    pub(crate) fn report_line(&self) -> Option<String> {
        use std::sync::atomic::Ordering::Relaxed;
        let run = self.run.load(Relaxed);
        (run > 0).then(|| {
            format!(
                "[profile] inner multi-start: {} run; moved the EBE by twin seed {}, screen {}, \
                 axis scan {}",
                run,
                self.twin_moved.load(Relaxed),
                self.screen_moved.load(Relaxed),
                self.axis_moved.load(Relaxed),
            )
        })
    }
}

pub static PROFILE_INNER_SOLVES: std::sync::atomic::AtomicU64 =
    std::sync::atomic::AtomicU64::new(0);
pub static PROFILE_INNER_ANALYTIC_GRAD: std::sync::atomic::AtomicU64 =
    std::sync::atomic::AtomicU64::new(0);
pub static PROFILE_INNER_FD_FALLBACK: std::sync::atomic::AtomicU64 =
    std::sync::atomic::AtomicU64::new(0);

fn inner_profile_enabled() -> bool {
    static E: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *E.get_or_init(|| std::env::var("FERX_PROFILE").map(|v| v == "1").unwrap_or(false))
}

/// Print the accumulated inner-loop attribution profile (no-op unless `FERX_PROFILE=1`).
pub fn profile_report() {
    write_profile_report(inner_profile_enabled(), &mut std::io::stderr().lock());
}

/// Write the [`profile_report`] lines to `out` when `enabled`; nothing otherwise.
fn write_profile_report(enabled: bool, out: &mut impl std::io::Write) {
    if !enabled {
        return;
    }
    for line in profile_report_lines() {
        // A diagnostic on stderr: a failed write has nowhere better to go.
        let _ = writeln!(out, "{line}");
    }
}

/// The lines [`profile_report`] prints: the inner-solve gradient attribution and the guarded
/// multi-start's counts (#2601), each only once something was counted.
fn profile_report_lines() -> Vec<String> {
    use std::sync::atomic::Ordering::Relaxed;
    let mut lines = Vec::new();
    let solves = PROFILE_INNER_SOLVES.load(Relaxed);
    let ana = PROFILE_INNER_ANALYTIC_GRAD.load(Relaxed);
    let fd = PROFILE_INNER_FD_FALLBACK.load(Relaxed);
    if solves > 0 {
        let tot = (ana + fd).max(1);
        lines.push(format!(
            "[profile] inner: {} EBE solves; {} analytic-grad steps, {} FD-fallback steps ({:.2}% fallback)",
            solves,
            ana,
            fd,
            100.0 * fd as f64 / tot as f64
        ));
    }
    lines.extend(MULTISTART_PROFILE.report_line());
    lines
}

/// The model-level inner-gradient bails that are independent of which analytic inner
/// provider (non-IOV analytical, non-IOV ODE `Dual2`, or IOV) will serve the model.
/// Returns `true` when the model must use the **FD** inner gradient regardless: the
/// escape hatch / A-B toggle, an explicit `gradient = fd`, SDE diffusion, or
/// IIV on residual error (`iiv_on_ruv`, whose `exp(2·η_ruv)` variance scaling none of
/// the `Dual2`/`Dual2` kernels carry).
/// Every analytic inner path consults this so none of them can run on a model that one
/// of these reasons routes to FD — including the IOV inner loop, which previously dropped
/// these exclusions (#466 review #1/#3).
///
/// LTBS is **no longer** a blanket common bail. The adjoint recorder applies the `g = ln(f)`
/// transform on the tape (`subject_eta_grad` → `adjoint::exact_obs_grads`; closed form in
/// `closed_form_finish`, ODE in `apply_output_transform`), so it serves plain LTBS
/// analytically; the covariance step reconverges those EBEs at the tighter `cov_inner_tol`
/// ([`FitOptions::effective_cov_inner_tol`]) so the `ln`-amplified EBE noise no longer corrupts
/// the SEs. LTBS + η-dependent `ExpressionScale` is served analytically on the inner too now
/// on the closed form (the η-quotient then the `ln f`, `closed_form_finish`; validated before
/// #2093 by the retired `ltbs_plus_expression_scale_inner_matches_outer`), as is LTBS + TV-cov
/// (the event-driven walk applies the same transform last). **LTBS × IOV** is analytic on the inner
/// too as of #486: the closed-form event recorder (`record_analytic_events`) applies `ltbs_log_g`
/// last, after the per-occasion scale quotient — the transform is a per-observation scalar quotient
/// (`∂g/∂x = (∂f/∂x)/f`) identical on every stacked axis, so the κ columns need nothing the η_bsv
/// columns do not. So `log_transform` is no longer a common bail at any κ count, and the
/// closed-form inner and outer IOV loops now differentiate the same `ln(f/s)`.
///
/// An eta-dependent `ExpressionScale` obs_scale is **not** a common bail: the adjoint recorder
/// (`subject_eta_grad` → `adjoint::exact_obs_grads`) applies the quotient on the tape —
/// `closed_form_finish` on the closed form, `apply_expression_scale` on the ODE static walk *and*
/// the TV-cov event-driven walk (#534/#486; each observation at its own record's parameters
/// since #3248), so both run analytically. The **IOV** inner
/// path serves it too (#486): both the closed-form (`record_analytic_events`) and the ODE
/// (`record_ode_iov`) IOV recorders, reached through `adjoint::exact_obs_grads_in`, apply a
/// per-observation post-walk quotient under that occasion's κ, so the IOV scope (pre-#2093 `iov_analytical_supported` /
/// `ode_iov_supported`, now the adjoint's `recorder_in_scope`) admits `ExpressionScale` and the
/// inner and outer loops stay matched. Since #2093 the **ODE** inner path consults this common
/// bail too (via [`analytic_inner_grad_supported_model`]); its per-subject scope is the
/// recorder's own (`static_walk_subject_supported` / `event_walk_subject_supported`, which
/// admit exactly the static-walk and event-walk `ExpressionScale` that `record_ode` applies).
/// Whether the user switched the inner loop off analytic derivatives: `gradient = fd` or
/// `FERX_NO_ANALYTIC_INNER=1`. Every exact route of the inner loop (the adjoint kernel's
/// inner gradient, its η-Jacobian for `H`) honours it, so the search runs on the finite
/// differences the gradient report says it does (#2093 review).
pub(crate) fn inner_analytic_opted_out(model: &CompiledModel) -> bool {
    no_analytic_inner_forced() || GradientMethod::forced_fd(model)
}

/// The η-gradient (1×, BSV η) of the subject's non-Gaussian data terms — TTE, binary and
/// CTMM, each exact — summed. `None` when any term the subject carries declines (the caller
/// then keeps FD for the point). Zero without the `survival` feature (no such records).
fn non_gaussian_eta_grad(
    model: &CompiledModel, subject: &Subject, theta: &[f64], eta: &[f64],
) -> Option<Vec<f64>> {
    #[cfg_attr(not(feature = "survival"), allow(unused_mut))]
    let mut g = vec![0.0_f64; eta.len()];
    #[cfg(feature = "survival")]
    {
        let mut add = |part: Vec<f64>| {
            for (acc, gi) in g.iter_mut().zip(&part) {
                *acc += gi;
            }
        };
        if subject.obs_records.iter().any(|r| matches!(r, crate::types::ObsRecord::Event { .. })) {
            add(crate::survival::tte_subject_eta_grad(model, subject, theta, eta)?.1);
        }
        if model.has_discrete() {
            add(crate::categorical::discrete_subject_eta_grad(model, subject, theta, eta)?.1);
        }
        #[cfg(feature = "markov")]
        if model.has_ctmm() {
            add(crate::markov::endpoint::ctmm_subject_eta_grad(model, subject, theta, eta)?.1);
        }
    }
    #[cfg(not(feature = "survival"))]
    let _ = (model, subject, theta);
    Some(g)
}

/// Whether the exact analytic η-gradient of the individual NLL
/// ([`analytic_eta_nll_gradient`]) applies to this model/subject: the model must
/// be in scope ([`analytic_inner_grad_supported_model`]) and the *subject* must
/// not carry features the light inner provider can't serve. Survival obs records
/// decline; time-varying covariates / oral infusion are served by the adjoint recorder's
/// event-driven walks (#447; `record_analytic_events` / `record_ode`).
fn analytic_inner_grad_supported(model: &CompiledModel, subject: &Subject) -> bool {
    // Survival/TTE observation records carry a likelihood term that neither inner
    // provider models — the analytical path declines below, and the recorder's walks
    // (`adjoint::exact_obs_grads`) iterate only `subject.obs_times`, so they would silently
    // omit the survival term. Guard both routes up front.
    //
    // CTMM is the exception since #759: its transition likelihood *does* have an exact
    // η-gradient now (`Q` rebuilt over `Dual2` for `∂Q/∂η`, chained through the Van Loan
    // Fréchet derivative of `expm`), and `analytic_eta_nll_gradient_with_schedule` adds it
    // to the Gaussian block; binary records likewise since #2024 (the closed-form Bernoulli
    // score over a dual-evaluable linear predictor). `non_gaussian_records_fully_analytic`
    // is deliberately strict — it demands that *every* record on the subject be one a
    // program can serve, so a subject that also carries a record whose term is FD-only (a
    // TTE endpoint without an exact channel, an endpoint without a program) still declines
    // the whole gradient rather than silently omitting it.
    if !non_gaussian_eta_grad_served(model, subject) {
        return false;
    }
    // No Gaussian observations ⇒ no Gaussian data term, hence nothing for the PK provider
    // to serve: an **endpoint-only** fit (a `[markov_model]` with no `[structural_model]`,
    // which the parser admits) has no PK model at all, and `recorder_in_scope` below
    // would reject it on that basis alone. Its inner gradient is the prior plus the
    // non-Gaussian term, both of which we have exactly, so only the global escape hatches
    // apply. (`analytic_eta_nll_gradient_with_schedule` mirrors this by skipping the
    // provider for such a subject.)
    //
    // **Ordering is load-bearing:** this branch is only sound *after* the guard above. A
    // CTMM subject always carries `DiscreteState` records, so an endpoint-only CTMM whose
    // generator has no dual-evaluable program (an opaque Rust closure) is already rejected there — it can never fall through to here and claim
    // an analytic route the gradient cannot supply. Reaching this line therefore means the
    // subject's non-Gaussian term is either absent or exactly served, and the only thing
    // left is the prior. (Pinned by `program_less_endpoint_only_ctmm_stays_fd`.)
    if subject.obs_times.is_empty() {
        return !analytic_inner_common_bail(model);
    }
    // The unified recorder (`adjoint::exact_obs_grads`) serves every engine in its scope; a
    // subject it declines falls back per point.
    crate::sens::ode_provider::adjoint::recorder_in_scope(model)
        && !analytic_inner_common_bail(model)
}

/// Exact η-gradient of the individual NLL `½(η'Ω⁻¹η + ln|Ω| + Σ_j[ε_j²/v_j + ln v_j])`
/// from the adjoint's unified recorder (`exact_obs_grads_into`) — the closed-form analog
/// of the sensitivity-equation gradient (Almquist, Leander & Jirstrand 2015). Replaces
/// the FD gradient's `~2·n_eta+1` predictions per inner step with one recorder
/// evaluation. `None` when the recorder can't serve this `(θ, η)` (degenerate
/// params / out of scope), so the caller falls back to FD for that point.
///
/// Per observation `j`, with `f = f_j(η)`, `ε = y_j − f`, `v = R(f)` the residual
/// variance and `R'(f)` its `f`-derivative:
/// ```text
///   ∂nll/∂η_k = Σ_j ∂f_j/∂η_k · ( −ε/v + ½·R'(f)·(1/v − ε²/v²) ) + (Ω⁻¹η)_k
/// ```
/// On an M3-censored row (`CENS=1`, with `y` carrying the LLOQ) the data term is
/// `−logΦ(z)`, `z = (y−f)/√v`, so its per-row coefficient becomes
/// `h·( 1/√v + (y−f)·R'(f)/(2·v^{3/2}) )` with `h = φ(z)/Φ(z)` the inverse Mills
/// ratio — matching the censored branch of [`individual_nll`].
/// `∂/∂f` of the M3 censored per-observation data term `−logΦ(z)`,
/// `z = (y−f)/√v`, where `y` carries the LLOQ, `v = R(f)` is the residual
/// variance and `dv_df = R'(f)`. Multiplying by `∂f/∂η_k` yields the censored
/// row's contribution to `∂nll/∂η_k`. `h = φ(z)/Φ(z)` is the inverse Mills ratio,
/// evaluated through logs so it stays finite in the far tail (`Φ(z)→0` when the
/// prediction sits well above the LLOQ).
/// `∂/∂f` of the (uncensored) Gaussian per-observation data term `½ log v + ½ ε²/v`
/// (`ε = y − f`, `v` the residual variance, `dv_df = ∂v/∂f`). Multiplying by `∂f/∂η`
/// gives that observation's contribution to the conditional-NLL η-gradient. Shared by the
/// non-IOV ([`analytic_eta_nll_gradient_with_schedule`]) and IOV
/// ([`analytic_eta_nll_gradient_iov`]) inner gradients so the two cannot silently diverge
/// (#466 review #10).
#[inline]
fn obs_gaussian_dterm_coef(y: f64, f: f64, v: f64, dv_df: f64) -> f64 {
    let eps = y - f;
    -eps / v + 0.5 * dv_df * (1.0 / v - eps * eps / (v * v))
}

/// Residual-eta (`iiv_on_ruv`) data-gradient term for a *quantified* observation:
/// `∂(½ε²/v + ½ln v)/∂η_ruv = 1 − ε²/v` (the `∂v/∂η_ruv = 2v` factor cancels the ½),
/// with `v` the `exp(2·η_ruv)`-scaled residual variance. Single source for the
/// production non-IOV and IOV inner gradients so they cannot drift (#474 review). The
/// M3-censored row uses `h·z` instead — see the call sites.
#[inline]
pub(crate) fn ruv_data_dterm(eps: f64, v: f64) -> f64 {
    1.0 - eps * eps / v
}

/// Per-observation residual data-gradient pieces shared by the non-IOV
/// ([`analytic_eta_nll_gradient_with_schedule`]) and IOV
/// ([`analytic_eta_nll_gradient_iov`]) inner gradients, so the residual-eta
/// convention (scaling + the M3-censored vs Gaussian branch) lives in one place.
/// Returns `(coef, ruv_term, coef_p, v)`, `v` the row's variance: every η gets `∂nll/∂η_k += coef·∂f/∂η_k`, and (when
/// `iiv_on_ruv` is active) the residual-eta axis gets `∂nll/∂η_ruv += ruv_term`. A
/// quantified row uses the Gaussian coef + `1 − ε²/v`; an M3-censored row the single
/// kernel eval's `h·m` (coef) + `h·z` (column). `None` on a non-positive variance.
/// `ruv_scale` is applied only when `ruv_active`, so a plain model keeps its op count.
///
/// `mult` is the observation's custom-magnitude multiplier row (#484/#576),
/// `None` reproducing the legacy unscaled variance. The magnitude is
/// η-independent, so this is the *entire* inner-loop change it needs: no new η
/// term, just the scale on `v`/`dv_df` (the direct-θ dependence is a separate,
/// outer-only gradient channel, recorded on the adjoint tape via
/// `RuvMagDerivProgram::eval_g`).
///
/// `f_frozen = Some(f₀)` is the non-interaction FOCE objective (#1722): the variance is
/// taken at `f₀` and is a constant of the search, so `dv_df = 0` and the coefficient
/// reduces to the weighted residual `−ε/v` (or the censored `h·m` at `dv_df = 0`).
/// Callers pass `ruv_active = false` with it — `R⁰` carries no `η_ruv` scale.
///
/// `row`: the endpoint's variance where it is all of the row's ([`row_variances`]).
#[inline]
#[allow(clippy::too_many_arguments)]
fn residual_inner_obs(
    model: &CompiledModel, cmt: usize, y: f64, f: f64, sigma: &[f64], mult: Option<&[f64]>,
    ruv_scale: f64, ruv_active: bool, cens: i8, f_frozen: Option<f64>, p: f64,
    row: Option<RowVariance>,
) -> Option<(f64, f64, f64, f64)> {
    let f_var = f_frozen.unwrap_or(f);
    let (mut v, mut dv_df) = match (row, mult) {
        (Some(r), _) => {
            let (v, d, _) = r.rd2(f_var);
            (v, d)
        }
        (None, Some(m)) => (
            model.residual_variance_at_scaled(cmt, f_var, sigma, Some(m)),
            model.error_spec.dvar_df_scaled(cmt, f, sigma, m),
        ),
        (None, None) => {
            (model.residual_variance_at(cmt, f_var, sigma), model.error_spec.dvar_df(cmt, f, sigma))
        }
    };
    if f_frozen.is_some() {
        dv_df = 0.0;
    }
    if ruv_active {
        v *= ruv_scale;
        dv_df *= ruv_scale;
    }
    // An SDE row's variance is the residual one plus the EKF's `p` (unscaled by the RUV
    // η): `∂V/∂η_r = 2·V_resid`, so the residual-eta column carries `V_resid / V`, which
    // is exactly 1 without one.
    let v_resid = v;
    let v = v + p;
    if !(v > 0.0) {
        return None;
    }
    let (coef, ruv_term, coef_p) = if cens != 0 {
        // Signed kernel: right-censored (`cens < 0`) rows use the upper tail, so
        // `h·m` / `h·z` match `individual_nll_iov`'s `m3_logcdf` data term.
        let (h, z, m) = crate::stats::special::m3_censored_kernel(y, f, v, dv_df, cens);
        if h == 0.0 {
            // A certain row past `h`'s underflow: all limits are `0`, and at `z = +∞` the
            // products would be `0·∞` (#2772).
            (0.0, 0.0, 0.0)
        } else {
            let ruv_term = if ruv_active { h * z * (v_resid / v) } else { 0.0 };
            (h * m, ruv_term, h * z / (2.0 * v))
        }
    } else {
        let ruv_term = if ruv_active { ruv_data_dterm(y - f, v) * (v_resid / v) } else { 0.0 };
        let eps = y - f;
        (obs_gaussian_dterm_coef(y, f, v, dv_df), ruv_term, 0.5 * (1.0 / v - eps * eps / (v * v)))
    };
    Some((coef, ruv_term, coef_p, v))
}

/// Censored data-term f-coefficient `∂(−logΦ)/∂f = h·m`. Production computes it
/// inline (sharing the one kernel eval with the `h·z` column); retained for the
/// `m3_censored_dterm_df_matches_fd` unit test.
#[cfg(test)]
#[inline]
fn m3_censored_dterm_df(y: f64, f: f64, v: f64, dv_df: f64, cens: i8) -> f64 {
    let (h, _z, m) = crate::stats::special::m3_censored_kernel(y, f, v, dv_df, cens);
    h * m
}

/// Exact analytic `∂NLL_i/∂η` from the adjoint's unified recorder
/// (`exact_obs_grads_into`): `Σ_j (∂nll/∂f_j)·(∂f_j/∂η) + Ω⁻¹η`. `Some` only when the
/// recorder serves the subject (`None` otherwise, so the caller falls back to FD). A
/// η-dependent `ExpressionScale` `obs_scale` is in scope as of #486 (the quotient rule is
/// applied to the η-block), except when combined with LTBS, which still declines. Shared by the inner EBE loop and the HMC sampler so
/// both estimators use the same analytic gradient (replacing the retired Enzyme path).
/// `residual_correlations` carries the live `block_sigma` off-diagonals,
/// parallel to `sigma` (#847). The inner EBE search has to see the ρ the outer
/// loop is proposing, or it converges to the mode of a different objective than
/// the one being minimised.
pub(crate) fn analytic_eta_nll_gradient(
    model: &CompiledModel, subject: &Subject, theta: &[f64], eta: &[f64],
    omega: &crate::types::OmegaMatrix, sigma: &[f64],
) -> Option<Vec<f64>> {
    // Custom / time-varying residual-magnitude (#484/#576): η-independent, so a
    // one-off caller like this can just compute it inline (unlike `find_ebe`'s
    // per-BFGS-step closure, which hoists it — see `analytic_eta_nll_gradient_with_schedule`).
    let mult = model.ruv_obs_mult(subject, theta);
    // #658: per-observation residual endpoint keys — η-independent, same hoist as `mult`.
    let err_keys = model.error_spec.obs_keys(subject);
    analytic_eta_nll_gradient_with_schedule(
        model,
        subject,
        theta,
        eta,
        omega,
        sigma,
        // HMC and the one-off diagnostic callers hold ρ at the declaration (#847).
        model.residual_cov_theta(theta),
        None,
        mult.as_deref(),
        err_keys.as_ref(),
        &mut Vec::new(),
        &mut DVector::zeros(model.n_eta),
        &mut DVector::zeros(model.n_eta),
        None,
    )
}

/// As [`analytic_eta_nll_gradient`], but reusing the per-subject `EventSchedule` the
/// inner optimizer cached once, so the TV-cov provider doesn't rebuild it every inner
/// BFGS step (#449 re-review #6). `None` rebuilds locally.
///
/// `mult` is the subject's custom-magnitude multiplier matrix (#484/#576,
/// [`CompiledModel::ruv_obs_mult`]) — the caller computes it, so a per-BFGS-step
/// closure (`find_ebe`'s `agrad`) can compute it **once** outside the loop instead
/// of re-walking every magnitude expression on every inner iteration (#486 review).
/// `None` when no magnitude is active.
///
/// `err_keys` is the subject's per-observation residual endpoint dispatch keys
/// (#658, [`ErrorSpec::obs_keys`](crate::types::ErrorSpec::obs_keys)) — likewise
/// η-independent and caller-supplied for the same reason as `mult`: for a
/// `Selected` (covariate-selector) error spec, `obs_keys` allocates a fresh
/// `Vec<usize>`, so recomputing it inside this per-BFGS-step function would
/// re-allocate on every inner iteration instead of once per subject.
///
/// `obs_grad_recycle` is a per-subject scratch slot, owned by the caller and
/// reused across every inner BFGS step: this function hands its previous
/// contents in as `exact_obs_grads_into`'s reuse buffer, then stores
/// the freshly computed `Vec<ObsGrad>` back before returning, so the next call
/// for the same subject can overwrite its `ObsGrad`s in place instead of
/// allocating a fresh one per observation (mirrors the `pk_scratch_cell`
/// pattern `find_ebe` already uses for `EventPkParams`).
#[allow(clippy::too_many_arguments)]
pub(crate) fn analytic_eta_nll_gradient_with_schedule(
    model: &CompiledModel,
    subject: &Subject,
    theta: &[f64],
    eta: &[f64],
    omega: &crate::types::OmegaMatrix,
    sigma: &[f64],
    residual_cov: crate::stats::residual_error::ResidualCov<'_>,
    cached_schedule: Option<&crate::pk::event_driven::EventSchedule>,
    mult: Option<&[Vec<f64>]>,
    err_keys: &[usize],
    obs_grad_recycle: &mut Vec<crate::sens::provider::ObsGrad>,
    eta_work: &mut DVector<f64>,
    prior_work: &mut DVector<f64>,
    // Non-interaction FOCE's frozen variance point `f(η = 0)` (#1722), or `None` for
    // the conditional objective. See [`EbeVariance`].
    frozen_var_preds: Option<&[f64]>,
) -> Option<Vec<f64>> {
    analytic_eta_nll_value_gradient_with_schedule(
        model,
        subject,
        theta,
        eta,
        omega,
        sigma,
        residual_cov,
        cached_schedule,
        mult,
        err_keys,
        obs_grad_recycle,
        eta_work,
        prior_work,
        frozen_var_preds,
        None,
    )
}

/// [`analytic_eta_nll_gradient_with_schedule`] that also reports the objective's **value** at
/// `eta` through `extras`, from the same recorder pass: the predictions the gradient is
/// built from are the ones the objective scores, so the value costs a few flops where the
/// native path pays a second walk of the whole subject (value/gradient fusion). Its
/// value is `Some(l)` only where the objective is a plain Gaussian row sum this function can score
/// exactly as `individual_nll_into_prepared_with_schedule_frozen` does — no dense `R`, no
/// censored or FREM row, no SDE variance, no non-Gaussian endpoint — and the value is finite;
/// `None` otherwise (the caller takes the native objective there).
#[allow(clippy::too_many_arguments)]
pub(crate) fn analytic_eta_nll_value_gradient_with_schedule(
    model: &CompiledModel, subject: &Subject, theta: &[f64], eta: &[f64],
    omega: &crate::types::OmegaMatrix, sigma: &[f64],
    residual_cov: crate::stats::residual_error::ResidualCov<'_>,
    cached_schedule: Option<&crate::pk::event_driven::EventSchedule>, mult: Option<&[Vec<f64>]>,
    err_keys: &[usize], obs_grad_recycle: &mut Vec<crate::sens::provider::ObsGrad>,
    eta_work: &mut DVector<f64>, prior_work: &mut DVector<f64>, frozen_var_preds: Option<&[f64]>,
    mut extras: Option<&mut PassExtras>,
) -> Option<Vec<f64>> {
    if let Some(e) = extras.as_deref_mut() {
        e.value = None;
        e.dense_m.clear();
    }
    // The inner NLL is `½(η'Ω⁻¹η + log|Ω| + data_gauss + 2·data_nonGaussian)`, so its
    // η-gradient is a plain **sum** of term gradients. Assemble the non-Gaussian block
    // first, because it is the one that decides whether this subject can be served at all
    // (the Gaussian provider's own `None` is handled below, as before).
    //
    // A record without an exact η-channel (a hazard without a program, a subject outside the
    // dual walk's scope, a count). Refuse it here,
    // not only upstream in `analytic_inner_grad_supported`: HMC and VI call this directly,
    // and a gradient missing a whole data term is wrong, not slow.
    if !non_gaussian_eta_grad_served(model, subject) {
        return None;
    }
    // The recorder fills the caller's buffer in place (one per subject, reused across
    // iterations), handed back below on every exit.
    let _ = cached_schedule;
    let recycle = obs_grad_recycle;
    let mut solve =
        Solve::open(model, subject, None, theta, sigma, eta, extras.as_deref_mut(), recycle)?;
    // CTMM (#759): exact, via `∂Q/∂(θ,η)` over `Dual2` chained through the Van Loan Fréchet
    // derivative of `expm`. The objective's `2×` on the data term and the outer `½` cancel,
    // so this enters at 1× — the same scale `ctmm_subject_eta_grad` returns.
    #[cfg(feature = "markov")]
    let ctmm_grad: Option<Vec<f64>> = if solve.events.is_none() && model.has_ctmm() {
        Some(crate::markov::endpoint::ctmm_subject_eta_grad(model, subject, theta, eta)?.1)
    } else {
        None
    };
    // Binary (#2024): exact, via `∂lp/∂(θ,η)` over `Dual2` times the closed-form Bernoulli
    // score `(p − y)`; the same 1× scale as the CTMM block.
    #[cfg(feature = "survival")]
    let discrete_grad: Option<Vec<f64>> = if solve.events.is_none() && model.has_discrete() {
        Some(crate::categorical::discrete_subject_eta_grad(model, subject, theta, eta)?.1)
    } else {
        None
    };
    // TTE: exact, the analytic hazard's parameters over a first-order η-dual through the
    // survival curves; the same 1× scale.
    #[cfg(feature = "survival")]
    let tte_grad: Option<Vec<f64>> = if solve.events.is_none()
        && subject.obs_records.iter().any(|r| matches!(r, crate::types::ObsRecord::Event { .. }))
    {
        Some(crate::survival::tte_subject_eta_grad(model, subject, theta, eta)?.1)
    } else {
        None
    };
    #[cfg(feature = "survival")]
    let fold_nongaussian = |grad: &mut [f64]| {
        if let Some(g) = &tte_grad {
            for (acc, gi) in grad.iter_mut().zip(g.iter()) {
                *acc += gi;
            }
        }
        #[cfg(feature = "markov")]
        if let Some(g) = &ctmm_grad {
            for (acc, gi) in grad.iter_mut().zip(g.iter()) {
                *acc += gi;
            }
        }
        if let Some(g) = &discrete_grad {
            for (acc, gi) in grad.iter_mut().zip(g.iter()) {
                *acc += gi;
            }
        }
    };

    if solve.kept() && subject.obs_times.is_empty() {
        solve.close(extras?, vec![0.0; model.n_eta], Vec::new(), Some(0.0), sigma, theta.len());
        return Some(Vec::new());
    }
    // No Gaussian observations ⇒ no Gaussian data term and (for an endpoint-only fit) no PK
    // model for the provider to evaluate. The gradient is prior + non-Gaussian; return it
    // directly rather than asking a provider that has nothing to compute.
    if subject.obs_times.is_empty() {
        eta_work.as_mut_slice().copy_from_slice(eta);
        prior_work.gemv(1.0, &omega.inv, eta_work, 0.0);
        crate::stats::eta_density::add_half_grad(
            &model.eta_densities,
            eta,
            &omega.inv,
            theta,
            prior_work.as_mut_slice(),
        );
        // `mut` is only exercised by the non-Gaussian fold below.
        #[cfg_attr(not(feature = "survival"), allow(unused_mut))]
        let mut grad: Vec<f64> = crate::scratch::take_with_capacity(prior_work.len());
        grad.extend_from_slice(prior_work.as_slice());
        #[cfg(feature = "survival")]
        fold_nongaussian(&mut grad);
        return Some(grad);
    }

    // An SDE subject's EKF variance rows follow its predictions (`p_rows` below).
    let sens = std::mem::take(&mut solve.rows);
    let (f_rows, p_rows) = sens.split_at(subject.observations.len());
    // Fold the non-Gaussian block into whichever Gaussian branch runs below.
    #[cfg(feature = "survival")]
    let add_nongaussian = |mut g: Vec<f64>| -> Vec<f64> {
        fold_nongaussian(&mut g);
        g
    };
    #[cfg(not(feature = "survival"))]
    let add_nongaussian = |g: Vec<f64>| -> Vec<f64> { g };
    // Correlated residual (`block_sigma`, #627): the per-obs `coef·∂f/∂η` loop below
    // assumes a diagonal R. Route the dense-R generalisation here — it serves both the
    // analytical and the ODE (`Dual2`) inner path, since `sens` carries `∂f/∂η` for both.
    if residual_cov.is_dense() {
        let mut d_theta = Vec::new();
        let result = dense_residual_data_gradient(
            model,
            subject,
            eta,
            sigma,
            residual_cov,
            f_rows,
            p_rows,
            (&solve, &mut d_theta),
            mult,
            err_keys,
            model.n_eta,
            frozen_var_preds,
            extras.as_deref_mut().map(|e| &mut e.dense_m),
        )
        .map(|mut g| {
            if !solve.kept() {
                eta_work.as_mut_slice().copy_from_slice(eta);
                prior_work.gemv(1.0, &omega.inv, eta_work, 0.0);
                let prior = prior_work.as_mut_slice();
                crate::stats::eta_density::add_half_grad(
                    &model.eta_densities,
                    eta,
                    &omega.inv,
                    theta,
                    prior,
                );
                g.iter_mut().zip(&*prior).for_each(|(g, p)| *g += p);
                g = add_nongaussian(g);
            }
            g
        });
        if solve.kept() {
            solve.rows = sens;
            solve.close(extras?, result?, d_theta, None, sigma, theta.len());
            return Some(Vec::new());
        }
        *recycle = sens;
        return result;
    }
    let n_eta = model.n_eta;
    let m3 = matches!(model.bloq_in_force(), crate::types::BloqMethod::M3);
    // IIV on residual error (`Y = IPRED + EPS·EXP(η_ruv)`, #409/#474): the residual
    // variance of every observation scales by `s = exp(2·η_ruv)`, so `v` and
    // `dv_df` carry that factor. `η_ruv` enters the likelihood only through the
    // variance (`∂f/∂η_ruv = 0`), so its gradient column is the variance term
    // `Σ_j (1 − ε²/v)`, plus the `Ω⁻¹η` prior added below — not the shared
    // `coef·∂f/∂η` loop. (M3 censoring + `iiv_on_ruv` routes to FD upstream, so the
    // residual-eta column is only ever formed on quantified rows here.)
    // A frozen variance is `R⁰` at every random effect zero, `η_ruv` included, so the
    // residual eta carries no data term under it (and `fit` refuses `iiv_on_ruv` under a
    // non-interaction stage anyway) — #1722.
    let ruv_idx = model.residual_error_eta.filter(|_| frozen_var_preds.is_none());
    let ruv_active = ruv_idx.is_some();
    let ruv_scale = if ruv_active { model.residual_var_scale(eta) } else { 1.0 };
    let mut grad = vec![0.0_f64; n_eta];
    let mut ruv_grad = 0.0_f64;
    // FREM covariate pseudo-observations: the objective scores these rows against the
    // dedicated `EPSCOV` variance, not `error_spec.variance_at(f)`. The provider has
    // already corrected their `f` and `∂f/∂η` (`adjoint::exact_obs_grads_into`); this is the
    // variance half. `R` is η-independent on such a row, so `∂R/∂f = 0` and the whole
    // residual chain collapses to `∂L/∂η_k = (−ε/R)·δ_{k,ei}`. `None` on a non-FREM model.
    let frem_ov = crate::stats::likelihood::build_frem_r_override(
        model.frem_config.as_ref(),
        &subject.fremtype,
        sigma,
    );
    // The value is scored only for a plain Gaussian row sum (see the doc above); any subject
    // that is not one clears `value_ok` and the caller takes the native objective.
    #[allow(unused_mut)]
    let mut value_ok = extras.is_some()
        && frem_ov.is_none()
        && !m3
        && omega.log_det.is_finite()
        && subject.obs_records.is_empty();
    #[cfg(feature = "survival")]
    {
        value_ok &= model.endpoints.is_empty();
    }
    let score_rows = value_ok || solve.kept();
    let mut data_rows = crate::stats::residual_error::GaussianRows::default();
    let plain = mult.is_none() && !model.residual_is_dense();
    let mut variances = RowVariances::new(&model.error_spec, sigma, plain);
    // The rows' weights in the gradient, the predictions' then the EKF variances'.
    let mut w = solve.weights(sens.len());
    for (j, obs) in f_rows.iter().enumerate() {
        if let Some(v) = frem_ov.as_ref().and_then(|o| o.get(j)).and_then(|x| *x) {
            let e = subject.observations[j] - obs.f;
            solve.weigh(&mut w, j, -e / v, obs, &mut grad);
            data_rows.add(e, v);
            continue;
        }
        let cens = if m3 { subject.cens.get(j).copied().unwrap_or(0) } else { 0 };
        let p = p_rows.get(j);
        let (coef, ruv_term, coef_p, v) = residual_inner_obs(
            model,
            err_keys[j],
            subject.observations[j],
            obs.f,
            sigma,
            mult.and_then(|m| m.get(j)).map(|v| v.as_slice()),
            ruv_scale,
            ruv_active,
            cens,
            frozen_var_preds.map(|f0| f0[j]),
            p.map_or(0.0, |p| p.f),
            variances.at(err_keys[j]),
        )?;
        solve.weigh(&mut w, j, coef, obs, &mut grad);
        if let Some(p) = p {
            solve.weigh(&mut w, f_rows.len() + j, coef_p, p, &mut grad);
        }
        ruv_grad += ruv_term; // 0 unless `iiv_on_ruv`
        if score_rows {
            // The objective's own row term (`individual_nll_into_prepared_with_schedule_frozen`):
            // the same variance (a subject with correlated rows is not scored here), the same
            // expression.
            data_rows.add(subject.observations[j] - obs.f, v);
        }
    }
    let d_theta = solve.pull(&w, &mut grad)?;
    if let Some(r) = ruv_idx {
        grad[r] += ruv_grad;
    }
    if solve.kept() {
        solve.rows = sens;
        let value = (!m3).then(|| 0.5 * data_rows.total());
        solve.close(extras?, grad, d_theta, value, sigma, theta.len());
        return Some(Vec::new());
    }
    // Prior: ∂/∂η ½ η'Ω⁻¹η = Ω⁻¹η, plus a density group's ½∇c (#1716).
    eta_work.as_mut_slice().copy_from_slice(eta);
    prior_work.gemv(1.0, &omega.inv, eta_work, 0.0);
    let eta_prior = eta_work.dot(prior_work);
    crate::stats::eta_density::add_half_grad(
        &model.eta_densities,
        eta,
        &omega.inv,
        theta,
        prior_work.as_mut_slice(),
    );
    for (k, g) in grad.iter_mut().enumerate() {
        *g += prior_work[k];
    }
    if let Some(out) = extras.as_deref_mut() {
        if value_ok {
            let density =
                crate::stats::eta_density::correction(&model.eta_densities, eta, &omega.inv, theta);
            let nll = 0.5 * (eta_prior + density + omega.log_det + data_rows.total());
            out.value = nll.is_finite().then_some(nll);
        }
    }
    let result = Some(add_nongaussian(grad));
    *recycle = sens;
    result
}

/// What a gradient pass also yields at its point.
#[derive(Default)]
pub(crate) struct PassExtras {
    /// The objective, where the pass scores it ([`analytic_eta_nll_value_gradient_with_schedule`]).
    pub(crate) value: Option<f64>,
    /// Under a cross-row residual covariance, the data part of the structured metric's `M`
    /// ([`super::inner_metric`]), column-major.
    pub(super) dense_m: Vec<f64>,
    /// Whether the pass leaves its [`Solve`] in `solve`, and how it takes derivatives.
    pub(crate) keep: Keep,
    /// The solve to weigh instead of making one, and the one kept.
    pub(crate) solve: Option<Solve>,
}

/// What a pass keeps of its solve.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub(crate) enum Keep {
    #[default]
    Nothing,
    /// The predictions with their `∂f/∂η`, one forward direction per effect.
    Rows,
    /// The predictions with the forward itself: one reverse gives the derivatives in every effect
    /// and every θ.
    Tape,
    /// [`Keep::Tape`] whose reverse is left for later: the value alone.
    Value,
}

/// A subject's predictions at one `(θ, z)`, with what takes weights on them back to both, and the
/// data term there: `−log p(y | θ, z)` and its derivatives at the residual error it was last
/// weighed with. The predictions do not depend on Ω and σ, nor on a move of a mu-referenced θ
/// that its η undoes.
pub(crate) struct Solve {
    keep: Keep,
    rows: Vec<crate::sens::provider::ObsGrad>,
    tape: Option<Box<crate::sens::ode_provider::adjoint::ObsPull>>,
    /// The non-Gaussian records' term and its gradients in the η and in θ.
    events: Option<(f64, Vec<f64>, Vec<f64>)>,
    /// The σ of the derivatives; `None` while they are left for later.
    pub(crate) weighed: Option<Vec<f64>>,
    /// `None` where the pass does not score the rows (censored or correlated ones).
    pub(crate) data: Option<f64>,
    pub(crate) d_z: Vec<f64>,
    /// In raw θ, through the predictions and the events; empty for [`Keep::Rows`]. After a move of
    /// a mu-referenced θ still that in every other one.
    pub(crate) d_theta: Vec<f64>,
}

thread_local! {
    /// The row buffers of dropped [`Solve`]s, each row's `∂f/∂η` with it, for the next ones: an
    /// estimator makes and drops a solve per gradient.
    static SPARE_ROWS: RefCell<Vec<Vec<crate::sens::provider::ObsGrad>>> =
        const { RefCell::new(Vec::new()) };
}

impl Drop for Solve {
    fn drop(&mut self) {
        let rows = std::mem::take(&mut self.rows);
        if rows.is_empty() {
            return;
        }
        let _ = SPARE_ROWS.try_with(|s| {
            let mut s = s.borrow_mut();
            if s.len() < 8 {
                s.push(rows);
            }
        });
    }
}

impl Solve {
    /// The solve a pass works on: the one handed in, or a new one with its rows in `recycle`.
    /// `None` where the engine serves no gradient.
    #[allow(clippy::too_many_arguments)]
    fn open(
        model: &CompiledModel, subject: &Subject,
        layout: Option<&crate::stats::stacked_layout::StackedLayout>, theta: &[f64], sigma: &[f64],
        eta: &[f64], extras: Option<&mut PassExtras>,
        recycle: &mut Vec<crate::sens::provider::ObsGrad>,
    ) -> Option<Self> {
        use crate::sens::ode_provider::adjoint as adj;
        let mut keep = Keep::Nothing;
        if let Some(e) = extras {
            keep = e.keep;
            if let Some(mut kept) = e.solve.take() {
                kept.keep = keep;
                return Some(kept);
            }
        }
        let events = (keep != Keep::Nothing && !subject.obs_records.is_empty())
            .then(|| adj::non_gaussian_score(model, subject, theta, &eta[..model.n_eta]));
        let events = match events {
            Some(e) => Some(e?),
            None => None,
        };
        let mut rows = match keep {
            Keep::Nothing => std::mem::take(recycle),
            _ => SPARE_ROWS.with(|s| s.borrow_mut().pop()).unwrap_or_default(),
        };
        let sde = model.is_sde().then_some(sigma);
        let mut tape = None;
        let served = if subject.obs_times.is_empty() {
            rows.clear();
            true
        } else if matches!(keep, Keep::Tape | Keep::Value) {
            tape = adj::exact_obs_values_kept(model, subject, layout, theta, eta, &mut rows)
                .map(Box::new);
            tape.is_some()
        } else {
            adj::exact_obs_grads_into(model, subject, layout, theta, sde, eta, &mut rows)
        };
        if !served {
            *recycle = rows;
            return None;
        }
        let (d_z, d_theta) = (Vec::new(), Vec::new());
        Some(Self { keep, rows, tape, events, weighed: None, data: None, d_z, d_theta })
    }

    fn kept(&self) -> bool {
        self.keep != Keep::Nothing
    }

    /// The weights on `rows` rows that [`Self::weigh`] collects: none without a tape.
    fn weights(&self, rows: usize) -> Vec<f64> {
        vec![0.0; if self.tape.is_some() { rows } else { 0 }]
    }

    /// Row `j`'s weight `w`: kept for the reverse ([`Self::pull`]), or, where the row has its own
    /// `∂f/∂η`, `w` times that added to `grad` at once.
    #[inline]
    fn weigh(
        &self, weights: &mut [f64], j: usize, w: f64, row: &crate::sens::provider::ObsGrad,
        grad: &mut [f64],
    ) {
        if self.tape.is_some() {
            weights[j] = w;
        } else {
            grad.iter_mut().zip(&row.df_deta).for_each(|(g, d)| *g += w * d);
        }
    }

    /// Add `Σ_j w_j ∂row_j/∂z` over the kept weights to `grad`, and give the same in θ, by one
    /// reverse; nothing without a tape, or while the reverse is left for later.
    fn pull(&self, weights: &[f64], grad: &mut [f64]) -> Option<Vec<f64>> {
        match &self.tape {
            Some(tape) if self.keep != Keep::Value => tape.pull(weights, grad),
            _ => Some(Vec::new()),
        }
    }

    /// End a kept pass: the data term's value (`rows`: the Gaussian rows' share) and derivatives
    /// (`d_z`, `d_theta`: likewise) with the events' added, and the solve into `extras`.
    fn close(
        mut self, extras: &mut PassExtras, mut d_z: Vec<f64>, mut d_theta: Vec<f64>,
        rows: Option<f64>, sigma: &[f64], n_theta: usize,
    ) {
        self.data = rows.map(|v| v + self.events.as_ref().map_or(0.0, |e| e.0));
        if self.keep != Keep::Value {
            if self.rows.is_empty() && self.keep == Keep::Tape {
                // Nothing predicted, so nothing taped.
                d_theta = vec![0.0; n_theta];
            }
            if let Some((_, d_eta, d_th)) = &self.events {
                d_z.iter_mut().zip(d_eta).for_each(|(a, b)| *a += b);
                d_theta.iter_mut().zip(d_th).for_each(|(a, b)| *a += b);
            }
            (self.d_z, self.d_theta) = (d_z, d_theta);
            self.weighed = Some(sigma.to_vec());
        }
        extras.solve = Some(self);
    }

    /// The value of the non-Gaussian records' term.
    pub(crate) fn events(&self) -> Option<f64> {
        self.events.as_ref().map(|e| e.0)
    }

    /// The predictions.
    pub(crate) fn preds(&self) -> Vec<f64> {
        self.rows.iter().map(|r| r.f).collect()
    }
}

/// The data term's η-gradient under a cross-row residual covariance `R` (`block_sigma` #627, a
/// `correlation` line #1082): the generalisation of the per-row `coef·∂f/∂η` loop, with or without
/// occasions (`n`: the search's coordinates, over which `sens` carries `∂f/∂η`).
///
/// With `r = y − f`, `s = R⁻¹r`, `G = ∂f/∂η` and `R' _k = ∂R/∂η_k`:
/// ```text
///   ∇_k = −g_kᵀs + ½(tr(R⁻¹R'_k) − sᵀR'_k s)          M_kl = g_kᵀR⁻¹g_l + ½tr(R⁻¹R'_k R⁻¹R'_l)
/// ```
/// `f_m` moves only the row and the column `m` of `R`: `∂R/∂f_m = e_m v_mᵀ + v_m e_mᵀ`. With
/// `V = [v_m]` and `B = R⁻¹V` every trace is an entry or a product of entries,
/// `tr(R⁻¹∂R/∂f_m) = 2B_mm` and `½tr(R⁻¹∂R/∂f_m R⁻¹∂R/∂f_n) = B_nm B_mn + (R⁻¹)_mn (VᵀB)_mn`, so the
/// work in `n_obs³` is done once and not per effect. `R` is the objective's: the live `ρ` (#847), the
/// magnitude multipliers (#484), an SDE subject's EKF variances (`p_rows`) on its diagonal. `m_out`:
/// `M`, column-major. Under `frozen_var_preds` (non-interaction FOCE, #1722) `R` is constant.
#[allow(clippy::too_many_arguments)]
fn dense_residual_data_gradient(
    model: &CompiledModel, subject: &Subject, eta: &[f64], sigma: &[f64],
    residual_cov: crate::stats::residual_error::ResidualCov<'_>,
    sens: &[crate::sens::provider::ObsGrad], p_rows: &[crate::sens::provider::ObsGrad],
    (solve, d_theta): (&Solve, &mut Vec<f64>), mult: Option<&[Vec<f64>]>, err_keys: &[usize],
    n: usize, frozen_var_preds: Option<&[f64]>, m_out: Option<&mut Vec<f64>>,
) -> Option<Vec<f64>> {
    use crate::stats::residual_error::{
        compute_r_matrix_with_correlations_cov, compute_r_matrix_with_correlations_scaled_cov,
        visit_dr_df_cov,
    };
    let n_obs = sens.len();
    let ipreds: Vec<f64> = sens.iter().map(|o| o.f).collect();
    let var_preds: &[f64] = frozen_var_preds.unwrap_or(&ipreds);
    // IIV on the residual (#2656): `R(η) = exp(2η_r)·R₀`, the objective's scale. A frozen
    // variance is `R⁰`, at every random effect zero, `η_r` included.
    let ruv_idx = model.residual_error_eta.filter(|_| frozen_var_preds.is_none());
    let ruv_scale = if ruv_idx.is_some() { model.residual_var_scale(eta) } else { 1.0 };
    let mut r = match mult {
        Some(mult) => compute_r_matrix_with_correlations_scaled_cov(
            &model.error_spec,
            var_preds,
            err_keys,
            &subject.obs_times,
            &subject.obs_raw_times,
            &subject.occasions,
            &subject.obs_l2,
            &subject.obs_rgroup,
            sigma,
            residual_cov,
            mult,
        ),
        None => compute_r_matrix_with_correlations_cov(
            &model.error_spec,
            var_preds,
            err_keys,
            &subject.obs_times,
            &subject.obs_raw_times,
            &subject.occasions,
            &subject.obs_l2,
            &subject.obs_rgroup,
            sigma,
            residual_cov,
        ),
    };
    if ruv_scale != 1.0 {
        r *= ruv_scale;
    }
    // An SDE subject's EKF variances on the diagonal, unscaled (`dense_residual_data_term`).
    for (m, p) in p_rows.iter().enumerate() {
        r[(m, m)] += p.f;
    }
    let chol = r.cholesky()?;
    let r_inv = chol.inverse();
    let residuals = DVector::from_iterator(
        n_obs,
        subject.observations.iter().zip(ipreds.iter()).map(|(&y, &f)| y - f),
    );
    let s = chol.solve(&residuals);
    // The gradient's weight on row `m` of `G`: `−s_m`, and with a live variance `½(tr − sᵀ·s)`.
    let mut w: Vec<f64> = s.iter().map(|s| -s).collect();
    let mut vb = None;
    if frozen_var_preds.is_none() {
        let mut v = DMatrix::<f64>::zeros(n_obs, n_obs);
        let built = visit_dr_df_cov(
            &model.error_spec,
            &ipreds,
            err_keys,
            &subject.obs_times,
            &subject.obs_raw_times,
            &subject.occasions,
            &subject.obs_l2,
            &subject.obs_rgroup,
            sigma,
            residual_cov,
            mult,
            &mut |m, i, j, d| {
                let half = if i == j { 0.5 } else { 1.0 };
                v[(if i == m { j } else { i }, m)] += half * ruv_scale * d;
            },
        );
        if !built {
            return None;
        }
        let b = &r_inv * &v;
        for m in 0..n_obs {
            w[m] += b[(m, m)] - s[m] * v.column(m).dot(&s);
        }
        vb = Some((v, b));
    }
    // The EKF variances' term `½(tr(R⁻¹∂P) − sᵀ∂P s)`, moved by η under a frozen variance too.
    let w_p: Vec<f64> = (0..p_rows.len()).map(|m| r_inv[(m, m)] - s[m] * s[m]).collect();
    let mut grad: Vec<f64> = if solve.tape.is_some() {
        w.extend(w_p.iter().map(|w| 0.5 * w));
        let mut grad = vec![0.0; n];
        *d_theta = solve.pull(&w, &mut grad)?;
        grad
    } else {
        (0..n)
            .map(|k| {
                let f_part: f64 = sens.iter().zip(&w).map(|(o, w)| w * o.df_deta[k]).sum();
                let p_part: f64 = p_rows.iter().zip(&w_p).map(|(p, w)| w * p.df_deta[k]).sum();
                f_part + 0.5 * p_part
            })
            .collect()
    };
    // `η_r` moves no prediction and enters `R` directly: `R'_r = 2(R − P)`, so its traces are
    // `2n_obs − 2tr(R⁻¹P)` and `2rᵀs − 2sᵀPs` (#2656).
    if let Some(k) = ruv_idx {
        let p_part: f64 = p_rows.iter().zip(&w_p).map(|(p, w)| w * p.f).sum();
        grad[k] += n_obs as f64 - residuals.dot(&s) - p_part;
    }
    let Some(m_out) = m_out.filter(|_| !solve.kept()) else { return Some(grad) };
    let g = DMatrix::from_fn(n_obs, n, |m, k| sens[m].df_deta[k]);
    let mut m = g.tr_mul(&(&r_inv * &g));
    if let Some((v, b)) = vb {
        let c = v.tr_mul(&b);
        let half_w = DMatrix::from_fn(n_obs, n_obs, |i, j| {
            b[(j, i)] * b[(i, j)] + r_inv[(i, j)] * c[(i, j)]
        });
        m += g.tr_mul(&(half_w * &g));
        let mut trace: Vec<f64> =
            (0..n).map(|k| (0..n_obs).map(|i| 2.0 * b[(i, i)] * g[(i, k)]).sum()).collect();
        if !p_rows.is_empty() {
            // `R'_k` with a diagonal part, `Σ_m p_mk e_m e_mᵀ`; that of `η_r` is `−2P`.
            let p = DMatrix::from_fn(n_obs, n, |i, k| {
                p_rows[i].df_deta[k] - if ruv_idx == Some(k) { 2.0 * p_rows[i].f } else { 0.0 }
            });
            let cross =
                g.tr_mul(&(DMatrix::from_fn(n_obs, n_obs, |i, j| b[(j, i)] * r_inv[(i, j)]) * &p));
            m += &cross + cross.transpose();
            m += p.tr_mul(&(r_inv.component_mul(&r_inv) * &p)) * 0.5;
            for (k, t) in trace.iter_mut().enumerate() {
                *t += (0..n_obs).map(|i| r_inv[(i, i)] * p[(i, k)]).sum::<f64>();
            }
        }
        // `R'_r = 2R + (its diagonal part)`: `½tr(2I·2I) = 2n_obs` and `½tr(2I·R⁻¹R'_l) = tr(R⁻¹R'_l)`.
        if let Some(k) = ruv_idx {
            for (l, t) in trace.iter().enumerate() {
                m[(k, l)] += t;
                m[(l, k)] += t;
            }
            m[(k, k)] += 2.0 * n_obs as f64;
        }
    }
    m_out.extend_from_slice(m.as_slice());
    Some(grad)
}

/// Analytic gradient of the IOV conditional NLL (`individual_nll_iov`) w.r.t. the
/// stacked random-effects vector `[η_bsv, κ₁..κ_K]` (in `eta_true` space, i.e. the κ
/// and BSV-η values, not the psi-shifted optimiser variable). `None` when the analytic
/// inner provider can't serve this `(model, subject)` — the caller falls back to FD.
///
/// Data term: `Σ_obs coef·∂f/∂(stacked-η)` with the same `coef` as the non-IOV
/// [`analytic_eta_nll_gradient`]. Prior term: the **block-diagonal** `Σ_b⁻¹·stacked`
/// (`Σ_b = Ω_bsv ⊕ K·Ω_iov`) — `Ω_bsv⁻¹·η_bsv` on the BSV block and `Ω_iov⁻¹·κ_g` on
/// each occasion block. The BSV-η gradient equals the gradient w.r.t. the psi-space
/// optimiser variable (a constant `mu` shift drops out), and κ is unshifted, so the
/// returned vector is directly the optimiser gradient (#439 ODE IOV).
///
/// `mult` is the subject's custom-magnitude multiplier matrix (#484/#576,
/// [`CompiledModel::ruv_obs_mult`]), computed once by the caller and shared with
/// the non-IOV inner (`analytic_eta_nll_gradient_with_schedule`) — see its doc for
/// why this is a caller-supplied parameter rather than computed here.
#[allow(clippy::too_many_arguments)]
pub(crate) fn analytic_eta_nll_gradient_iov(
    model: &CompiledModel, subject: &Subject, theta: &[f64], stacked_true: &[f64],
    omega_bsv: &crate::types::OmegaMatrix, omega_iov: &crate::types::OmegaMatrix, sigma: &[f64],
    mult: Option<&[Vec<f64>]>,
) -> Option<Vec<f64>> {
    let layout = crate::stats::stacked_layout::StackedLayout::sens_of_cached(model, subject)?;
    analytic_eta_nll_gradient_iov_frozen(
        model,
        subject,
        &layout,
        theta,
        stacked_true,
        omega_bsv,
        omega_iov,
        sigma,
        mult,
        None,
        &mut Vec::new(),
    )
}

/// [`analytic_eta_nll_gradient_iov`] of the frozen-variance objective (#1722):
/// `frozen_var_preds = Some(f₀)` (the augmented marginal's `f(η = 0, κ = 0)`) takes each
/// row's variance at `f₀[j]` with `∂V/∂(η, κ) = 0` and no `η_ruv` column; `None` is the
/// conditional gradient, bit-identical.
///
/// `layout` is the subject's
/// [`StackedLayout::sens_of`](crate::stats::stacked_layout::StackedLayout::sens_of),
/// built once per EBE search by the caller (#2037); it carries `n_eta`, the κ width and
/// the group count, so none of them is a parameter that could disagree with it.
///
/// `obs_grad_recycle` is the caller's per-subject row buffer, as in the non-IOV
/// [`analytic_eta_nll_value_gradient_with_schedule`]: the recording fills it in place, so
/// an EBE search reuses one `∂f/∂η` row per observation across its iterations (#3088).
#[allow(clippy::too_many_arguments)]
pub(crate) fn analytic_eta_nll_gradient_iov_frozen(
    model: &CompiledModel, subject: &Subject, layout: &crate::stats::stacked_layout::StackedLayout,
    theta: &[f64], stacked_true: &[f64], omega_bsv: &crate::types::OmegaMatrix,
    omega_iov: &crate::types::OmegaMatrix, sigma: &[f64], mult: Option<&[Vec<f64>]>,
    frozen_var_preds: Option<&[f64]>, obs_grad_recycle: &mut Vec<crate::sens::provider::ObsGrad>,
) -> Option<Vec<f64>> {
    analytic_eta_nll_value_gradient_iov_frozen(
        model,
        subject,
        layout,
        theta,
        stacked_true,
        omega_bsv,
        omega_iov,
        sigma,
        mult,
        frozen_var_preds,
        obs_grad_recycle,
        model.residual_cov_theta(theta),
        None,
    )
}

/// [`analytic_eta_nll_gradient_iov_frozen`] that also reports the IOV objective's **value**
/// through `extras`, from the same pass (value/gradient fusion, as
/// [`analytic_eta_nll_value_gradient_with_schedule`] does without IOV): the predictions the
/// gradient is built from are the ones `individual_nll_iov_frozen_in` scores, so the value
/// costs a few flops where the native objective re-predicts the whole subject (#3088).
/// The value is `Some(l)` only for a plain Gaussian row sum on one IOV level — no nested
/// levels, dense `R`, censored or FREM row, SDE variance or non-Gaussian record — with a
/// finite value; `None` otherwise (the caller takes the native objective there). Under
/// `frozen_var_preds` each row's variance is taken at `f₀[j]`, as the native objective does.
#[allow(clippy::too_many_arguments)]
pub(crate) fn analytic_eta_nll_value_gradient_iov_frozen(
    model: &CompiledModel, subject: &Subject, layout: &crate::stats::stacked_layout::StackedLayout,
    theta: &[f64], stacked_true: &[f64], omega_bsv: &crate::types::OmegaMatrix,
    omega_iov: &crate::types::OmegaMatrix, sigma: &[f64], mult: Option<&[Vec<f64>]>,
    frozen_var_preds: Option<&[f64]>, obs_grad_recycle: &mut Vec<crate::sens::provider::ObsGrad>,
    residual_cov: crate::stats::residual_error::ResidualCov<'_>,
    mut extras: Option<&mut PassExtras>,
) -> Option<Vec<f64>> {
    if let Some(e) = extras.as_deref_mut() {
        e.value = None;
        e.dense_m.clear();
    }
    // A record without an exact η-channel would leave its term out of the gradient: refuse
    // the subject here too, not only at the routing gate (direct callers skip that).
    if !non_gaussian_eta_grad_served(model, subject) {
        return None;
    }
    // The recording reads the per-cell `stacked_true` and returns the jet over the
    // layout's axes — the compact vector under nested levels (#1082), the stack itself
    // otherwise — so the gradient below is over the vector the EBE search moves.
    // One level: the axes are the stack itself, read in place (no copy per call).
    let axes: std::borrow::Cow<'_, [f64]> = if layout.nested().is_some() {
        std::borrow::Cow::Owned(layout.to_axes(stacked_true)?)
    } else if stacked_true.len() == layout.n_stacked() {
        std::borrow::Cow::Borrowed(stacked_true)
    } else {
        return None;
    };
    // No Gaussian rows ⇒ no Gaussian data term and nothing to record (an endpoint-only
    // subject: its inner gradient is the prior plus the non-Gaussian terms below).
    // Otherwise the recording fills the caller's buffer in place, handed back on every exit.
    let mut solve = Solve::open(
        model,
        subject,
        Some(layout),
        theta,
        sigma,
        stacked_true,
        extras.as_deref_mut(),
        obs_grad_recycle,
    )?;
    let rows = std::mem::take(&mut solve.rows);
    let mut data = DataTerm::default();
    let grad = iov_gradient_from_rows(
        model,
        subject,
        layout,
        &rows,
        (&solve, &mut data),
        theta,
        stacked_true,
        &axes,
        omega_bsv,
        omega_iov,
        sigma,
        mult,
        frozen_var_preds,
        residual_cov,
        extras.as_deref_mut(),
    );
    if solve.kept() && grad.is_some() {
        solve.rows = rows;
        solve.close(extras?, data.d_z, data.d_theta, data.value, sigma, theta.len());
    } else {
        *obs_grad_recycle = rows;
    }
    grad
}

/// The Gaussian rows' share of a [`Solve`]'s data term.
#[derive(Default)]
struct DataTerm {
    value: Option<f64>,
    d_z: Vec<f64>,
    d_theta: Vec<f64>,
}

/// The body of [`analytic_eta_nll_gradient_iov_frozen`] over the recorded rows `sens`
/// (the subject's prediction rows, then an SDE subject's EKF variance rows) and the search
/// vector `axes`, so the caller hands its row buffer back on every exit. `extras`: the
/// fused objective value (see [`analytic_eta_nll_value_gradient_iov_frozen`]) and a cross-row
/// residual's part of the search's metric.
#[allow(clippy::too_many_arguments)]
fn iov_gradient_from_rows(
    model: &CompiledModel, subject: &Subject, layout: &crate::stats::stacked_layout::StackedLayout,
    rows: &[crate::sens::provider::ObsGrad], (solve, data): (&Solve, &mut DataTerm), theta: &[f64],
    stacked_true: &[f64], axes: &[f64], omega_bsv: &crate::types::OmegaMatrix,
    omega_iov: &crate::types::OmegaMatrix, sigma: &[f64], mult: Option<&[Vec<f64>]>,
    frozen_var_preds: Option<&[f64]>, residual_cov: crate::stats::residual_error::ResidualCov<'_>,
    mut extras: Option<&mut PassExtras>,
) -> Option<Vec<f64>> {
    let n_eta = layout.n_eta();
    // An SDE subject's EKF variance rows (BSV-only filter: their κ columns are zero).
    let (sens, p_rows) = rows.split_at(rows.len().min(subject.observations.len()));
    let n_stacked = layout.n_axes();
    // IIV on residual error (`iiv_on_ruv`, #474) for IOV models: every residual variance
    // scales by `s = exp(2·η_ruv)` (η_ruv lives in the BSV block of the stacked vector),
    // so `v`/`dv_df` carry that factor and the `η_ruv` column gets the variance term
    // `Σ_j (1 − ε²/v)` — exactly the non-IOV treatment in
    // `analytic_eta_nll_gradient_with_schedule`. `residual_var_scale` returns `1.0` when
    // no `iiv_on_ruv` is declared, so a plain IOV model is unaffected. (M3-censored rows are
    // handled by the censored branch below, #580/#591.)
    // Only pay the `exp(2·η_ruv)` scaling + the `η_ruv` column when `iiv_on_ruv` is
    // active; a plain IOV model runs the original op count (no per-obs ×1.0 multiplies
    // and no residual-eta accumulation — #474 review).
    let ruv_idx = model.residual_error_eta.filter(|_| frozen_var_preds.is_none());
    let ruv_active = ruv_idx.is_some();
    let ruv_scale = if ruv_active { model.residual_var_scale(stacked_true) } else { 1.0 };
    // M3 BLOQ + IOV (#580): a censored row's data term is `−logΦ(z)`, matching
    // `individual_nll_iov`'s `−2·m3_logcdf` (the inner objective `find_ebe_iov`
    // minimises). `residual_inner_obs` emits its `h·m` f-coefficient over the stacked
    // Jacobian, so the EBE minimises the same censored objective. The triple
    // M3 + IOV + `iiv_on_ruv` is analytic too (#591): on a censored row with
    // `ruv_active`, `residual_inner_obs` also returns the `h·z` residual-eta column
    // (the `η_ruv` index lives in the BSV block of the stacked vector). The ODE triple is
    // analytic as well (#486/#623) — every `iiv_on_ruv` combination is served.
    let m3 = matches!(model.bloq_in_force(), crate::types::BloqMethod::M3);
    // #658: per-observation residual endpoint keys (covariate selector or CMT).
    let err_keys = model.error_spec.obs_keys(subject);
    // A FREM covariate row has its own variance (`EPSCOV`), no slope of it in `f` and no
    // `iiv_on_ruv` scale, as in the pass without occasions and in the objective
    // (`individual_nll_iov_frozen_in`), which scores a subject with such rows row by row.
    let frem_ov = crate::stats::likelihood::build_frem_r_override(
        model.frem_config.as_ref(),
        &subject.fremtype,
        sigma,
    );
    let coupled = residual_cov.is_dense()
        && iov_inner_residual_correlation(model, subject)
        && !subject.fremtype.iter().any(|&ft| ft > 0);
    // Censored rows are scored one by one, beside the coupled ones.
    if coupled && model.bloq_in_force().has_censored_row(&subject.cens) {
        return None;
    }
    let mut grad = if coupled && !sens.is_empty() {
        dense_residual_data_gradient(
            model,
            subject,
            stacked_true,
            sigma,
            residual_cov,
            sens,
            p_rows,
            (solve, &mut data.d_theta),
            mult,
            err_keys.as_ref(),
            n_stacked,
            frozen_var_preds,
            extras.as_deref_mut().map(|e| &mut e.dense_m),
        )?
    } else {
        vec![0.0_f64; n_stacked]
    };
    let mut ruv_grad = 0.0_f64;
    // The value is scored only where `individual_nll_iov_frozen_in` is a plain Gaussian row
    // sum over these predictions (see `analytic_eta_nll_value_gradient_iov_frozen`).
    let value_ok = extras.is_some()
        && !residual_cov.is_dense()
        && layout.nested().is_none()
        && p_rows.is_empty()
        && !model.is_sde()
        && !model.bloq_in_force().has_censored_row(&subject.cens)
        && !subject.fremtype.iter().any(|&ft| ft > 0)
        && subject.obs_records.is_empty()
        && !model.residual_cov_theta(theta).is_dense()
        && omega_bsv.log_det.is_finite()
        && omega_iov.log_det.is_finite();
    let mut data_rows = crate::stats::residual_error::GaussianRows::default();
    let plain = mult.is_none() && !model.residual_is_dense();
    let mut variances = RowVariances::new(&model.error_spec, sigma, plain);
    let mut w = solve.weights(if coupled { 0 } else { rows.len() });
    for (j, obs) in sens.iter().enumerate().filter(|_| !coupled) {
        if let Some(v) = frem_ov.as_ref().and_then(|o| o.get(j)).and_then(|x| *x) {
            let e = subject.observations[j] - obs.f;
            solve.weigh(&mut w, j, -e / v, obs, &mut grad);
            data_rows.add(e, v);
            continue;
        }
        let cens = if m3 { subject.cens.get(j).copied().unwrap_or(0) } else { 0 };
        // The residual logic is shared with the non-IOV inner via `residual_inner_obs`
        // so the two cannot drift (Gaussian coef + `1 − ε²/v`, or the M3-censored `h·m`).
        // The signed `cens` makes right-censored rows use the upper tail.
        let p = p_rows.get(j);
        let (coef, ruv_term, coef_p, v) = residual_inner_obs(
            model,
            err_keys[j],
            subject.observations[j],
            obs.f,
            sigma,
            mult.and_then(|m| m.get(j)).map(|v| v.as_slice()),
            ruv_scale,
            ruv_active,
            cens,
            frozen_var_preds.map(|f0| f0[j]),
            p.map_or(0.0, |p| p.f),
            variances.at(err_keys[j]),
        )?;
        solve.weigh(&mut w, j, coef, obs, &mut grad);
        if let Some(p) = p {
            solve.weigh(&mut w, sens.len() + j, coef_p, p, &mut grad);
        }
        ruv_grad += ruv_term; // 0 unless `iiv_on_ruv`
        if value_ok || solve.kept() {
            // `individual_nll_iov_frozen_in`'s row term, the same expression: the variance at
            // `f₀[j]` under a frozen variance (where `ruv_scale` is 1, as there).
            data_rows.add(subject.observations[j] - obs.f, v);
        }
    }
    if !coupled {
        data.d_theta = solve.pull(&w, &mut grad)?;
    }
    if let Some(r) = ruv_idx {
        grad[r] += ruv_grad;
    }
    if solve.kept() {
        data.d_z = grad;
        data.value = (!coupled && !m3).then(|| 0.5 * data_rows.total());
        return Some(Vec::new());
    }
    // The non-Gaussian data terms (TTE, binary, CTMM), at 1× as in the objective. Their
    // expressions read only the BSV η (a κ is rejected in an endpoint at parse), which
    // leads the stacked vector, so the whole term lands in the BSV block.
    if subject_has_survival_records(subject) {
        let g = non_gaussian_eta_grad(model, subject, theta, &stacked_true[..n_eta])?;
        for (acc, gi) in grad.iter_mut().zip(&g) {
            *acc += gi;
        }
    }
    // Prior: block-diagonal Σ_b⁻¹·b. BSV block Ω_bsv⁻¹·η_bsv, each κ block Ω_L⁻¹·κ_g —
    // one block per occasion group (the κ-variance shared across occasions, SAME), or under
    // nested levels one per group of each level, `Ω_L` the rows and columns of its κs.
    // Each block's product is read straight off the inverse, with no submatrix or vector
    // copied out per call (#3088); the sum runs in the column order of a matrix product.
    add_block_prior(&mut grad, &omega_bsv.inv, 0..n_eta, 0, axes);
    if layout.nested().is_some() {
        for (ks, base) in layout.kappa_blocks() {
            add_block_prior(&mut grad, &omega_iov.inv, ks.iter().copied(), base, axes);
        }
    } else {
        for g in 0..layout.n_groups() {
            let base = layout.kappa_offset(g);
            add_block_prior(&mut grad, &omega_iov.inv, 0..layout.n_kappa(), base, axes);
        }
    }
    // #1716: each density group's `½∇c`: the BSV groups against `Ω⁻¹`, each κ group in every
    // block of the layout that holds it against that block of `Ω_IOV⁻¹`.
    let eta_density = crate::stats::eta_density::add_half_grad;
    eta_density(&model.eta_densities, &axes[..n_eta], &omega_bsv.inv, theta, &mut grad[..n_eta]);
    if !model.kappa_densities.is_empty() {
        for (ks, base) in layout.kappa_blocks() {
            let w = ks.len();
            let groups = crate::stats::eta_density::layout_groups(model, &[(ks.clone(), 0)]);
            let inv = omega_iov.inv.select_rows(&ks).select_columns(&ks);
            let local = &groups[model.eta_densities.len()..];
            eta_density(local, &axes[base..base + w], &inv, theta, &mut grad[base..base + w]);
        }
    }
    if let Some(out) = extras.filter(|_| value_ok) {
        // `½(ηᵀΩ⁻¹η + log|Ω| + Σ_g κ_gᵀΩ_IOV⁻¹κ_g + K·log|Ω_IOV| + data)`, the native order,
        // each prior with its density correction (#1716) where `individual_nll_iov` adds it.
        let quad = crate::stats::likelihood::quad_form;
        let density = crate::stats::eta_density::correction;
        let mut eta_prior = quad(&omega_bsv.inv, &stacked_true[..n_eta]);
        if !model.eta_densities.is_empty() {
            eta_prior +=
                density(&model.eta_densities, &stacked_true[..n_eta], &omega_bsv.inv, theta);
        }
        let mut kappa_prior = 0.0;
        for g in 0..layout.n_groups() {
            let kap = &axes[layout.kappa_offset(g)..layout.kappa_offset(g) + layout.n_kappa()];
            kappa_prior += quad(&omega_iov.inv, kap);
            if !model.kappa_densities.is_empty() {
                kappa_prior += density(&model.kappa_densities, kap, &omega_iov.inv, theta);
            }
        }
        let nll = 0.5
            * (eta_prior
                + omega_bsv.log_det
                + kappa_prior
                + (layout.n_groups() as f64) * omega_iov.log_det
                + data_rows.total());
        out.value = nll.is_finite().then_some(nll);
    }
    Some(grad)
}

/// `grad[base..base + w] += A·x[base..base + w]` with `A` the rows and columns `idx` of
/// `inv` (`w = idx.len()`): one block of the block-diagonal stacked prior.
fn add_block_prior(
    grad: &mut [f64], inv: &DMatrix<f64>, idx: impl Iterator<Item = usize> + Clone, base: usize,
    x: &[f64],
) {
    for (c, r) in idx.clone().enumerate() {
        let mut acc = 0.0;
        for (d, s) in idx.clone().enumerate() {
            acc += inv[(r, s)] * x[base + d];
        }
        grad[base + c] += acc;
    }
}

/// Build the diagonal inner-BFGS preconditioner (the search `H0`) for a subject.
///
/// FREM models (issue #406): `Some(diag)` with `diag[i]` ≈ the posterior variance
/// of `etaᵢ`, `1 / (Ω⁻¹ᵢᵢ + dataᵢ)`. `dataᵢ` accumulates the analytic precision of
/// each FREM covariate pseudo-observation that maps to `etaᵢ` (prediction = TV+eta,
/// so the Jacobian is 1 and the row contributes `1/R` with `R = EPSCOV²`); PK /
/// non-covariate dims have `dataᵢ = 0` and fall back to `1/Ω⁻¹ᵢᵢ`.
///
/// General FOCE/FOCEI models: `Some(1/Ω⁻¹ᵢᵢ)` — the prior conditional scale per η,
/// so a correlated or multi-scale Ω does not mis-scale the search. `None` only when
/// Ω⁻¹ has no usable diagonal (→ identity `H0`).
///
/// This preconditioner is the BFGS `H0` only. Whether it also drives the
/// convergence *test* is decided by the caller (`find_ebe`): FREM uses it for both
/// (raw L2 never reaches `tol` there); general fits stop on raw L2, so `H0` changes
/// only the path to the mode, not the converged EBE.
fn build_inner_preconditioner(
    model: &CompiledModel, subject: &Subject, params: &ModelParameters, n_eta: usize,
) -> Option<Vec<f64>> {
    if let Some(fc) = model.frem_config.as_ref() {
        return preconditioner_from_parts(
            fc,
            &subject.fremtype,
            &params.omega.inv,
            &params.sigma.values,
            n_eta,
        );
    }
    // General FOCE/FOCEI: scale each inner BFGS dimension by its prior conditional
    // variance `1/Ω⁻¹ᵢᵢ`, so a correlated or multi-scale Ω does not mis-scale the
    // identity-H0 search. UVM's block Ω, for example, gives η_V2 ≈ 8× the scale of
    // η_CL; with H0 = I that direction is mis-stepped and BFGS spends extra
    // iterations learning the curvature. Same diagonal mechanism the FREM path
    // uses, minus the covariate pseudo-obs precision (not cheaply available per-η
    // here). `find_ebe` keeps the raw-L2 stop test for this path, so the H0 only
    // changes the path to the mode — the converged EBE is unchanged.
    inner_preconditioner_from_omega(&params.omega.inv, n_eta)
}

/// Diagonal inner-BFGS preconditioner `precondᵢ = 1/Ω⁻¹ᵢᵢ` for general
/// (non-FREM) FOCE/FOCEI fits. Split out for unit testing.
fn inner_preconditioner_from_omega(omega_inv: &DMatrix<f64>, n_eta: usize) -> Option<Vec<f64>> {
    if n_eta == 0 {
        return None;
    }
    // Ω⁻¹ is the n_eta×n_eta BSV inverse; the loop indexes its diagonal to n_eta.
    debug_assert!(
        omega_inv.nrows() >= n_eta,
        "Ω⁻¹ ({}×{}) smaller than n_eta ({n_eta})",
        omega_inv.nrows(),
        omega_inv.ncols()
    );
    let mut precond = vec![1.0_f64; n_eta];
    let mut usable = false;
    for (i, p) in precond.iter_mut().enumerate() {
        let d = omega_inv[(i, i)];
        if d.is_finite() && d > 0.0 {
            *p = 1.0 / d;
            usable = true;
        }
    }
    usable.then_some(precond)
}

/// Pure core of [`build_inner_preconditioner`] (no `CompiledModel`/`Subject`
/// dependency, so it is unit-testable in isolation). See that function for the
/// rationale; `omega_inv` is Ω⁻¹ and `sigma` the σ values.
fn preconditioner_from_parts(
    fc: &FremConfig, fremtype: &[u16], omega_inv: &DMatrix<f64>, sigma: &[f64], n_eta: usize,
) -> Option<Vec<f64>> {
    if n_eta == 0 {
        return None;
    }
    let r_cov = {
        let s = sigma[fc.covariate_sigma_index];
        let v = s * s;
        if v > 1e-12 {
            v
        } else {
            1e-12
        }
    };
    let inv_r = 1.0 / r_cov;
    let mut data_prec = vec![0.0_f64; n_eta];
    for &ft in fremtype.iter() {
        if ft > 0 {
            if let Some(&(_theta_idx, eta_idx)) = fc.fremtype_to_indices.get(&ft) {
                if eta_idx < n_eta {
                    data_prec[eta_idx] += inv_r;
                }
            }
        }
    }
    let mut precond = vec![1.0_f64; n_eta];
    for (i, p) in precond.iter_mut().enumerate() {
        let prec = omega_inv[(i, i)].max(0.0) + data_prec[i];
        if prec > 0.0 {
            *p = 1.0 / prec;
        }
    }
    Some(precond)
}

/// Inverse of an analytic Hessian seed through a Cholesky solve, or `None` when there is
/// no seed, it is mis-shaped, not SPD (the exact Laplace `h_inner` routinely is not, away
/// from the mode), or its inverse is non-finite. `None` means "the seed was **not**
/// applied", and [`dense_bfgs_core`] keys both the metric *and* the historical `1/gnorm`
/// first-step scaling on that — a rejected seed must reproduce the unseeded solve exactly,
/// not an unscaled identity step.
fn seed_h_inv(n: usize, hessian_seed: Option<&DMatrix<f64>>) -> Option<DMatrix<f64>> {
    let h = hessian_seed?;
    if h.nrows() != n || h.ncols() != n {
        return None;
    }
    let solved = h.clone().cholesky()?.solve(&DMatrix::identity(n, n));
    solved.iter().all(|v| v.is_finite()).then_some(solved)
}

/// The factor that brings a step from the **identity** `H₀` to O(1) length: `1/‖g‖` when
/// `gnorm > 1`, else 1 (below that, `1/‖g‖` would *lengthen* the step). Dense BFGS's first
/// iterate has applied it since #406; since #2093 L-BFGS's empty-history direction and its
/// steepest-descent fallback do too (#2099). A preconditioned start is bounded by
/// [`cap_curvature_free_step`] instead: a scalar rescaling of `diag(Ω)` keeps its length
/// right only along the axis that dominates ‖g‖ and shrinks every other one.
fn h0_step_scale(gnorm: f64) -> f64 {
    if gnorm > 1.0 {
        1.0 / gnorm
    } else {
        1.0
    }
}

/// Bounds a step taken from the **preconditioned** curvature-free metric (`d = −diag(p)·g`,
/// or its L-BFGS / steepest-descent-reset equivalents) to the runaway region's radius in
/// that metric: `√(Σ dᵢ²/pᵢ) ≤ √(RUNAWAY_EBE_MAHA_PER_ETA · n)`, which with `p = diag(Ω)`
/// is 10√n prior SDs — the ball outside which the #958 guard already treats an EBE as a
/// runaway. The step's per-axis shape, which the preconditioner gets right, is kept; only
/// its length is shortened, and only when it would leave that ball, so an ordinary start is
/// untouched.
///
/// Why: since #464 every FOCE/FOCEI inner solve is Ω-preconditioned, and the first step
/// `−Ω·g` has the gradient's magnitude (#2080). On a steep start — an observation on the
/// proportional-variance floor, ‖g‖ ~ 1e12 — it lands thousands of prior SDs out:
/// `examples/warfarin_ode_lagtime.ferx` put η_LAG at −800, and #2093's exact gradient then
/// followed a real descent to `KA = e^42`, where every ODE solve is stiff (1.0–1.7 s per
/// subject). Rescaling the whole metric by `1/‖g‖` fixed that but shrank a stiff second
/// axis 20× too small on a flip-flop subject, which then stalled at ‖∇‖ = 1.1.
fn cap_curvature_free_step(d: &mut [f64], precond: Option<&[f64]>) {
    let Some(p) = precond else {
        return;
    };
    let m: f64 = d.iter().zip(p).map(|(di, pi)| if *pi > 0.0 { di * di / pi } else { 0.0 }).sum();
    let r2 = RUNAWAY_EBE_MAHA_PER_ETA * d.len() as f64;
    if m.is_finite() && m > r2 {
        let k = (r2 / m).sqrt();
        d.iter_mut().for_each(|di| *di *= k);
    }
}

/// Initial inverse-Hessian for the inner BFGS: the accepted analytic seed inverse when
/// [`seed_h_inv`] produced one, else `diag(precond)` when a preconditioner is supplied,
/// else identity.
fn init_h_inv(n: usize, precond: Option<&[f64]>, seed_inv: Option<&DMatrix<f64>>) -> DMatrix<f64> {
    if let Some(inv) = seed_inv {
        return inv.clone();
    }
    match precond {
        Some(p) => DMatrix::from_diagonal(&DVector::from_column_slice(p)),
        None => DMatrix::identity(n, n),
    }
}

/// Convergence metric. With a preconditioner the natural stopping test is the
/// preconditioned (≈ Newton-decrement) norm `√(Σ gᵢ²·precondᵢ)`, which is
/// commensurate across the multi-scale dimensions; the raw L2 norm would be
/// dominated by the sharp covariate dims and never fall below `tol`.
fn grad_norm_metric(g: &[f64], precond: Option<&[f64]>) -> f64 {
    match precond {
        Some(p) => g.iter().zip(p.iter()).map(|(&gi, &pi)| gi * gi * pi).sum::<f64>().sqrt(),
        None => g.iter().map(|&gi| gi * gi).sum::<f64>().sqrt(),
    }
}

fn certifies_analytic_partial(grad_norm: f64, requested_tol: f64) -> bool {
    grad_norm.is_finite() && grad_norm <= requested_tol
}

/// Whether to take the L-BFGS path for inner dimension `n` under the current
/// [`inner_optimizer_mode`]. `Auto` consults the [`INNER_LBFGS_MIN_DIM`] threshold where the
/// search has no structured metric (`metric`, [`serves_metric`]), which only the dense driver takes:
/// with it a search is a few steps long whatever `n`, and a step's gradient, not its `n×n`
/// algebra, is what a fit pays for (105 G instructions against 23 G at `n = 33`, 313 G against
/// 160 G at `n = 63`, FOCEI with 10 and 20 occasions). An explicit `Bfgs`/`Lbfgs` pins it; `NelderMead` is handled by the callers
/// before this is reached (it ignores the gradient).
fn inner_use_lbfgs(n: usize, metric: bool) -> bool {
    use crate::types::InnerOptimizer::*;
    match inner_optimizer_mode() {
        Auto => !metric && n >= INNER_LBFGS_MIN_DIM,
        Lbfgs => true,
        // Bfgs and NelderMead never take the L-BFGS branch (NelderMead is dispatched
        // earlier); Bfgs forces dense.
        _ => false,
    }
}

/// How one inner minimisation ended. The same value is what a candidate swap carries into
/// the incumbent (`ebe_exit = exit`), so whether the returned point converged and whether
/// the certificate moved a Nelder–Mead stop cannot come from two different points.
///
/// The gradient drivers ([`dense_bfgs_run`] / [`lbfgs_run`]) return `Converged`, `Stuck` or
/// `Failed`; [`dense_bfgs_core`] / [`lbfgs_core`] fold that to a bool.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum InnerExit {
    /// Not certified: no acceptable step, or `max_iter` spent.
    Failed,
    /// Certified where the search stopped: the gradient norm under `tol`, an ODE objective's
    /// stall stop at its noise floor, or a Nelder–Mead stop the certificate accepted as given.
    Converged,
    /// `inner_optimizer = nelder_mead` only: Nelder–Mead's stop was not a mode, and the
    /// certificate's gradient steps moved it to a certified one (#2571).
    NmMoved,
    /// `Converged` by the objective-stall stop at a raw ‖∇f‖ ≥ `STALL_GNORM` that no stall escape
    /// checked (#3205). Converged, and named in `W_EBE_NOT_STATIONARY`.
    KinkStall,
    /// [`exact_search_stuck`]: accepted steps no longer move an exact objective or its
    /// gradient. Unconverged, but the one exit where the end point may be at its mode with the
    /// last decrease below the objective's resolution — see [`certified_stuck_partial`] (#2497).
    Stuck,
}

impl InnerExit {
    fn certified(ok: bool) -> Self {
        if ok {
            Self::Converged
        } else {
            Self::Failed
        }
    }

    fn converged(self) -> bool {
        matches!(self, Self::Converged | Self::NmMoved | Self::KinkStall)
    }

    /// Whether the end point is certified as a mode: converged, and not by a stall at a large
    /// gradient ([`Self::KinkStall`]).
    fn is_mode(self) -> bool {
        matches!(self, Self::Converged | Self::NmMoved)
    }
}

/// Inner EBE minimization with an externally-provided gradient (analytic
/// sensitivities or AD). Fit-scoped dispatch (dense BFGS / L-BFGS / Nelder–Mead). The
/// `NelderMead` mode searches without the gradient but certifies its end point with it
/// ([`FallbackCertifier::certify_moved`]), so `Converged` / `NmMoved` mean a stationary
/// point under every `inner_optimizer` (#2557, #2571).
#[allow(clippy::too_many_arguments)]
pub(super) fn inner_minimize_with_grad(
    obj: &dyn Fn(&[f64]) -> f64, prime: Option<&PrimeFn<'_>>, grad: &dyn Fn(&[f64]) -> Vec<f64>,
    x: &mut [f64], n: usize, max_iter: usize, tol: f64, precond: Option<&[f64]>,
    hessian_seed: Option<&DMatrix<f64>>, stop_precond: Option<&[f64]>,
    stall_at: &dyn Fn(&[f64]) -> bool, short_line_search: bool, allow_kink_escape: bool,
    metric: Option<Metric<'_, '_>>,
) -> InnerExit {
    inner_minimize_with_prime(
        obj,
        // A plain secondary descent starts far off and rejects many full steps, whose gradients the
        // fused trial would have taken for nothing. L-BFGS is plain whatever metric is served.
        prime.filter(|_| metric.is_some() && !inner_use_lbfgs(n, true)),
        grad,
        x,
        n,
        max_iter,
        tol,
        precond,
        hessian_seed,
        stop_precond,
        stall_at,
        short_line_search,
        &|| false,
        allow_kink_escape,
        metric,
    )
}

/// A fused value-and-gradient evaluation of the inner objective, as the line search sees it:
/// `prime(x)` scores `x` with the pass that also produces `∇f(x)`, stores that gradient where
/// the driver's `grad` closure finds it (keyed by the exact bits of `x`, so a stale entry can
/// never be returned for another point), and returns `f(x)`; `None` where the pass cannot
/// serve `x` (the caller scores it with `obj` instead). It exists so the point a step lands on
/// costs ONE pass for its value and its gradient together, instead of one for each.
type PrimeFn<'a> = dyn Fn(&[f64]) -> Option<f64> + 'a;

/// [`inner_minimize_with_grad`] with a fused value-and-gradient evaluation ([`PrimeFn`]).
#[allow(clippy::too_many_arguments)]
fn inner_minimize_with_prime(
    obj: &dyn Fn(&[f64]) -> f64, prime: Option<&PrimeFn<'_>>, grad: &dyn Fn(&[f64]) -> Vec<f64>,
    x: &mut [f64], n: usize, max_iter: usize, tol: f64, precond: Option<&[f64]>,
    hessian_seed: Option<&DMatrix<f64>>, stop_precond: Option<&[f64]>,
    stall_at: &dyn Fn(&[f64]) -> bool, short_line_search: bool, exact_grad: &GradExact<'_>,
    allow_kink_escape: bool, metric: Option<Metric<'_, '_>>,
) -> InnerExit {
    if matches!(inner_optimizer_mode(), crate::types::InnerOptimizer::NelderMead) {
        // NM's simplex-spread exit is its stopping rule, not a certificate (#1527): measured
        // under `inner_optimizer = nelder_mead`, every cold EBE across twelve bundled examples
        // reported converged, 108 of 177 at a gradient norm above 1e-3 (up to 12.4 on
        // `schnider`). Certify the end point as the fallback does, whatever NM's own flag.
        nelder_mead_minimize(obj, x, n, max_iter, tol);
        // Not test 4: a point it would accept fails here, and the solve that keeps the point
        // certifies it (`argmin_inner_fallback`, `FallbackCertifier::certify_adopted`).
        let may_kink = false;
        let cert =
            FallbackCertifier { grad, precond, stop_precond, stall_at, may_kink, n, max_iter, tol };
        let mut end = x.to_vec();
        let exit = match cert.certify_moved(obj, &mut end) {
            None => InnerExit::Failed,
            Some(Certified::AsGiven) => InnerExit::Converged,
            Some(Certified::Moved) => InnerExit::NmMoved,
        };
        x.copy_from_slice(&end);
        return exit;
    }
    let exit = if inner_use_lbfgs(n, metric.is_some()) {
        lbfgs_run(
            obj,
            prime,
            grad,
            x,
            n,
            max_iter,
            tol,
            precond,
            stop_precond,
            stall_at,
            short_line_search,
            exact_grad,
            allow_kink_escape,
        )
    } else {
        dense_bfgs_run(
            obj,
            prime,
            grad,
            x,
            n,
            max_iter,
            tol,
            precond,
            hessian_seed,
            stop_precond,
            stall_at,
            short_line_search,
            exact_grad,
            allow_kink_escape,
            metric,
        )
    };
    #[cfg(test)]
    if exit == InnerExit::Stuck {
        STUCK_EXITS.with(|c| c.set(c.get() + 1));
    }
    exit
}

/// Shared L-BFGS driver: two-loop direction + backtracking line search, bounded
/// `(s, y, ρ)` history. `grad` supplies the gradient (FD or AD).
#[allow(clippy::too_many_arguments)]
fn lbfgs_core(
    obj: &dyn Fn(&[f64]) -> f64, grad: &dyn Fn(&[f64]) -> Vec<f64>, x: &mut [f64], n: usize,
    max_iter: usize, tol: f64, precond: Option<&[f64]>, stop_precond: Option<&[f64]>,
    stall_at: &dyn Fn(&[f64]) -> bool, short_line_search: bool,
) -> bool {
    // The fallback certifier's polish is a generic recovery primitive used far outside the
    // primary search (covariance, SIR, profile): no kink escape here (#3159 review).
    lbfgs_run(
        obj,
        None,
        grad,
        x,
        n,
        max_iter,
        tol,
        precond,
        stop_precond,
        stall_at,
        short_line_search,
        &|| false,
        false,
    )
    .converged()
}

/// [`lbfgs_core`], reporting how the search ended ([`InnerExit`]).
#[allow(clippy::too_many_arguments)]
fn lbfgs_run(
    obj: &dyn Fn(&[f64]) -> f64, prime: Option<&PrimeFn<'_>>, grad: &dyn Fn(&[f64]) -> Vec<f64>,
    x: &mut [f64], n: usize, max_iter: usize, tol: f64, precond: Option<&[f64]>,
    stop_precond: Option<&[f64]>, stall_at: &dyn Fn(&[f64]) -> bool, short_line_search: bool,
    exact_grad: &GradExact<'_>, allow_kink_escape: bool,
) -> InnerExit {
    let mut s_hist: Vec<Vec<f64>> = Vec::new();
    let mut y_hist: Vec<Vec<f64>> = Vec::new();
    let mut rho_hist: Vec<f64> = Vec::new();
    let mut g = grad(x);
    let mut f_cur = obj(x);
    let mut line_search_point = vec![0.0; n];
    // Objective-stall convergence (see [`objective_stalled`] / [`INNER_FTOL_REL`]): for ODE
    // objectives whose gradient norm is floored above `tol` by solver noise, a search that
    // reached the mode declares convergence rather than spinning to `max_iter`. Gated on
    // `enable_stall` (ODE only) and on the gradient having *plateaued* (`best_gnorm`).
    let mut stall = 0u32;
    // Accepted non-moves in a row ([`exact_search_stuck`], #2497).
    let mut non_moves = NonMoveStreak::default();
    // Kink escapes this solve has attempted ([`kink::stall_escape`], #3159).
    let mut escapes = 0usize;
    let mut best_gnorm = f64::INFINITY;
    // The regime is a property of the *iterate*, not of the start point (#1521 review): a
    // transit/IG subject can begin inside the closed form's domain and cross the flip-flop
    // abscissa partway through the search, at which point its objective becomes an RK45
    // integration and picks up the solver's noise floor. `stall_at` is therefore evaluated
    // at the start point and at every accepted point, and **latched** monotonically rather
    // than read fresh. The accepted point's value is in place before that step's curvature
    // pair is judged ([`curvature_pair_accepted`]), so a step that lands on the twin has its
    // noise-floored `y` judged as an ODE pair (#2280 review); the stall stop of that same step
    // still reads the latch from before it.
    //
    // Latched, not per-iterate, because everything the stall criterion reads is *history*:
    // `stall` counts consecutive flat steps and `best_gnorm` is the best norm seen, so once
    // any evaluated iterate has been on the twin that accumulated state carries the noise
    // floor whether or not the current point happens to be back in domain. A fresh read
    // would disarm the stop on exactly the iteration that re-enters the closed form while
    // the counter feeding it is still noise-derived, and would let the flag flicker along a
    // line search. The latch is monotone, so the answer does not depend on which side the
    // solve started.
    //
    // Cost: one `pk_param_fn` evaluation and a scalar compare per iteration, and only for a
    // closed-form transit/IG model that carries a twin — `effective_model_for_eval` returns
    // the structural model by reference for everything else, and `AbsorptionTwin::built` is
    // a field read, not a rebuild.
    let mut enable_stall = stall_at(x);

    for _iter in 0..max_iter {
        // Stopping metric. `stop_precond` is `Some` only for FREM, where the raw
        // L2 norm would be dominated by the sharp covariate pseudo-obs dims and
        // never fall below `tol` (issue #406), so the preconditioned (≈ Newton-
        // decrement) norm is required. For general fits `stop_precond` is `None`
        // → raw L2, so the converged EBE is independent of the `precond` H0 used
        // to accelerate the search above.
        let gnorm = grad_norm_metric(&g, stop_precond);
        if gnorm < tol {
            return InnerExit::Converged;
        }
        // Has the gradient norm meaningfully improved on the best seen? (Plateau guard.)
        let gnorm_improving = gnorm < best_gnorm * (1.0 - INNER_FTOL_GNORM_PLATEAU);
        if gnorm < best_gnorm {
            best_gnorm = gnorm;
        }

        let mut d = lbfgs_direction(&g, &s_hist, &y_hist, &rho_hist, n, precond);
        // With no curvature pair yet the direction is `−H₀·g` alone: bound it like any
        // curvature-free start (#2099).
        let bound_curvature_free = |d: &mut Vec<f64>| match precond {
            Some(_) => cap_curvature_free_step(d, precond),
            None => {
                let k = h0_step_scale(gnorm);
                d.iter_mut().for_each(|di| *di *= k);
            }
        };
        if s_hist.is_empty() {
            bound_curvature_free(&mut d);
        }
        // Guard against a non-descent direction (e.g. after a bad curvature
        // pair) by falling back to (preconditioned) steepest descent, bounded the same way.
        let dg: f64 = d.iter().zip(g.iter()).map(|(di, gi)| di * gi).sum();
        if dg >= 0.0 {
            d = match precond {
                Some(p) => g.iter().zip(p).map(|(gi, pi)| -gi * pi).collect(),
                None => g.iter().map(|gi| -gi).collect(),
            };
            bound_curvature_free(&mut d);
        }

        let (alpha, f_new, mut verified_g) = match choose_step(
            obj,
            prime,
            grad,
            x,
            &d,
            &g,
            f_cur,
            stop_precond,
            enable_stall,
            exact_grad,
            gnorm_improving,
            &mut line_search_point,
            short_line_search,
        ) {
            StepChoice::Step { alpha, f_new, g_new } => (alpha, f_new, g_new),
            StepChoice::ConvergedAtFloor => return InnerExit::Converged,
            StepChoice::Failed => return InnerExit::Failed,
        };
        // Stall only for ODE objectives, and only once the gradient has plateaued (no
        // longer improving) — see [`INNER_FTOL_REL`]. `objective_stalled` is always called
        // so the flat-step counter stays accurate; the plateau/ODE gates only decide
        // whether a reached count converts to convergence.
        let obj_flat = objective_stalled(f_cur, f_new, &mut stall);
        let stalled = enable_stall && obj_flat && !gnorm_improving;
        let f_old = f_cur;
        f_cur = f_new;

        let s: Vec<f64> = (0..n).map(|i| alpha * d[i]).collect();
        for i in 0..n {
            x[i] += s[i];
        }
        if stalled {
            // A stall at a kink is not a minimum unless the gradients around it say so (#3159).
            // Only with a gradient this solve already trusts to be exact: `stall_escape` reads
            // the same `grad` closure, and on an FD-gradient ODE objective its samples carry
            // the same solver noise `enable_stall` exists to tolerate — a model with no kink,
            // forced to `gradient = fd`, moved OFV -442.3578 to -438.8685 on a measured
            // example before this gate (#3159 review). `allow_kink_escape` is the caller's
            // `analytic_inner_grad_supported` / `analytic_iov_inner_supported` verdict, and `inner_kick`.
            // A large-gradient stall no escape looked at is flagged (#3205): none ran (an FD
            // gradient, a kink-free model, the escapes spent), it declined on a small step-from
            // gradient without reading ∇f(x), or its samples were not finite.
            let mut checked = false;
            if allow_kink_escape && escapes < kink::MAX_STALL_ESCAPES {
                escapes += 1;
                match kink::stall_escape(obj, grad, x, f_cur, &g) {
                    kink::Stall::Escape(e) => {
                        x.copy_from_slice(&e.x);
                        f_cur = e.f;
                        g = e.g;
                        s_hist.clear();
                        y_hist.clear();
                        rho_hist.clear();
                        stall = 0;
                        best_gnorm = f64::INFINITY;
                        continue;
                    }
                    kink::Stall::Clean => checked = true,
                    kink::Stall::Unchecked => {}
                }
            }
            // The gradient at the stalled point, as `stall_escape` reads it, not the previous one;
            // taken only when no escape checked the stall.
            return if !checked
                && l2_norm(&verified_g.take().unwrap_or_else(|| grad(x))) >= kink::STALL_GNORM
            {
                InnerExit::KinkStall
            } else {
                InnerExit::Converged
            };
        }
        enable_stall = enable_stall || stall_at(x);

        let g_new = verified_g.take().unwrap_or_else(|| grad(x));
        if exact_search_stuck(enable_stall, f_old, f_new, &g, &g_new, &s, x, &mut non_moves) {
            return InnerExit::Stuck;
        }
        let y: Vec<f64> = (0..n).map(|i| g_new[i] - g[i]).collect();

        let sy: f64 = s.iter().zip(y.iter()).map(|(si, yi)| si * yi).sum();
        if curvature_pair_accepted(sy, l2_norm(&s), l2_norm(&y), enable_stall) {
            if s_hist.len() == LBFGS_MEMORY {
                s_hist.remove(0);
                y_hist.remove(0);
                rho_hist.remove(0);
            }
            rho_hist.push(1.0 / sy);
            s_hist.push(s);
            y_hist.push(y);
        }

        crate::scratch::give(std::mem::replace(&mut g, g_new));
    }

    InnerExit::Failed
}

/// The dense BFGS update's operands, held for one solve (#1564): `ρs`, `ρy`, `yᵀ`, `sᵀ`,
/// the two outer products, `I − ρsyᵀ`, `I − ρysᵀ` and their product with `H`.
struct BfgsUpdateBuffers {
    rs: DVector<f64>,
    ry: DVector<f64>,
    yt: nalgebra::RowDVector<f64>,
    st: nalgebra::RowDVector<f64>,
    outer_a: DMatrix<f64>,
    outer_b: DMatrix<f64>,
    left: DMatrix<f64>,
    right: DMatrix<f64>,
    t: DMatrix<f64>,
}

impl BfgsUpdateBuffers {
    fn new(n: usize) -> Self {
        BfgsUpdateBuffers {
            rs: DVector::zeros(n),
            ry: DVector::zeros(n),
            yt: nalgebra::RowDVector::zeros(n),
            st: nalgebra::RowDVector::zeros(n),
            outer_a: DMatrix::zeros(n, n),
            outer_b: DMatrix::zeros(n, n),
            left: DMatrix::zeros(n, n),
            right: DMatrix::zeros(n, n),
            t: DMatrix::zeros(n, n),
        }
    }
}

/// The dense BFGS update of an inverse Hessian. The operand matrices are for the widths whose
/// products `nalgebra` hands to `matrixmultiply` (see [`bfgs_update_small`]); a narrower solve
/// updates in place.
struct BfgsUpdate(Option<(DMatrix<f64>, BfgsUpdateBuffers)>);

impl BfgsUpdate {
    fn new(n: usize) -> Self {
        Self(bfgs_uses_buffers(n).then(|| (DMatrix::identity(n, n), BfgsUpdateBuffers::new(n))))
    }

    fn apply(&mut self, h_inv: &mut DMatrix<f64>, s: &[f64], y: &[f64]) {
        let (sv, yv) = (DVectorView::from_slice(s, s.len()), DVectorView::from_slice(y, y.len()));
        let rho = 1.0 / sv.dot(&yv);
        let Some((eye, upd)) = self.0.as_mut() else {
            return bfgs_update_small(h_inv, s, y, rho);
        };
        // `(I − ρsyᵀ)·H·(I − ρysᵀ) + ρssᵀ` with the operands' own kernels (`mul_to` is what
        // `*` calls), into buffers held for the solve rather than a fresh matrix per product
        // (#1564): the same arithmetic, bit for bit.
        upd.rs.copy_from(&sv);
        upd.rs *= rho;
        upd.ry.copy_from(&yv);
        upd.ry *= rho;
        upd.yt.tr_copy_from(&yv);
        upd.st.tr_copy_from(&sv);
        upd.rs.mul_to(&upd.yt, &mut upd.outer_a);
        upd.ry.mul_to(&upd.st, &mut upd.outer_b);
        upd.left.copy_from(eye);
        upd.left -= &upd.outer_a;
        upd.right.copy_from(eye);
        upd.right -= &upd.outer_b;
        upd.left.mul_to(&*h_inv, &mut upd.t);
        upd.t.mul_to(&upd.right, h_inv);
        upd.rs.mul_to(&upd.st, &mut upd.outer_a);
        *h_inv += &upd.outer_a;
    }
}

/// Widest square product `nalgebra`'s `gemm` still does with its own column-by-column loop:
/// above it (all four dimensions over 5) the product goes to `matrixmultiply`, whose blocked
/// order the update below does not reproduce.
const BFGS_SMALL_DIM: usize = 5;

#[cfg(test)]
thread_local! {
    /// Test seam: every width updates through the operand matrices (the form
    /// [`bfgs_update_small`] replaced), so a test can run one solve down both paths.
    static FORCE_BFGS_BUFFERS: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// Whether a solve of `n` random effects updates through the operand matrices (`true`) or in
/// place ([`bfgs_update_small`]).
fn bfgs_uses_buffers(n: usize) -> bool {
    #[cfg(test)]
    if FORCE_BFGS_BUFFERS.with(|f| f.get()) {
        return true;
    }
    n > BFGS_SMALL_DIM
}

/// `d = −H·g` as `d_vec.gemv(-1.0, &h, &g_vec, 0.0)` computes it (`axcpy`: the first column
/// `(α·h[i,0])·g₀`, each later one `(α·h[i,j])·gⱼ + dᵢ`), without the vector copies.
fn neg_gemv(h: &DMatrix<f64>, g: &[f64], d: &mut [f64]) {
    let n = g.len();
    let hs = h.as_slice();
    for i in 0..n {
        d[i] = (-1.0 * hs[i]) * g[0];
    }
    for j in 1..n {
        for i in 0..n {
            d[i] = ((-1.0 * hs[j * n + i]) * g[j]) + d[i];
        }
    }
}

/// The dense BFGS update `H ← (I − ρsyᵀ)·H·(I − ρysᵀ) + ρssᵀ` for a solve of at most
/// [`BFGS_SMALL_DIM`] random effects, in place: each element is the very sequence of
/// operations `nalgebra`'s small-matrix `mul_to` / `-=` / `+=` run on the dense operands
/// (a product element is `((a₀·b₀) + a₁·b₁) + …`, in column order), so the result is bit for
/// bit the same, with no operand matrices and no calls.
fn bfgs_update_small(h: &mut DMatrix<f64>, s: &[f64], y: &[f64], rho: f64) {
    let n = s.len();
    debug_assert!(n <= BFGS_SMALL_DIM && h.nrows() == n && h.ncols() == n);
    let (mut rs, mut ry) = ([0.0_f64; BFGS_SMALL_DIM], [0.0_f64; BFGS_SMALL_DIM]);
    for i in 0..n {
        rs[i] = s[i] * rho;
        ry[i] = y[i] * rho;
    }
    // Column-major `n×n` operands: `left = I − ρs·yᵀ`, `right = I − ρy·sᵀ`.
    let mut left = [[0.0_f64; BFGS_SMALL_DIM]; BFGS_SMALL_DIM];
    let mut right = [[0.0_f64; BFGS_SMALL_DIM]; BFGS_SMALL_DIM];
    for j in 0..n {
        for i in 0..n {
            let eye = if i == j { 1.0 } else { 0.0 };
            left[j][i] = eye - rs[i] * y[j];
            right[j][i] = eye - ry[i] * s[j];
        }
    }
    let hs = h.as_mut_slice();
    // `t = left·H`.
    let mut t = [[0.0_f64; BFGS_SMALL_DIM]; BFGS_SMALL_DIM];
    for j in 0..n {
        for i in 0..n {
            let mut acc = left[0][i] * hs[j * n];
            for k in 1..n {
                acc = left[k][i] * hs[j * n + k] + acc;
            }
            t[j][i] = acc;
        }
    }
    // `H = t·right + ρs·sᵀ`.
    for j in 0..n {
        for i in 0..n {
            let mut acc = t[0][i] * right[j][0];
            for k in 1..n {
                acc = t[k][i] * right[j][k] + acc;
            }
            hs[j * n + i] = acc + rs[i] * s[j];
        }
    }
}

/// Whether a solve's search takes the structured metric ([`super::inner_metric`]): its rows come
/// from the analytic gradient pass, and its objective has a Hessian to split. A kinked one
/// ([`kink::kink_suspected`], or a dose time or `[odes]` switch a random effect moves across an
/// observation) has none at the kink: there BFGS gets on only because its metric
/// accumulates the kink as a steep curvature across it and so learns to move along it (Lewis &
/// Overton 2013), which a metric rebuilt at every iterate cannot. A covariate-NN model is served:
/// only the fixed seed misled it ([`inner_seed_declined`]).
pub(super) fn serves_metric(
    model: &CompiledModel, subject: &Subject, analytic: bool, kick: InnerKick,
) -> bool {
    #[cfg(test)]
    if ferx_model::par::PLAIN_METRIC.get() {
        return false;
    }
    analytic
        && !kink::kink_suspected(model, kink::everywhere(kick))
        && !model.random_effect_moves_a_dose_time(subject)
        && !model.random_effect_moves_an_ode_switch()
}

/// Test switch, on while alive: the searches learn their whole metric from the steps, as they do
/// where no metric is served ([`serves_metric`]). For the fixtures of what runs *after* a search
/// that was trapped or stopped short, which the structured metric no longer is there. The fit
/// pool and the parallel layer carry it to the thread that solves.
#[cfg(test)]
pub(crate) fn plain_metric() -> ferx_model::par::PlainMetric {
    ferx_model::par::PlainMetric::set(true)
}

/// Dense (`n×n` inverse-Hessian) BFGS driver, retained for low-dimensional inner
/// problems where it beats L-BFGS (no two-loop bookkeeping) and for the
/// solver-scaling benchmark. `grad` supplies the gradient (FD or analytic).
#[allow(clippy::too_many_arguments)]
fn dense_bfgs_core(
    obj: &dyn Fn(&[f64]) -> f64, grad: &dyn Fn(&[f64]) -> Vec<f64>, x: &mut [f64], n: usize,
    max_iter: usize, tol: f64, precond: Option<&[f64]>, hessian_seed: Option<&DMatrix<f64>>,
    stop_precond: Option<&[f64]>, stall_at: &dyn Fn(&[f64]) -> bool, short_line_search: bool,
) -> bool {
    // The fallback certifier's polish is a generic recovery primitive used far outside the
    // primary search (covariance, SIR, profile): no kink escape here (#3159 review).
    dense_bfgs_run(
        obj,
        None,
        grad,
        x,
        n,
        max_iter,
        tol,
        precond,
        hessian_seed,
        stop_precond,
        stall_at,
        short_line_search,
        &|| false,
        false,
        None,
    )
    .converged()
}

/// [`dense_bfgs_core`], reporting how the search ended ([`InnerExit`]).
#[allow(clippy::too_many_arguments)]
fn dense_bfgs_run(
    obj: &dyn Fn(&[f64]) -> f64, prime: Option<&PrimeFn<'_>>, grad: &dyn Fn(&[f64]) -> Vec<f64>,
    x: &mut [f64], n: usize, max_iter: usize, tol: f64, precond: Option<&[f64]>,
    hessian_seed: Option<&DMatrix<f64>>, stop_precond: Option<&[f64]>,
    stall_at: &dyn Fn(&[f64]) -> bool, short_line_search: bool, exact_grad: &GradExact<'_>,
    allow_kink_escape: bool, metric: Option<Metric<'_, '_>>,
) -> InnerExit {
    let seed_inv = seed_h_inv(n, hessian_seed);
    let mut h_inv = init_h_inv(n, precond, seed_inv.as_ref());
    let mut g = grad(x);
    let mut d = vec![0.0; n];
    let mut s = vec![0.0; n];
    let mut y = vec![0.0; n];
    let mut upd = BfgsUpdate::new(n);
    // The metric that replaces `h_inv` after the first step, while the gradient pass supplies it.
    let mut structured = metric.map(|m| (m, StructuredMetric::new(n)));
    // The last step's `(s, y)` waits for the next direction: whether it updates the metric,
    // and whether it was the full step.
    let mut pending = None::<(bool, bool)>;
    let mut line_search_point = vec![0.0; n];
    // Track the objective at the current iterate so the line search never has to
    // recompute `obj(x)` (one prediction walk per inner step on the hot path).
    let mut f_cur = obj(x);
    let mut first_step = true;
    // `h_inv` is still a curvature-free metric — the initial one, or a steepest-descent
    // reset — with no BFGS update since (#2099 review). Every direction taken from it is
    // bounded like the first step, not only the first: an accepted step that fails the
    // `sᵀy` test leaves the metric as it was, and the next `−h_inv·g` would otherwise be
    // the full-gradient step again.
    let mut h_unshaped = true;
    // Objective-stall convergence (see [`objective_stalled`] / [`INNER_FTOL_REL`]): gated on
    // `enable_stall` (ODE only) and on the gradient having *plateaued* (`best_gnorm`), so the
    // stall never stops a smooth analytical/FD fit and a non-stationary mid-descent iterate
    // can't be accepted.
    let mut stall = 0u32;
    // Accepted non-moves in a row ([`exact_search_stuck`], #2497).
    let mut non_moves = NonMoveStreak::default();
    // Kink escapes this solve has attempted ([`kink::stall_escape`], #3159).
    let mut escapes = 0usize;
    let mut best_gnorm = f64::INFINITY;
    // The regime is a property of the *iterate*, not of the start point (#1521 review): a
    // transit/IG subject can begin inside the closed form's domain and cross the flip-flop
    // abscissa partway through the search, at which point its objective becomes an RK45
    // integration and picks up the solver's noise floor. `stall_at` is therefore evaluated
    // at the start point and at every accepted point, and **latched** monotonically rather
    // than read fresh. The accepted point's value is in place before that step's curvature
    // pair is judged ([`curvature_pair_accepted`]), so a step that lands on the twin has its
    // noise-floored `y` judged as an ODE pair (#2280 review); the stall stop of that same step
    // still reads the latch from before it.
    //
    // Latched, not per-iterate, because everything the stall criterion reads is *history*:
    // `stall` counts consecutive flat steps and `best_gnorm` is the best norm seen, so once
    // any evaluated iterate has been on the twin that accumulated state carries the noise
    // floor whether or not the current point happens to be back in domain. A fresh read
    // would disarm the stop on exactly the iteration that re-enters the closed form while
    // the counter feeding it is still noise-derived, and would let the flag flicker along a
    // line search. The latch is monotone, so the answer does not depend on which side the
    // solve started.
    //
    // Cost: one `pk_param_fn` evaluation and a scalar compare per iteration, and only for a
    // closed-form transit/IG model that carries a twin — `effective_model_for_eval` returns
    // the structural model by reference for everything else, and `AbsorptionTwin::built` is
    // a field read, not a rebuild.
    let mut enable_stall = stall_at(x);

    for _iter in 0..max_iter {
        // `stop_precond` is `Some` only for FREM (issue #406); general fits stop
        // on the raw L2 norm so the converged EBE is independent of the `precond`
        // H0 that accelerates the search.
        let gnorm = grad_norm_metric(&g, stop_precond);
        // Plateau guard: has `gnorm` meaningfully improved on the best seen?
        let gnorm_improving = gnorm < best_gnorm * (1.0 - INNER_FTOL_GNORM_PLATEAU);
        if gnorm < best_gnorm {
            best_gnorm = gnorm;
        }

        // Scale the initial metric so the first step is O(1) not O(gnorm). Only for the
        // identity-H0 path (`precond.is_none()`); a preconditioned step is bounded below
        // instead ([`cap_curvature_free_step`], while `h_unshaped`), which keeps `diag(Ω)`'s
        // per-axis shape. An accepted analytic seed already carries the scale, so it skips both; a
        // *rejected* one (`seed_inv.is_none()`) takes the curvature-free path.
        //
        // Decided once, at the first iterate (#2093): a later `gnorm > 1` must not rescale an
        // `h_inv` that BFGS updates have already shaped. The flag used to clear only when
        // the scaling fired, so a search starting at `gnorm ≤ 1` could have its learned
        // curvature divided by ‖g‖ mid-search.
        let curvature_free_step = seed_inv.is_none() && first_step;
        if curvature_free_step && precond.is_none() {
            h_inv *= h0_step_scale(gnorm);
        }
        first_step = false;
        if gnorm < tol {
            return InnerExit::Converged;
        }

        let mut served = false;
        if let Some((pair, full)) = pending.take() {
            if let Some((m, sm)) = structured.as_mut() {
                served = sm.direction(m.at, x, &s, &y, pair, full, &g, &mut d);
                if let Some(mode) = m.known.iter().find(|k| served && sm.leads_to(x, f_cur, &g, k))
                {
                    x.copy_from_slice(&mode.at);
                    return InnerExit::Converged;
                }
            }
            if !served {
                structured = None;
                if pair {
                    upd.apply(&mut h_inv, &s, &y);
                    h_unshaped = false;
                }
            }
        }
        if !served {
            neg_gemv(&h_inv, &g, &mut d);
            if seed_inv.is_none() && h_unshaped {
                cap_curvature_free_step(&mut d, precond);
            }
        }

        let dg: f64 = d.iter().zip(g.iter()).map(|(di, gi)| di * gi).sum();
        // A non-descent direction resets the metric and takes its step without a curvature
        // update. One step path for both, so the stall and non-move stops below have a
        // single site each.
        let reset = dg >= 0.0;
        if reset {
            // Reset to the (preconditioned) steepest-descent metric, not raw
            // identity — for FREM the preconditioner is what keeps the descent
            // direction commensurate across the multi-scale dimensions.
            h_inv = init_h_inv(n, precond, seed_inv.as_ref());
            // A curvature-free metric like the first one, bounded the same way (#2099): the
            // 1/‖g‖ scaling on the identity (the IOV inner solve passes `precond = None`),
            // carried in `h_inv` so it holds until a BFGS update replaces it, as the first
            // step's does; the runaway cap under a preconditioner, re-applied while
            // `h_unshaped`.
            if seed_inv.is_none() && precond.is_none() {
                h_inv *= h0_step_scale(gnorm);
            }
            h_unshaped = true;
            neg_gemv(&h_inv, &g, &mut d);
            if seed_inv.is_none() {
                cap_curvature_free_step(&mut d, precond);
            }
        }

        let (alpha, f_new, mut verified_g) = match choose_step(
            obj,
            prime,
            grad,
            x,
            &d,
            &g,
            f_cur,
            stop_precond,
            enable_stall,
            exact_grad,
            gnorm_improving,
            &mut line_search_point,
            short_line_search,
        ) {
            StepChoice::Step { alpha, f_new, g_new } => (alpha, f_new, g_new),
            StepChoice::ConvergedAtFloor => return InnerExit::Converged,
            StepChoice::Failed => return InnerExit::Failed,
        };

        #[cfg(test)]
        super::inner_metric::STEPS.set(super::inner_metric::STEPS.get() + 1);
        for i in 0..n {
            s[i] = alpha * d[i];
            x[i] += s[i];
        }
        let obj_flat = objective_stalled(f_cur, f_new, &mut stall);
        let stalled = enable_stall && obj_flat && !gnorm_improving;
        let f_old = f_cur;
        f_cur = f_new;
        if stalled {
            // A stall at a kink is not a minimum unless the gradients around it say so (#3159).
            // Only with a gradient this solve already trusts to be exact: `stall_escape` reads
            // the same `grad` closure, and on an FD-gradient ODE objective its samples carry
            // the same solver noise `enable_stall` exists to tolerate — a model with no kink,
            // forced to `gradient = fd`, moved OFV -442.3578 to -438.8685 on a measured
            // example before this gate (#3159 review). `allow_kink_escape` is the caller's
            // `analytic_inner_grad_supported` / `analytic_iov_inner_supported` verdict, and `inner_kick`.
            // A large-gradient stall no escape looked at is flagged (#3205): none ran (an FD
            // gradient, a kink-free model, the escapes spent), it declined on a small step-from
            // gradient without reading ∇f(x), or its samples were not finite.
            let mut checked = false;
            if allow_kink_escape && escapes < kink::MAX_STALL_ESCAPES {
                escapes += 1;
                match kink::stall_escape(obj, grad, x, f_cur, &g) {
                    kink::Stall::Escape(e) => {
                        x.copy_from_slice(&e.x);
                        f_cur = e.f;
                        g = e.g;
                        h_inv = init_h_inv(n, precond, seed_inv.as_ref());
                        h_unshaped = true;
                        stall = 0;
                        best_gnorm = f64::INFINITY;
                        continue;
                    }
                    kink::Stall::Clean => checked = true,
                    kink::Stall::Unchecked => {}
                }
            }
            // The gradient at the stalled point, as `stall_escape` reads it, not the previous one;
            // taken only when no escape checked the stall.
            return if !checked
                && l2_norm(&verified_g.take().unwrap_or_else(|| grad(x))) >= kink::STALL_GNORM
            {
                InnerExit::KinkStall
            } else {
                InnerExit::Converged
            };
        }
        enable_stall = enable_stall || stall_at(x);

        let g_new = verified_g.take().unwrap_or_else(|| grad(x));
        if exact_search_stuck(enable_stall, f_old, f_new, &g, &g_new, &s, x, &mut non_moves) {
            return InnerExit::Stuck;
        }
        for i in 0..n {
            y[i] = g_new[i] - g[i];
        }
        let (sv, yv) = (DVectorView::from_slice(&s, n), DVectorView::from_slice(&y, n));
        let pair =
            !reset && curvature_pair_accepted(sv.dot(&yv), sv.norm(), yv.norm(), enable_stall);
        pending = Some((pair, alpha == 1.0));

        crate::scratch::give(std::mem::replace(&mut g, g_new));
    }

    InnerExit::Failed
}

/// Nelder-Mead simplex minimization (fallback)
fn nelder_mead_minimize(
    obj: &dyn Fn(&[f64]) -> f64, x: &mut [f64], n: usize, max_iter: usize, tol: f64,
) -> bool {
    let alpha = 1.0;
    let gamma = 2.0;
    let rho = 0.5;
    let sigma = 0.5;

    let mut simplex: Vec<Vec<f64>> = Vec::with_capacity(n + 1);
    simplex.push(x.to_vec());
    for i in 0..n {
        let mut point = x.to_vec();
        let delta = if point[i].abs() > 1e-8 { 0.05 * point[i].abs() } else { 0.00025 };
        point[i] += delta;
        simplex.push(point);
    }

    let mut fvals: Vec<f64> = simplex.iter().map(|p| obj(p)).collect();
    let mut indices: Vec<usize> = (0..=n).collect();
    let mut centroid = vec![0.0; n];
    let mut reflected = vec![0.0; n];
    let mut expanded = vec![0.0; n];
    let mut contracted = vec![0.0; n];
    let mut best_point = vec![0.0; n];

    for _iter in 0..max_iter {
        for (i, index) in indices.iter_mut().enumerate() {
            *index = i;
        }
        // NaN-safe: a non-finite objective (e.g. an ODE prediction that blew
        // up at a simplex vertex) sorts as worst rather than panicking on the
        // `None` that `partial_cmp` returns for NaN. See issue #97.
        indices.sort_by(|&a, &b| {
            fvals[a].partial_cmp(&fvals[b]).unwrap_or(std::cmp::Ordering::Greater)
        });

        let best = indices[0];
        let worst = indices[n];
        let second_worst = indices[n - 1];

        let frange = fvals[worst] - fvals[best];
        if frange < tol {
            x.copy_from_slice(&simplex[best]);
            return true;
        }

        centroid.fill(0.0);
        for &idx in &indices[..n] {
            for j in 0..n {
                centroid[j] += simplex[idx][j];
            }
        }
        for j in 0..n {
            centroid[j] /= n as f64;
        }

        // Reflection
        for j in 0..n {
            reflected[j] = centroid[j] + alpha * (centroid[j] - simplex[worst][j]);
        }
        let fr = obj(&reflected);

        if fr < fvals[second_worst] && fr >= fvals[best] {
            std::mem::swap(&mut simplex[worst], &mut reflected);
            fvals[worst] = fr;
            continue;
        }

        if fr < fvals[best] {
            for j in 0..n {
                expanded[j] = centroid[j] + gamma * (reflected[j] - centroid[j]);
            }
            let fe = obj(&expanded);
            if fe < fr {
                std::mem::swap(&mut simplex[worst], &mut expanded);
                fvals[worst] = fe;
            } else {
                std::mem::swap(&mut simplex[worst], &mut reflected);
                fvals[worst] = fr;
            }
            continue;
        }

        for j in 0..n {
            contracted[j] = centroid[j] + rho * (simplex[worst][j] - centroid[j]);
        }
        let fc = obj(&contracted);
        if fc < fvals[worst] {
            std::mem::swap(&mut simplex[worst], &mut contracted);
            fvals[worst] = fc;
            continue;
        }

        best_point.copy_from_slice(&simplex[best]);
        for i in 0..=n {
            if i != best {
                for j in 0..n {
                    simplex[i][j] = best_point[j] + sigma * (simplex[i][j] - best_point[j]);
                }
                fvals[i] = obj(&simplex[i]);
            }
        }
    }

    // NaN-safe min: a non-finite vertex objective must not panic here either.
    let best = fvals
        .iter()
        .enumerate()
        .min_by(|(_, a), (_, b)| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Greater))
        .map(|(i, _)| i)
        .unwrap();
    x.copy_from_slice(&simplex[best]);
    false
}

/// Maximum trial steps in the backtracking line search before it gives up.
/// With quadratic interpolation a sufficient-decrease step is normally found in
/// 1–3 trials; the cap only bites on directions with no representable decrease
/// (i.e. the iterate is already at the posterior mode to machine precision).
const MAX_LINE_SEARCH_TRIALS: usize = 30;

fn inner_line_search_trials(short_line_search: bool) -> usize {
    // Adaptive ODE objectives have a solver-noise floor and occasionally need a deep
    // backtrack to find a reproducible decrease. Exact analytical/event-driven objectives
    // do not: after ten rejected safeguarded quadratic trials, continuing only delays the
    // established Nelder-Mead recovery.
    if short_line_search {
        10
    } else {
        MAX_LINE_SEARCH_TRIALS
    }
}

/// Function-value stopping criterion for the inner BFGS, complementing the gradient
/// norm test (`gnorm < tol`). When the objective is computed by the adaptive RK45 ODE
/// solver, its step-pattern non-smoothness puts a noise floor on the gradient
/// (empirically ~6e-7 at the mode for a 5-η `obs_scale = V1` model) that can sit *above*
/// the inner `tol`. A BFGS that has already reached the posterior mode then sits on the
/// answer with a dead-flat objective but never satisfies `gnorm < tol`, so it spins to
/// `max_iter` and reports failure.
///
/// Declaring convergence once the *objective* has stopped improving for
/// [`INNER_STALL_LIMIT`] consecutive accepted steps short-circuits that wasted spin. Two
/// guards keep it from accepting a non-stationary iterate:
///
/// 1. **ODE-only** (`enable_stall`, set by `find_ebe`/`find_ebe_iov` for `[odes]` models).
///    Analytical / event-driven objectives are exact and reach `gnorm < tol` normally — the
///    stall never touches them.
/// 2. **Gradient-plateau.** The stall fires only once the gradient has *stopped
///    decreasing* — the current `gnorm` no longer improves the best seen by more than
///    [`INNER_FTOL_GNORM_PLATEAU`]. Mid-descent (including a heavily-backtracked
///    tiny-`alpha` stretch) the gradient is still shrinking, so the plateau test fails and
///    the stall cannot fire at a non-stationary point. This adapts to whatever noise floor
///    the solver tolerance produces, rather than a fixed multiple of `tol`. The plateau is
///    measured on the same `stop_precond` metric the `gnorm < tol` test uses, so FREM's
///    preconditioned stop (#406) stays authoritative.
///
/// This is a fast-path optimisation only: correctness on every `false`-on-a-converged
/// search does **not** depend on it — the inner fallback keeps the lower-objective of the
/// BFGS partial and the Nelder–Mead restart and reports convergence from a real
/// stationarity check, so a stall that never fires still yields the correct EBE. See #555.
const INNER_FTOL_REL: f64 = 1e-11;
/// Consecutive negligible-improvement steps required before [`INNER_FTOL_REL`] declares
/// convergence (a small count guards against a one-off flat step mid-descent).
const INNER_STALL_LIMIT: u32 = 3;
/// Relative gradient-norm decrease that still counts as "the gradient is improving" for the
/// plateau guard on the objective-stall stop (see [`INNER_FTOL_REL`]). While `gnorm` keeps
/// dropping by more than this fraction the search is still descending, so the stall is held
/// off; once it plateaus (no such decrease) the search is at the noise floor.
const INNER_FTOL_GNORM_PLATEAU: f64 = 1e-3;

/// Per-random-effect budget on the returned inner EBE's squared Mahalanobis distance
/// `ηᵀΩ⁻¹η`, above which the point is treated as a numerical runaway rather than a mode
/// (#958). `100` is 10 prior SDs per random effect — `ηᵀΩ⁻¹η` is χ²(n_eta) at the truth,
/// so for `n_eta = 3` the limit of 300 sits past any quantile a real subject reaches
/// (χ²₃ = 300 has p ≈ 1e-63), while the observed failure lands at ~9000. Deliberately far
/// out: below it the guard is a no-op and the EBE is bit-identical to prior releases, so
/// the threshold only has to separate "unusual subject" from "not a mode at all".
///
/// The one legitimate large-|η| family — FREM covariate pseudo-observation etas, which sit
/// at `cov_obs − TV` and can reach ±40 (#406) — is large in *raw* η only: its Ω carries the
/// covariate's own variance, so its Mahalanobis distance stays O(1) and it never trips this.
pub(super) const RUNAWAY_EBE_MAHA_PER_ETA: f64 = 100.0;

/// Distinct end points after which the #2013 screen stops descending (see [`screen_walk`]).
const SCREEN_TOP_K: usize = 3;
/// Most descents the #2013 screen runs per solve (see [`screen_walk`]). On the #2863 fit
/// (`inner_restarts = 20`) every `inner_screen` from 100 to 16000 reaches the lower mode
/// from a cap of 6 (macOS arm64; 3, 4 and 5 each miss at some size); 8 leaves two descents
/// of headroom. `examples/schnider.ferx` keeps a byte-identical sdtab at every cap, its
/// single-thread wall time 0.78 s at 3 and 0.85 s at 8 (#3178).
const SCREEN_MAX_DESCENTS: usize = 8;
/// The lowest-objective screen points [`screen_walk`] picks its spread-out starts from.
const SCREEN_POOL: usize = 32;
/// Scale of the #2013 screen's proposal: `N(0, (2)²·Ω)`, twice the prior SD per axis.
const SCREEN_SD_MULT: f64 = 2.0;
/// Least Ω⁻¹-metric distance from the incumbent η̂ at which a #2013 screen descent counts
/// as a different mode.
const SCREEN_MIN_OMEGA_DIST: f64 = 0.5;

/// Add the end point of a descent, objective `nll`, to the modes a multi-start knows. A stall at a
/// large gradient ([`InnerExit::KinkStall`]) is no mode to stop at.
pub(super) fn note_mode(known: &mut Vec<Mode>, exit: InnerExit, end: &[f64], nll: f64) {
    if exit.is_mode() && !known.iter().any(|k| k.at == end) {
        known.push(Mode { at: end.to_vec(), nll });
    }
}

/// The #2013 screen's descents: [`screen_walk`] over [`screen_pool`], each descent one inner
/// minimisation, which returns a mode of `known` it is on its way to and adds a new one. Each ends
/// at a mode whatever the solve's incumbent and its metric are, so the two cold solves of
/// `find_ebe_impl` share them ([`ColdShare`]).
#[allow(clippy::too_many_arguments)]
fn screen_descents(
    obj: &dyn Fn(&[f64]) -> f64, agrad: &dyn Fn(&[f64]) -> Vec<f64>,
    omega: &crate::types::OmegaMatrix, n_eta: usize, n: usize, subject_id: &str, max_iter: usize,
    tol: f64, precond: Option<&[f64]>, stop_precond: Option<&[f64]>,
    stall_at: &dyn Fn(&[f64]) -> bool, prime: Option<&PrimeFn<'_>>, metric: Option<Metric<'_, '_>>,
    known: &mut Vec<Mode>,
) -> Vec<ScreenDescent> {
    screen_walk(screen_pool(obj, omega, n_eta, n, subject_id), omega, |mut cand| {
        // No kink escape on this probe (#3159 review): one of many Sobol-screen points,
        // not the search's own mode.
        let ok = inner_minimize_with_grad(
            obj,
            prime,
            agrad,
            &mut cand,
            n_eta,
            max_iter,
            tol,
            precond,
            None,
            stop_precond,
            stall_at,
            false,
            false,
            metric.map(|m| m.after(known)),
        );
        cand.iter().all(|v| v.is_finite()).then(|| {
            let v = obj(&cand);
            note_mode(known, ok, &cand, v);
            (cand, ok, v)
        })
    })
}

/// The #2013 screen's walk over `pool` (lowest first): it descends from each point more than
/// [`SCREEN_MIN_OMEGA_DIST`] from every start before it, in the Ω⁻¹ metric, and stops once
/// [`SCREEN_TOP_K`] descents have ended that far apart from one another, or after
/// [`SCREEN_MAX_DESCENTS`]. One mode's basin can be far wider than the start spacing, so a
/// larger screen, whose lowest points crowd that basin, would otherwise spend every descent
/// re-finding the one mode and miss a second that a smaller screen reached (#2863, #3178).
/// Deduplicating by end points needs no basin radius; the price is that a unimodal subject
/// runs every start the cap allows, each until it is known to lead to that mode
/// ([`super::inner_metric::StructuredMetric::leads_to`]). A descent that is not finite counts
/// toward the cap only. Returns every descent, in order.
fn screen_walk(
    pool: Vec<Vec<f64>>, omega: &crate::types::OmegaMatrix,
    mut descend: impl FnMut(Vec<f64>) -> ScreenDescent,
) -> Vec<ScreenDescent> {
    let far = |a: &[f64], b: &[f64]| omega_distance(a, b, omega) > SCREEN_MIN_OMEGA_DIST;
    let mut starts: Vec<Vec<f64>> = Vec::new();
    let mut ends: Vec<Vec<f64>> = Vec::new();
    let mut out: Vec<ScreenDescent> = Vec::new();
    for e in pool {
        if ends.len() == SCREEN_TOP_K || out.len() == SCREEN_MAX_DESCENTS {
            break;
        }
        if !starts.iter().all(|s| far(s, &e)) {
            continue;
        }
        starts.push(e.clone());
        let d = descend(e);
        if let Some((end, _, _)) = &d {
            if ends.iter().all(|x| far(x, end)) {
                ends.push(end.clone());
            }
        }
        out.push(d);
    }
    out
}

/// The [`SCREEN_POOL`] lowest of `n` Sobol points from `N(0, (SCREEN_SD_MULT)²·Ω)`, by
/// `obj`, lowest first; ties keep Sobol order. A point whose objective is not finite is
/// dropped. The stream is keyed by [`screen_seed`] of the subject's ID, so it depends
/// neither on the worker thread nor on the subject's position in the data. Empty when
/// there is nothing to draw, or more random effects than the Sobol table carries.
fn screen_pool(
    obj: &dyn Fn(&[f64]) -> f64, omega: &crate::types::OmegaMatrix, n_eta: usize, n: usize,
    subject_id: &str,
) -> Vec<Vec<f64>> {
    use crate::estimation::importance_sampling::{
        for_each_sobol_uniform, inv_normal_cdf, SOBOL_MAX_DIMS,
    };
    if n == 0 || n_eta == 0 || n_eta > SOBOL_MAX_DIMS || omega.chol.nrows() != n_eta {
        return Vec::new();
    }
    // The lowest `SCREEN_POOL` so far, lowest first. A point goes in after every kept point
    // it ties (`total_cmp` is a total order), which is the order a stable sort of all `n`
    // scored points gives, so only the kept points are ever copied out of the reused buffers.
    let mut best: Vec<(f64, Vec<f64>)> = Vec::with_capacity(SCREEN_POOL + 1);
    let mut z = DVector::<f64>::zeros(n_eta);
    let mut e = DVector::<f64>::zeros(n_eta);
    for_each_sobol_uniform(n_eta, n, screen_seed(subject_id), |u| {
        for (zi, &ui) in z.iter_mut().zip(u) {
            *zi = SCREEN_SD_MULT * inv_normal_cdf(ui);
        }
        omega.chol.mul_to(&z, &mut e);
        let v = obj(e.as_slice());
        if !v.is_finite() {
            return;
        }
        let at = best.partition_point(|(b, _)| b.total_cmp(&v).is_le());
        if at < SCREEN_POOL {
            best.insert(at, (v, e.as_slice().to_vec()));
            best.truncate(SCREEN_POOL);
        }
    });
    best.into_iter().map(|(_, e)| e).collect()
}

/// 64-bit FNV-1a of a subject ID: the #2013 screen's Sobol scramble seed. A fixed
/// function of the ID's bytes, unlike `std`'s randomly keyed hasher.
fn screen_seed(subject_id: &str) -> u64 {
    subject_id.bytes().fold(0xcbf2_9ce4_8422_2325_u64, |h, b| {
        (h ^ u64::from(b)).wrapping_mul(0x0000_0100_0000_01b3)
    })
}

/// Largest `|ln(a/b)|` at which the #2095 twin seed takes two PK values as equal: well above
/// the few ULPs `θ·exp(η)` rounds to, and far below any change a random effect makes.
const TWIN_LOG_TOL: f64 = 1e-9;

/// The η start of the #2095 flip-flop twin of the mode `eta`, or `None` where the twin is
/// not known exactly as a translation of `eta`.
///
/// On a closed-form one-compartment oral model `(CL, V, ka)` and `(CL, V·k/ka, k)`, with
/// `k = CL/V`, give the same concentration curve. When `V` and `KA` are each log-normal on
/// a random effect of their own (`θ·exp(η)`, any covariate factor), that twin is `eta` with
/// `η_V` and `η_KA` both moved by `δ = ln(k/ka)`, and nothing else moved. The random effect
/// of each is found by probing [`CompiledModel::pk_param_fn`] with a unit step on every
/// coordinate: exactly one may move the parameter, its log by exactly the step, and it may
/// move no other PK value; the two must differ. The translated start is then re-evaluated
/// and must land on the twin's `(V', KA')` with every other PK value bit-identical. Any
/// other spelling (`KA = θ + η`, a shared random effect, no random effect, a θ on a log
/// scale that is not `exp(η)`) fails one of those checks and takes no seed — there is no
/// numeric inversion.
///
/// Declines an ODE model (no closed form), every PK model but `one_cpt_oral` (the oral
/// two- and three-compartment twins have no measured mapping, #2095), a model whose
/// `[scaling]` is an expression, a Form C readout or a mixture (each can read `V` or an
/// amount outside the concentration curve), a FREM or non-Gaussian endpoint (either can
/// read the moved η outside the curve), an `init(...)` amount outside the depot or
/// one whose value changes at the twin (`init(depot) = C0 * V`), a subject with any dose
/// outside the depot (a central bolus or infusion has no flip-flop twin), and a subject
/// that needs per-event PK (time-varying covariates on any record, EVID=2 or EVID=3/4
/// snapshots, the `TIME` built-in in `[individual_parameters]`). Parameters are read at
/// the subject's
/// baseline covariates. Also `None` when `ka` and `k` coincide to [`TWIN_LOG_TOL`]: the twin
/// is then the mode itself.
fn flip_flop_twin_start(
    model: &CompiledModel, subject: &Subject, theta: &[f64], eta: &[f64],
) -> Option<Vec<f64>> {
    use crate::types::{PK_IDX_CL, PK_IDX_KA, PK_IDX_V};
    if model.pk_model != PkModel::OneCptOral
        || model.ode_spec.is_some()
        || model.n_kappa != 0
        || model.mixture.is_some()
        || !matches!(
            model.scaling,
            ScalingSpec::None | ScalingSpec::ScalarScale(_)
        )
        // A Form C readout (`[scaling] y = central`, …) reads compartment amounts, and the
        // twin keeps only the concentration: `central = C·V` changes with `V`.
        || model.analytic_readout.is_some()
        || twin_has_non_pk_eta_reader(model)
        // The one δ is read at baseline; per-event PK (time-varying covariates, EVID=2
        // or EVID=3/4 snapshots, the `TIME` built-in) can move `k/ka` along the curve.
        || pk::subject_needs_per_event_pk(model, subject)
        // Only the depot input (`CMT` 1) has the flip-flop symmetry: a bolus, infusion or
        // `init(...)` amount in the central compartment decays as `exp(-k·t)` alone, and
        // the twin would replace it with `exp(-ka·t)` over a different volume.
        || subject.doses.iter().any(|d| d.cmt_1based() != 1)
        || model.analytical_init.iter().any(|i| i.cmt != 1)
        || eta.len() != model.n_eta
        || !eta.iter().all(|v| v.is_finite())
    {
        return None;
    }
    let pk_full = |e: &[f64]| (model.pk_param_fn)(theta, e, &subject.covariates, 0.0);
    let pk_at = |e: &[f64]| pk_full(e).values;
    let base = pk_at(eta);
    let (cl, v, ka) = (base[PK_IDX_CL], base[PK_IDX_V], base[PK_IDX_KA]);
    if !(cl > 0.0 && v > 0.0 && ka > 0.0 && cl.is_finite() && v.is_finite() && ka.is_finite()) {
        return None;
    }
    let k = cl / v;
    let delta = (k / ka).pln();
    if !delta.is_finite() || delta.abs() <= TWIN_LOG_TOL {
        return None;
    }
    // Which coordinate moves each PK slot under a unit step, and by how much in log.
    let moved_by: Vec<[f64; crate::types::MAX_PK_PARAMS]> = (0..eta.len())
        .map(|j| {
            let mut e = eta.to_vec();
            e[j] += 1.0;
            pk_at(&e)
        })
        .collect();
    let same = |a: f64, b: f64| a.to_bits() == b.to_bits();
    // The one coordinate that is `slot`'s own log-normal random effect, or `None`.
    let own_eta = |slot: usize| -> Option<usize> {
        let mut movers = (0..eta.len()).filter(|&j| !same(moved_by[j][slot], base[slot]));
        let j = movers.next()?;
        if movers.next().is_some() {
            return None;
        }
        let unit = (moved_by[j][slot] / base[slot]).pln();
        let only_slot = (0..base.len()).all(|s| s == slot || same(moved_by[j][s], base[s]));
        ((unit - 1.0).abs() <= TWIN_LOG_TOL && only_slot).then_some(j)
    };
    let (j_v, j_ka) = (own_eta(PK_IDX_V)?, own_eta(PK_IDX_KA)?);
    if j_v == j_ka {
        return None;
    }
    let mut start = eta.to_vec();
    start[j_v] += delta;
    start[j_ka] += delta;
    let twin = pk_at(&start);
    let lands = |slot: usize, want: f64| (twin[slot] / want).pln().abs() <= TWIN_LOG_TOL;
    let rest_kept =
        (0..base.len()).all(|s| s == PK_IDX_V || s == PK_IDX_KA || same(twin[s], base[s]));
    // A depot `init(...)` amount is a dose like any other only while it does not read
    // what the twin moves (`init(depot) = C0 * V` does): it must evaluate bit-identically.
    let inits_kept = model.analytical_init.is_empty() || {
        let (pk_base, pk_twin) = (pk_full(eta), pk_full(&start));
        model.analytical_init.iter().all(|i| {
            let a = (i.amount_fn)(theta, eta, &subject.covariates, &pk_base);
            let b = (i.amount_fn)(theta, &start, &subject.covariates, &pk_twin);
            same(a, b)
        })
    };
    (lands(PK_IDX_V, v * k / ka) && lands(PK_IDX_KA, k) && rest_kept && inits_kept).then_some(start)
}

/// Whether a likelihood term outside the Gaussian concentration curve can read the moved
/// random effects: a FREM covariate pseudo-observation predicts `θ + η` directly
/// (`frem_predictions = TVV/ETA_V:100`), and a TTE, binary or CTMM endpoint's expression
/// can read `V`, `KA` or their η. The twin keeps none of these, so either declines the
/// seed.
fn twin_has_non_pk_eta_reader(model: &CompiledModel) -> bool {
    #[cfg(feature = "survival")]
    if !model.endpoints.is_empty() {
        return true;
    }
    model.frem_config.is_some()
}

/// `‖a − b‖` in the prior's Ω⁻¹ metric: the #2013 screen's test that a descent reached a
/// different mode, not the incumbent's basin again.
pub(super) fn omega_distance(a: &[f64], b: &[f64], omega: &crate::types::OmegaMatrix) -> f64 {
    let d: Vec<f64> = a.iter().zip(b).map(|(x, y)| x - y).collect();
    ebe_prior_maha(&d, omega).sqrt()
}

/// Squared Mahalanobis distance of an EBE under the prior, `ηᵀΩ⁻¹η` — the metric the
/// runaway guard (see [`RUNAWAY_EBE_MAHA_PER_ETA`]) tests. Uses the cached `Ω⁻¹` the
/// individual objective already carries, so this costs `O(n_eta²)` flops and no
/// factorisation. Non-finite η (a diverged search) reports `INFINITY` so it trips the
/// guard rather than comparing false.
fn ebe_prior_maha(eta: &[f64], omega: &crate::types::OmegaMatrix) -> f64 {
    if !eta.iter().all(|v| v.is_finite()) {
        return f64::INFINITY;
    }
    let n = eta.len().min(omega.inv.nrows());
    let mut q = 0.0;
    for i in 0..n {
        for j in 0..n {
            q += eta[i] * omega.inv[(i, j)] * eta[j];
        }
    }
    q
}

/// [`ebe_prior_maha`] for the IOV inner loop's flat vector `[bsv_psi, κ_1, …, κ_K]`: the
/// joint prior's quadratic form, `(ψ−μ)ᵀΩ⁻¹(ψ−μ) + Σ_k κ_kᵀΩ_iov⁻¹κ_k`. The BSV block is
/// shifted back out of ψ-space first, since the prior is centred on `μ`, not on 0. A model
/// with no `omega_iov` contributes only the BSV block (its κ block is not a random effect
/// with a prior to be far from).
/// Whether the κ block of the flat `[ψ, κ_1, …, κ_K]` moved from `from` to `to` by more than
/// `SCREEN_MIN_OMEGA_DIST` in the IOV prior's metric, whatever the ψ block did: the
/// multi-start's swap found a κ mode, not only an η one (`EbeResult::iov_scan_moved`, #3386).
#[allow(clippy::too_many_arguments)]
fn kappa_block_moved(
    from: &[f64], to: &[f64], mu: &[f64], n_eta: usize, n_kappa: usize, k_occasions: usize,
    nested: Option<&crate::stats::nested_levels::NestedLayout>, params: &ModelParameters,
) -> bool {
    // ψ held at `μ`, so the BSV term is 0 and only the κ difference is measured.
    let gap: Vec<f64> = mu
        .iter()
        .copied()
        .chain(to[n_eta..].iter().zip(&from[n_eta..]).map(|(t, f)| t - f))
        .collect();
    iov_prior_maha(&gap, mu, n_eta, n_kappa, k_occasions, nested, params).sqrt()
        > SCREEN_MIN_OMEGA_DIST
}

fn iov_prior_maha(
    x: &[f64], mu: &[f64], n_eta: usize, n_kappa: usize, k_occasions: usize,
    nested: Option<&crate::stats::nested_levels::NestedLayout>, params: &ModelParameters,
) -> f64 {
    let bsv: Vec<f64> = x[..n_eta].iter().zip(mu.iter()).map(|(p, m)| p - m).collect();
    let mut q = ebe_prior_maha(&bsv, &params.omega);
    if let Some(oi) = params.omega_iov.as_ref() {
        match nested {
            // #1082: one block per group of each level, against that level's Ω_L⁻¹ — the
            // compact prior's own quadratic form.
            Some(n) => {
                for (l, block) in n.blocks(x) {
                    if !block.iter().all(|v| v.is_finite()) {
                        return f64::INFINITY;
                    }
                    let ks = n.kappas_at(l);
                    for (a, &ka) in ks.iter().enumerate() {
                        for (c, &kc) in ks.iter().enumerate() {
                            q += block[a] * oi.inv[(ka, kc)] * block[c];
                        }
                    }
                }
            }
            None => {
                for k in 0..k_occasions {
                    q += ebe_prior_maha(&x[kappa_range(n_eta, n_kappa, k)], oi);
                }
            }
        }
    }
    q
}

/// Whether the step along `d` cannot improve the objective by more than the flat-step
/// threshold of [`objective_stalled`] (`INNER_FTOL_REL·(1+|f|)`): `|∇f·d|` bounds the decrease
/// the quasi-Newton model predicts at `α = 1` (it is twice that, `½|∇f·d|`), so any step the
/// line search could find is flat by definition. On an ODE objective (`enable_stall`) its
/// solver-noise floor sits above that threshold, and the search spent 11–14 solves backtracking
/// to accept such a step — three times per solve before the stall stop fired (#2093). There the
/// line search tries the full step alone, and a rejected one ends the solve as converged
/// at the noise floor; an accepted one is kept (it often is: the noise can favour it). An
/// exact objective never takes this exit. Callers pass `enable_stall && !gnorm_improving`:
/// the stall stop's own plateau guard, so a solve whose gradient is still falling keeps
/// descending even when each step is flat.
fn step_below_noise_floor(enable_stall: bool, d: &[f64], g: &[f64], f: f64) -> bool {
    enable_stall && step_below_resolution(d, g, f)
}

/// Whether the full step along `d` predicts a decrease (`|∇f·d|`) no larger than the flat-step
/// threshold `INNER_FTOL_REL·(1 + |f|)`: a gain the objective cannot resolve, so no Armijo test
/// along `d` can verify it. [`step_below_noise_floor`] arms this on an ODE objective's noise
/// floor; [`exact_step_verified_by_gradient`] on an exact one's rounding.
fn step_below_resolution(d: &[f64], g: &[f64], f: f64) -> bool {
    let dg: f64 = d.iter().zip(g).map(|(di, gi)| di * gi).sum();
    dg < 0.0 && -dg <= INNER_FTOL_REL * (1.0 + f.abs())
}

/// On an **exact** objective (`!enable_stall`), or an ODE objective with an exact gradient
/// ([`verifies_by_gradient`], #3282), a step whose predicted gain is below the
/// objective's resolution ([`step_below_resolution`]) is taken when the gradient verifies it
/// ([`gradient_verified_step`]: the objective stays within its resolution and the gradient norm
/// at least halves), without a line search ([`Verdict::Verified`]); otherwise the step goes to
/// the line search as before. `None` when the rule does not apply, so the step was not tried.
///
/// Why (#2270): next to the mode the gain a good step can make is below the objective's rounding,
/// so the Armijo test reads noise. Measured on `examples/warfarin_iov` started from the previous
/// mode at ‖∇‖ = 25–28·`tol`: the full step's gain was ~1e-14 against `f ≈ 6`, the line search
/// backtracked to α ≈ 1e-10, accepted `f_new == f` there (`c1·α·∇f·d` is below ulp(f)), and the
/// same non-move repeated to `max_iter`, so the subject went to the Nelder–Mead fallback. The
/// gradient is exact and still resolves the mode. This never declares convergence: a verified step
/// is an accepted step, and the solve still stops only on `gnorm < tol` (#1527).
///
/// "Exact" is the objective, not the gradient: `!enable_stall` means the effective model is not an
/// ODE, and the gradient may still be finite differences (`gradient = fd`, a subject out of the
/// analytic scope, the per-point FD fallback, the IOV FD route). Measured on PR #2280 with
/// `gradient = fd`, base `main` → these rules, macOS arm64, every fit converged: `warfarin`
/// −280.359506 → −280.359505 at the default `inner_tol = 1e-5` and −280.359507 → −280.359505 at
/// 1e-8; `warfarin_iov` 205.091863 → 205.090480 and 205.091290 → 205.091104 (NONMEM 205.0903).
/// Below ~1e-9 an FD gradient cannot meet `inner_tol` at all, with or without these rules. The
/// same holds for [`curvature_pair_accepted`].
#[allow(clippy::too_many_arguments)]
fn exact_step_verified_by_gradient(
    obj: &dyn Fn(&[f64]) -> f64, prime: Option<&PrimeFn<'_>>, grad: &dyn Fn(&[f64]) -> Vec<f64>,
    x: &[f64], d: &[f64], f: f64, g: &[f64], stop_precond: Option<&[f64]>, enable_stall: bool,
    exact_grad: &GradExact<'_>,
) -> Option<Verdict> {
    if !verifies_by_gradient(enable_stall, exact_grad()) || !step_below_resolution(d, g, f) {
        return None;
    }
    #[cfg(test)]
    if enable_stall {
        ODE_GRADIENT_VERIFICATIONS.with(|c| c.set(c.get() + 1));
    }
    match gradient_verified_step(obj, prime, grad, x, d, f, g, stop_precond) {
        // The candidate's gradient came from finite differences: not a verification on an ODE
        // objective, whose FD gradient carries the solver's noise.
        Verdict::Verified(_, g_cand) if !verifies_by_gradient(enable_stall, exact_grad()) => {
            Some(Verdict::Rejected(Some(g_cand)))
        }
        verdict => Some(verdict),
    }
}

/// Whether every inner gradient the solve has taken so far is exact — none from finite
/// differences — read at each step before and after the candidate's gradient
/// ([`exact_step_verified_by_gradient`]). The provenance of the evaluations themselves, not a
/// scope prediction: a subject in the analytic scope can still fall back to FD at a declined
/// point, and one outside it (an IOV subject with correlated residual rows) can still be served
/// by the kernel's exact gradient (#3282 review). A solve that has taken one FD gradient stays
/// out of the ODE arm. Both callers also answer `false` on an objective that may be kinked
/// (`kink::kink_suspected`), whatever the gradient: there a gradient that halves is not
/// progress, and the kink escape runs from the stall stop the verified steps would pass.
type GradExact<'a> = dyn Fn() -> bool + 'a;

/// Whether a sub-resolution step is verified by the gradient before the line search
/// ([`exact_step_verified_by_gradient`]): on an exact objective (`!enable_stall`), whatever the
/// gradient (#2270), and on an ODE objective when every inner gradient so far was exact
/// ([`GradExact`]), #3282.
///
/// Why the ODE arm (#3282): next to the mode the gain a good step can make falls below the
/// objective's resolution there too, so the Armijo test reads rounding, while an exact gradient
/// still resolves the mode. Measured on the #3234 walk/twin crossing fixture
/// (`ode_reltol = 1e-10`, FOCEI, IOV, the fit's seeded warm solve, `tol = 1e-12`) re-solved
/// after moves of the mode of 7.2e-7 and 7.2e-6: the line search backtracked to α ≈ 1e-8 … 2e-6
/// and accepted `f_new == f`, the gradient norm stopped improving, and the stall stop fired at
/// ‖∇‖ 5.7e-7 and 1.4e-7, leaving η̂ 1.4e-8 and 4.7e-10 short of the mode a start 1e-3 off
/// reaches. With this arm both solves take full gradient-verified steps to ‖∇‖ < `tol`, ending
/// 1.8e-14 and 8.9e-15 from that mode. A finite-difference gradient on an ODE objective
/// (`gradient = fd`, the FD fallback) carries the solver's noise, so it keeps the line search
/// and its noise-floor stop. An unseeded warm solve still stops short there: its identity metric
/// is never shaped by steps this small (the absolute `sᵀy` test of
/// [`curvature_pair_accepted`]), so its full steps do not halve the gradient.
fn verifies_by_gradient(enable_stall: bool, exact_grad: bool) -> bool {
    !enable_stall || exact_grad
}

/// How far one step goes along `d`, for both BFGS drivers and the dense driver's
/// steepest-descent reset — written once so the three sites cannot drift (#2280 review).
///
/// In order: a gradient-verified sub-resolution step on an exact objective, or on an ODE one
/// with an exact gradient ([`exact_step_verified_by_gradient`]); else the backtracking line search, trying the full step
/// alone at an ODE objective's noise floor ([`step_below_noise_floor`]); there an unverifiable
/// step is convergence, not a failure, unless the gradient verifies it
/// ([`gradient_verified_step`]); and no sufficient-decrease step at all is a failure, so the
/// caller takes the Nelder–Mead fallback rather than accepting a non-stationary η̂. A step whose
/// end point already had its gradient evaluated hands it back (`g_new`), which the driver uses
/// instead of evaluating it again: a verified step, or a full step the verification rejected and
/// the line search then accepted.
#[allow(clippy::too_many_arguments)]
fn choose_step(
    obj: &dyn Fn(&[f64]) -> f64, prime: Option<&PrimeFn<'_>>, grad: &dyn Fn(&[f64]) -> Vec<f64>,
    x: &[f64], d: &[f64], g: &[f64], f_cur: f64, stop_precond: Option<&[f64]>, enable_stall: bool,
    exact_grad: &GradExact<'_>, gnorm_improving: bool, line_search_point: &mut [f64],
    short_line_search: bool,
) -> StepChoice {
    let verdict = exact_step_verified_by_gradient(
        obj,
        prime,
        grad,
        x,
        d,
        f_cur,
        g,
        stop_precond,
        enable_stall,
        exact_grad,
    );
    // The full step was already tried on the gradient: the noise-floor arm below would ask the
    // same question of the same point (#3282).
    let tried = verdict.is_some();
    let at_full_step = match verdict {
        Some(Verdict::Verified(f_new, g_new)) => {
            return StepChoice::Step { alpha: 1.0, f_new, g_new: Some(g_new) }
        }
        Some(Verdict::Rejected(g_full)) => g_full,
        None => None,
    };
    let floor = step_below_noise_floor(enable_stall && !gnorm_improving, d, g, f_cur);
    let (alpha, f_new) = backtracking_line_search(
        obj,
        prime,
        x,
        d,
        g,
        f_cur,
        line_search_point,
        short_line_search,
        floor,
    );
    if alpha == 0.0 && floor && tried {
        return StepChoice::ConvergedAtFloor;
    }
    if alpha == 0.0 && floor {
        return match gradient_verified_step(obj, prime, grad, x, d, f_cur, g, stop_precond) {
            Verdict::Verified(f_new, g_new) => {
                StepChoice::Step { alpha: 1.0, f_new, g_new: Some(g_new) }
            }
            Verdict::Rejected(_) => StepChoice::ConvergedAtFloor,
        };
    }
    if alpha == 0.0 {
        return StepChoice::Failed;
    }
    // A full step the verification rejected but the line search accepted lands where the
    // verification already took the gradient: `x + 1.0·d` is `x + d` bit for bit.
    StepChoice::Step { alpha, f_new, g_new: if alpha == 1.0 { at_full_step } else { None } }
}

/// [`choose_step`]'s outcome.
enum StepChoice {
    /// Take `x + alpha·d`, where the objective is `f_new` and, after a verified step, the
    /// gradient `g_new`.
    Step { alpha: f64, f_new: f64, g_new: Option<Vec<f64>> },
    /// At an ODE objective's noise floor no step is verifiable: the solve has converged.
    ConvergedAtFloor,
    /// No sufficient-decrease step: the solve has not converged.
    Failed,
}

/// Relative curvature a BFGS pair must carry to update the metric, beside the absolute
/// `sᵀy > 1e-12` (see [`curvature_pair_accepted`]).
const CURVATURE_PAIR_REL: f64 = 1e-8;

/// Whether an accepted step's pair `(s, y)` updates the BFGS metric: `sᵀy > 1e-12`, or — on an
/// **exact** objective (`!enable_stall`) — `sᵀy > CURVATURE_PAIR_REL·‖s‖·‖y‖`, positive curvature
/// resolvable relative to the pair itself, which does not depend on the step's length.
///
/// Why (#2270): the absolute test alone rejects every pair of a search whose steps are small, and
/// near the mode they all are: `sᵀy ≈ λ‖s‖²`. Measured on `nonmem_anchor/nested_levels_3` with
/// the IOV solve started from the previous mode (‖∇‖ = 7–28·`tol`, curvature ~1e4): `sᵀy` was
/// 1e-13–1e-14 from the second step on, so the metric stayed the identity, the search zigzagged
/// and stalled at ‖∇‖ ~ 2–3e-5 > `tol = 1e-5` until `max_iter`, and 24 solves went to Nelder–Mead.
/// The union only *adds* pairs, all in the small-step regime: a pair the absolute test accepted is
/// still accepted.
///
/// Not on an ODE objective: there a short step's `y` is the solver's gradient noise, and the
/// relative test admits it as curvature. Measured on `per_route_lag_matches_reconverged_fd`
/// (`reltol = 1e-12`): the reconverged-FD reference's EBE re-solves fell from 5.4e-8 to 1.04e-6
/// in stationarity with the relative arm on there. On an exact objective with a finite-difference
/// gradient the relative arm stays on; see [`exact_step_verified_by_gradient`] for what was
/// measured there.
fn curvature_pair_accepted(sy: f64, s_norm: f64, y_norm: f64, enable_stall: bool) -> bool {
    sy > 1e-12 || (!enable_stall && sy > CURVATURE_PAIR_REL * s_norm * y_norm)
}

fn l2_norm(v: &[f64]) -> f64 {
    v.iter().map(|vi| vi * vi).sum::<f64>().sqrt()
}

/// At the noise floor, whether the full step `x + d` that the objective could not verify is
/// verified by the **gradient** instead: the objective stays within its resolution
/// (`INNER_FTOL_REL·(1 + |f|)`, the flat-step threshold) and the gradient norm at least
/// halves. Returns the objective and the gradient there when it is, so the driver that takes the
/// step does not evaluate that gradient a second time ([`Verdict`]).
///
/// The objective-based stop treats "no resolvable decrease" as convergence, which is right
/// when the gradient carries the same noise. When the ODE is integrated tightly enough for
/// the gradient to stay accurate, it is not: measured on a route-lag fixture at
/// `reltol = 1e-12`, solves stopped this way at `‖∇l‖` up to 1.8e-6 against `tol = 1e-12`,
/// though the gradient there is good to ~1e-10 (#2093). The FOCEI marginal is not stationary
/// in η, so the miss enters the objective to first order. A gradient that halves is moving
/// toward the mode; noise does not halve it repeatedly, so on a noise-floored gradient this
/// returns `None` and the stop is unchanged. Costs one objective and one gradient.
fn gradient_verified_step(
    obj: &dyn Fn(&[f64]) -> f64, prime: Option<&PrimeFn<'_>>, grad: &dyn Fn(&[f64]) -> Vec<f64>,
    x: &[f64], d: &[f64], f: f64, g: &[f64], stop_precond: Option<&[f64]>,
) -> Verdict {
    let mut cand: Vec<f64> = crate::scratch::take_with_capacity(x.len());
    cand.extend(x.iter().zip(d).map(|(xi, di)| xi + di));
    let fc = match prime.and_then(|p| p(&cand)) {
        Some(f) => f,
        None => obj(&cand),
    };
    if !(fc.is_finite() && fc <= f + INNER_FTOL_REL * (1.0 + f.abs())) {
        crate::scratch::give(cand);
        return Verdict::Rejected(None);
    }
    let g_cand = grad(&cand);
    crate::scratch::give(cand);
    let gc = grad_norm_metric(&g_cand, stop_precond);
    if gc.is_finite() && gc < 0.5 * grad_norm_metric(g, stop_precond) {
        Verdict::Verified(fc, g_cand)
    } else {
        Verdict::Rejected(Some(g_cand))
    }
}

/// [`gradient_verified_step`]'s outcome. A rejected step still hands back the gradient it took
/// at `x + d`, when it took one: the line search that runs next may accept that same full step
/// (α = 1), and the driver then needs no second evaluation there (#2280).
enum Verdict {
    /// Take `x + d`: the objective and the gradient there.
    Verified(f64, Vec<f64>),
    /// Not verified; the gradient at `x + d` if it was evaluated.
    Rejected(Option<Vec<f64>>),
}

/// Consecutive accepted non-moves after which an exact-objective inner search gives up
/// ([`exact_search_stuck`]).
const INNER_NON_MOVE_LIMIT: u32 = 5;

/// Relative change of the gradient vector, `‖g_new − g‖ ≤ this·‖g‖`, within which an accepted
/// step that left the objective bit-for-bit unchanged is a non-move ([`exact_search_stuck`]).
/// The non-moves measured on #2497 changed the gradient by ~1e-9 of its norm; a search whose
/// gradient falls by 0.05% (under the stall stop's 0.1% norm-plateau guard) or rotates at
/// constant norm changes it by ≥ 5e-4 and is moving.
const INNER_NON_MOVE_GRAD_REL: f64 = 1e-6;

/// Step length, `‖s‖ ≤ this·(1 + ‖x‖)`, within which an accepted step is a non-move
/// ([`exact_search_stuck`]). Measured on the #2497 fixtures (`warfarin_iov`, `three_cpt_iv`,
/// the FREM fixture at `1e-10`): the objective-unchanged steps of a stuck search moved `x` by
/// 1e-18 … 3e-16 of `1 + ‖x‖`, so this sits six orders above them. A step longer than this
/// moved the iterate, whatever the objective and gradient read.
const INNER_NON_MOVE_STEP_REL: f64 = 1e-10;

/// True once an **exact**-objective search (`!enable_stall`) has taken
/// [`INNER_NON_MOVE_LIMIT`] consecutive accepted steps that are non-moves: the objective
/// bit-for-bit unchanged, the run's summed step length no more than
/// [`INNER_NON_MOVE_STEP_REL`]`·(1 + ‖x‖)`,
/// **and** the gradient vector, read at the step's end point, within
/// [`INNER_NON_MOVE_GRAD_REL`] of the one before it. A step that moved the iterate, or moved
/// the gradient — down, up, or round at constant norm — is a move and restarts the count. Shared by the dense and
/// L-BFGS drivers, which then return [`InnerExit::Stuck`].
///
/// Why (#2497): next to the mode `c1·α·∇f·d` falls below ulp(f), so the Armijo test accepts
/// `f_new == f` at a tiny backtracked `α`. That step moves `x` by ~`α·‖d‖`, leaves the
/// gradient where it was, and its curvature pair is too small to reshape the metric, so the
/// next iteration repeats it exactly. Measured at `inner_tol = 1e-10` on a 74-subject
/// one-compartment IIV+IOV FOCEI fit (the #2462 verification leg's tolerance), before this rule: 652 of 3996
/// IOV solves sat at ‖∇‖ 1e-8 … 2e-6 from iteration ~10 and repeated that non-move to
/// `max_iter = 200` before the fallback took them. Stopping hands them to the caller 190
/// iterations sooner at the same point. An ODE objective (`enable_stall`) has its own stall
/// stop and is not counted.
#[allow(clippy::too_many_arguments)]
fn exact_search_stuck(
    enable_stall: bool, f_old: f64, f_new: f64, g_old: &[f64], g_new: &[f64], step: &[f64],
    x_new: &[f64], streak: &mut NonMoveStreak,
) -> bool {
    let travelled = streak.travelled + l2_norm(step);
    let unmoved = || {
        if travelled > INNER_NON_MOVE_STEP_REL * (1.0 + l2_norm(x_new)) {
            return false;
        }
        let dg = g_old.iter().zip(g_new).map(|(a, b)| (b - a) * (b - a)).sum::<f64>().sqrt();
        dg <= INNER_NON_MOVE_GRAD_REL * l2_norm(g_old)
    };
    if !enable_stall && f_new == f_old && unmoved() {
        streak.count += 1;
        streak.travelled = travelled;
    } else {
        *streak = NonMoveStreak::default();
    }
    streak.count >= INNER_NON_MOVE_LIMIT
}

/// The run of non-moves [`exact_search_stuck`] is counting: how many, and the summed length of
/// their steps — a bound on how far the iterate has drifted since the run began, so steps that
/// are each short but add up to a real move are not a non-move.
#[derive(Clone, Copy, Debug, Default)]
struct NonMoveStreak {
    count: u32,
    travelled: f64,
}

/// True once the objective has failed to improve by more than `INNER_FTOL_REL·(1+|f|)`
/// for [`INNER_STALL_LIMIT`] consecutive accepted steps. Shared verbatim by the dense and
/// L-BFGS inner drivers so the two paths cannot drift apart on convergence (#555).
fn objective_stalled(f_old: f64, f_new: f64, stall: &mut u32) -> bool {
    if (f_old - f_new) <= INNER_FTOL_REL * (1.0 + f_old.abs()) {
        *stall += 1;
    } else {
        *stall = 0;
    }
    *stall >= INNER_STALL_LIMIT
}

/// Backtracking line search with an Armijo sufficient-decrease test, choosing
/// each successive trial step by **safeguarded quadratic interpolation** rather
/// than fixed halving. Fitting a quadratic through the known `f0`, the slope
/// `dg = ∇f·d`, and the latest trial value lands on (or near) the Armijo step in
/// far fewer evaluations than repeated `α ← α/2`, which on this inner objective
/// routinely needed ~20 backtracks and frequently exhausted the cap.
///
/// `f0` is the objective at `x`, supplied by the caller (the inner BFGS already
/// tracks it), so the line search no longer recomputes `obj(x)` on every call.
///
/// Returns `(alpha, f_at_x_plus_alpha_d)`. `alpha == 0.0` signals that no
/// sufficient-decrease step exists along `d` (non-descent direction, or the
/// directional decrease is below numerical resolution); the caller treats that
/// as a stationary point.
fn backtracking_line_search(
    obj: &dyn Fn(&[f64]) -> f64,
    prime: Option<&PrimeFn<'_>>,
    x: &[f64],
    d: &[f64],
    g: &[f64],
    f0: f64,
    x_new: &mut [f64],
    short_line_search: bool,
    // `step_below_noise_floor`: try the full step only; there is nothing a backtrack
    // could verify.
    single_trial: bool,
) -> (f64, f64) {
    let c1 = 1e-4;
    let dg: f64 = d.iter().zip(g.iter()).map(|(di, gi)| di * gi).sum();
    // Not a *finite* descent direction: nothing to do (caller falls back / stops).
    // `dg` must be finite as well as negative: a BFGS update that produced a
    // non-finite search direction gives `dg = ±inf`, and then `-dg·α²/denom`
    // below evaluates to `inf/inf = NaN`, which poisons `alpha` and makes the
    // `clamp` on the *next* trial panic (its bounds `0.1·α`/`0.5·α` become NaN).
    if !(dg < 0.0) || !dg.is_finite() {
        return (0.0, f0);
    }

    let mut alpha = 1.0;
    let trials = if single_trial { 1 } else { inner_line_search_trials(short_line_search) };
    for trial in 0..trials {
        for i in 0..x.len() {
            x_new[i] = x[i] + alpha * d[i];
        }
        // The full step is the one a quasi-Newton search nearly always keeps, and the point
        // whose gradient the driver takes next: score it with the pass that also yields that
        // gradient ([`PrimeFn`]). Later trials are value-only.
        let f_new = match prime.filter(|_| trial == 0).and_then(|p| p(&x_new)) {
            Some(f) => f,
            None => obj(&x_new),
        };
        if f_new.is_finite() && f_new <= f0 + c1 * alpha * dg {
            return (alpha, f_new);
        }
        // Minimiser of the quadratic matching f0, dg (slope at 0) and f_new at
        // the current alpha. Safeguard into [0.1·α, 0.5·α] so a flat/non-convex
        // sample still makes definite progress (never larger than plain halving,
        // never a near-zero collapse). A non-finite `f_new` (an out-of-domain
        // trial η where an absorption closed form leaves its convergence region
        // and returns ±inf/NaN) carries no interpolation information, so fall
        // back to plain halving — this also keeps `alpha` finite, so the clamp
        // bounds below can never become NaN.
        let denom = 2.0 * (f_new - f0 - dg * alpha);
        let alpha_quad = if f_new.is_finite() && denom > 0.0 {
            -dg * alpha * alpha / denom
        } else {
            0.5 * alpha
        };
        alpha = alpha_quad.clamp(0.1 * alpha, 0.5 * alpha);
        if alpha < 1e-16 {
            break;
        }
    }
    (0.0, f0)
}

/// Central-difference step of the FD inner gradient on an objective that never integrates,
/// per unit of `1 + |x|`, where only roundoff limits the difference.
const FD_GRADIENT_STEP: f64 = 1e-7;

/// Central-difference step of the FD inner gradient on an objective that integrates (#2868),
/// per unit of `1 + |η|`. An adaptive solve is a different function of η at every step
/// sequence, so a difference over `2e-7` reads the jump between two sequences as slope, and
/// the search stops on it at an EBE that is not the mode. On the full-TMDD fixture of #2845
/// (30 subjects, `rodas4`, `gradient = fd`, default tolerances, 25 `TVKON` points from 1.300
/// to 1.348, OFV against the analytic inner gradient at the same tolerance), the worst point
/// was 2.0 OFV off at `1e-7` and 0.0059 at `1e-3` (75.9 and 0.012 before #2939, which also
/// measured 0.135 at `1e-5`, 0.009 at `1e-4` and 0.205 at `1e-2`). Under `rk45`, whose step
/// sequence changes more often, `1e-7` leaves 109.3, `1e-4` left 0.506 and `1e-3` 0.125. At
/// `1e-5` / `1e-8` the roundoff step leaves 0.57 and the step
/// [`integrating_fd_step`] gives 0.0011; at `1e-6` / `1e-9`, 0.0007 and 0.0007. Taking the
/// difference at the tightened [`ODE_FD_JACOBIAN_RELTOL`] did no better at `1e-3` and cost
/// 6× the wall. Same value as [`ODE_FD_JACOBIAN_STEP`], for the same reason. This is the step
/// at [`ODE_FD_GRADIENT_STEP_RELTOL`]; [`integrating_fd_step`] scales it to the fit's.
const ODE_FD_GRADIENT_STEP: f64 = 1e-3;

/// The `ode_reltol` at which the integrating step is [`ODE_FD_GRADIENT_STEP`]: the default.
const ODE_FD_GRADIENT_STEP_RELTOL: f64 = crate::ode::solver::DEFAULT_RELTOL;

/// The integrating step of the FD inner gradient at `ode_reltol = reltol` (#2868):
/// [`ODE_FD_GRADIENT_STEP`] scaled by `(reltol / 1e-4)^(1/3)`, between [`FD_GRADIENT_STEP`]
/// and [`ODE_FD_GRADIENT_STEP`]. A central difference errs by `h²·f‴/6` from truncation and by
/// `ε/h` from noise in the objective, so its best step grows as `ε^(1/3)`, and the integrator's
/// noise is of order `ode_reltol`. A fixed `1e-3` is too long at a tight tolerance: on
/// `examples/warfarin_sde` at `1e-6` / `1e-8`, from six starts (every θ scaled by 0.90 to 1.10),
/// it ended a median 0.009 OFV above the roundoff step, while this rule (`2.15e-4` there)
/// ended 0.0013 below it, at a median wall ratio of 1.06 (0.81 to 1.30 per start). Exactly
/// `1e-3` at the default, so the default-tolerance TMDD figures above stand. At an `ode_reltol`
/// looser than the default the step stays at `1e-3`, a direction no fit has measured.
fn integrating_fd_step(reltol: f64) -> f64 {
    (ODE_FD_GRADIENT_STEP * (reltol / ODE_FD_GRADIENT_STEP_RELTOL).pcbrt())
        .clamp(FD_GRADIENT_STEP, ODE_FD_GRADIENT_STEP)
}

/// [`integrating_fd_step`] at the tolerance `model` integrates at on this thread, where the
/// fit's override is in force; `None` when it never integrates adaptively. That is a model
/// with no integrator, and one whose solve resolves to the matrix exponential
/// ([`OdeMethod::Linear`](crate::ode::OdeMethod::Linear), #852): exact to roundoff, so a long
/// step only adds truncation error. On `examples/emax_pkpd` (on that path under the default
/// `auto`) at seven fixed θ scaled by 0.90 to 1.10, `1e-3` left the FD route 3.6e-5 OFV from the
/// analytic one where `1e-7` left 1.1e-5. A segment the propagator declines is integrated at
/// the roundoff step, as before #2868; no measured fit has declined one. A closed-form transit
/// or inverse-Gaussian absorption model counts its ODE twin as its integrator, so it gets the
/// step too, and the inner solves take it only at an iterate the twin serves (their per-iterate
/// stall predicate).
fn model_integrating_fd_step(model: &CompiledModel) -> Option<f64> {
    let opts = model.integrator_spec()?.effective_solver_opts();
    (opts.method != crate::ode::OdeMethod::Linear).then(|| integrating_fd_step(opts.reltol))
}

/// Central finite difference gradient (optimized step size)
fn gradient_fd(obj: &dyn Fn(&[f64]) -> f64, x: &[f64], n: usize) -> Vec<f64> {
    gradient_fd_step(obj, x, None, n, FD_GRADIENT_STEP)
}

/// The gradient where the objective has no value: none, which ends a search there. A difference
/// between two such points is that same zero, at the price of `4n` failed solves, and next to the
/// domain it is the height of the `1e20` rail over the step length, not a slope.
fn no_gradient(n: usize) -> Vec<f64> {
    vec![0.0; n]
}

/// Whether the objective has a value at `x`.
fn has_value(obj: &dyn Fn(&[f64]) -> f64, x: &[f64]) -> bool {
    crate::stats::likelihood::is_usable_subject_nll(obj(x))
}

/// The inner search's FD gradient: [`gradient_fd`] on an objective that never integrates, the
/// given `integrating_step` on one that does — `Some` exactly when
/// [`model_integrating_fd_step`] gives one and the inner solve's per-iterate
/// [`inner_stall_enabled_at`] / [`inner_stall_enabled_at_iov`] holds. `origin` is the point
/// the integrating step scales from, `x − origin` being η: the IOV search moves `ψ = η + μ`,
/// and a step scaled by `|ψ|` would grow with the typical value `μ` carries. `None` is the
/// origin. The roundoff step ignores it, so an objective that never integrates differences
/// exactly as before #2868.
///
/// Where an evaluation of the integrating difference leaves a segment unfinished, the gradient
/// is the roundoff one (#3145). The integrating step is sized for an integrator error of order
/// `ode_reltol`, which a solve that ran out of steps does not have. Such points are reached on
/// outer trials the EBE guard goes on to reject. On an 8-state `auto` model whose inner gradient
/// is otherwise analytic, the recorders declined there, and the integrating step let more of those
/// searches converge: of the solves that differenced, the fit needed 68 to reach the 17
/// unconverged the guard stops at, against 36 here and at the roundoff step, at up to a minute
/// each (3407 s against 2165 s and 2127 s for the fit, with identical results). The check reads
/// the solver counters of the evaluations the difference makes anyway; only a declined one costs a
/// second difference. On the TMDD fixture above it moves only `rk45`: worst point 0.103 OFV from
/// the analytic route, 0.129 without it (Linux), for 7% more wall.
fn ebe_gradient_fd(
    obj: &dyn Fn(&[f64]) -> f64, x: &[f64], origin: Option<&[f64]>, n: usize,
    integrating_step: Option<f64>,
) -> Vec<f64> {
    let integrated = integrating_step.and_then(|step| {
        let (g, stats) =
            crate::ode::solver::with_solver_stats(|| gradient_fd_step(obj, x, origin, n, step));
        (stats.kept_unfinished_segments() == 0).then_some(g)
    });
    #[cfg(test)]
    EBE_FD_CALLS.with(|c| {
        if let Some(calls) = c.borrow_mut().as_mut() {
            let taken = integrating_step.filter(|_| integrated.is_some());
            calls.push((taken, origin.map(<[f64]>::to_vec)));
        }
    });
    integrated.unwrap_or_else(|| gradient_fd(obj, x, n))
}

/// Central differences of `obj` at `x`, coordinate `i` stepped by
/// `step · (1 + |x[i] − origin[i]|)` (the origin past its end, or when `None`, is 0).
fn gradient_fd_step(
    obj: &dyn Fn(&[f64]) -> f64, x: &[f64], origin: Option<&[f64]>, n: usize, step: f64,
) -> Vec<f64> {
    let t0 = GRADIENT_TIMINGS.start();
    let mut g = vec![0.0; n];
    let mut x_work = x.to_vec();
    for i in 0..n {
        let o = origin.and_then(|o| o.get(i)).copied().unwrap_or(0.0);
        let h = step * (1.0 + (x[i] - o).abs());
        x_work[i] = x[i] + h;
        let fp = obj(&x_work);
        x_work[i] = x[i] - h;
        let fm = obj(&x_work);
        g[i] = (fp - fm) / (2.0 * h);
        x_work[i] = x[i];
    }
    GRADIENT_TIMINGS.record_fd(t0);
    g
}

/// Central-difference step of the FD Jacobian on a model that never integrates, where only
/// roundoff limits the difference.
const FD_JACOBIAN_STEP: f64 = 1e-6;

/// Central-difference step of the FD Jacobian on a model with an integrator (#2701), per unit
/// of `1 + |η|`. Integration error reaches `H` as `error / step`, so a step sized for roundoff
/// lets the integrator set the determinant term. On the 8-state neutropenia model (6 worst
/// subjects, OFV −3.6510 once `H` is resolved) the step alone, at the fit's `1e-4` / `1e-6`,
/// measured 71.6 at `1e-6`, 44.3 at `1e-5`, 17.5 at `1e-4` and −2.2 at `1e-3`. Truncation is
/// `O(step²)`: `1e-3` and `3e-3` agree to 1e-4 OFV at every tolerance from `1e-7` down.
const ODE_FD_JACOBIAN_STEP: f64 = 1e-3;

/// `ode_reltol` / `ode_abstol` the FD Jacobian integrates at, at most (#2701). Unlike the
/// covariance plateau (`1e-6` / `1e-8`) this one is measured against a difference of step
/// [`ODE_FD_JACOBIAN_STEP`]: at that step on the same model (256 subjects, `H` resolved at
/// −289.8764), `1e-7` / `1e-9` left 1.2e-2 OFV, this 5.3e-3, `1e-9` / `1e-12` 2.4e-4.
pub(crate) const ODE_FD_JACOBIAN_RELTOL: f64 = 1e-8;
pub(crate) const ODE_FD_JACOBIAN_ABSTOL: f64 = 1e-10;

/// How much the step budget grows under [`fd_jacobian_ode_override`]. Tightening the default
/// `ode_reltol` 10⁴× costs an order-`p` stepper 10^(4/p) more steps: ~6× for rk45, ~22× for
/// rosenbrock23. A cap, paid only by a solve that needs it.
pub(crate) const ODE_FD_JACOBIAN_MAX_STEPS_FACTOR: usize = 32;

/// The ODE solver override the FD Jacobian integrates under, or `None` when the model has no
/// integrator. A fit already at least that tight keeps its tolerances and still gets the
/// budget and [`with_fd_jacobian_integration`]'s health check: a perturbed solve can fail where
/// the prediction pass at η̂ does not, and no other diagnostic sees it. Every field is pinned,
/// so the fit's `ode_method` and budgets reach the Jacobian. Read on the thread that solves,
/// where the fit's override is in force.
fn fd_jacobian_ode_override(
    model: &CompiledModel,
) -> Option<crate::ode::solver::OdeSolverOverride> {
    let eff = model.integrator_spec()?.effective_solver_opts();
    Some(crate::ode::solver::OdeSolverOverride {
        reltol: Some(eff.reltol.min(ODE_FD_JACOBIAN_RELTOL)),
        abstol: Some(eff.abstol.min(ODE_FD_JACOBIAN_ABSTOL)),
        max_steps: Some(eff.max_steps.saturating_mul(ODE_FD_JACOBIAN_MAX_STEPS_FACTOR)),
        method: Some(eff.method),
        stiff_abort_after: Some(eff.stiff_abort_after),
        auto_switch: Some(eff.auto_switch),
    })
}

/// The step `difference` takes per unit of `1 + |η|`, and the tolerance it runs at (#2701).
///
/// `H` enters FOCE/FOCEI through `log|Ω⁻¹ + HᵀR⁻¹H|`, so integration error in `H` raises the
/// objective at an unchanged mode and residuals: on the neutropenia model, `H` differenced at
/// the fit's tolerance cost 30 OFV on 256 subjects and about 1450 on 5111. The predictions
/// and the EBE search keep the fit's tolerance, exactly as beside an exact analytic Jacobian.
///
/// The override reaches this thread alone, which is all the differences use: they run inside
/// one subject's work, on one worker.
///
/// A tighter solve can fail where the fit's own does not, and a failed one need not look
/// failed: a step force-accepted at `min_dt` finishes the segment over the error test, so the
/// difference stays finite without meeting the tolerance. So the pass
/// is accepted only if it is finite and the trajectories it **kept** have no unfinished segment
/// and no clamped step. An `auto` attempt the guard discarded and re-solved cleanly does not
/// count against it. Otherwise it is redone at the fit's own settings with the same step, and
/// counted in [`FD_H_REDONE`], which is how the fit reports it to the user.
fn with_fd_jacobian_integration(
    model: &CompiledModel, n_obs: usize, n_eta: usize,
    mut difference: impl FnMut(f64) -> DMatrix<f64>,
) -> DMatrix<f64> {
    // No Gaussian rows (doses only, or endpoint rows only): `H` is `0 × n_eta`, with nothing
    // to difference and no tolerance to miss (#3245).
    if n_obs == 0 {
        return DMatrix::zeros(0, n_eta);
    }
    #[cfg(test)]
    FD_JACOBIAN_BUILDS.with(|c| c.set(c.get() + 1));
    let step =
        if model.integrator_spec().is_some() { ODE_FD_JACOBIAN_STEP } else { FD_JACOBIAN_STEP };
    if let Some(tight) = fd_jacobian_ode_override(model) {
        let stats = crate::ode::solver::SolverStatsScope::enter();
        let h = {
            let _tight = crate::ode::solver::arm_ode_solver_override(tight);
            difference(step)
        };
        let solved = stats.collected();
        let met_tolerance =
            solved.kept_unfinished_segments() == 0 && solved.kept_clamped_steps() == 0;
        if met_tolerance && h.iter().all(|v| v.is_finite()) {
            return h;
        }
        FD_H_REDONE.with(|c| c.set(c.get() + 1));
    }
    difference(step)
}

thread_local! {
    /// FD Jacobians on this thread that [`with_fd_jacobian_integration`] redid at the fit's
    /// tolerance. Read as a difference around one subject's `H`, on the thread that built it.
    static FD_H_REDONE: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

#[cfg(test)]
thread_local! {
    /// FD η-Jacobians [`with_fd_jacobian_integration`] built on this thread (#3245).
    static FD_JACOBIAN_BUILDS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

/// FD Jacobians redone on this thread so far, read on either side of building one `H`.
fn fd_h_redone_on_this_thread() -> usize {
    FD_H_REDONE.with(|c| c.get())
}

/// How many subjects' `H` at the final estimates fell back to the fit's own settings because
/// the Jacobian's pass could not meet its tolerance (#2701). Not for a `[mixture]` fit, whose
/// objective reads every contributing class's `H`: `mixture_ofv` reads
/// [`EbeResult::fd_h_redone`] for those.
///
/// A second pass over the subjects, because no objective evaluation carries a report out of
/// the inner loop, and because the reported objective reads this `H` and no earlier one. It
/// builds `H` through [`ebe_h_matrix_of`], the route the fit took, so a subject on an exact
/// Jacobian counts nothing, at the cost of one first-order sweep per subject.
///
/// `0` without building anything on a model that never integrates. A subject the fit reported
/// no EBE or no κ̂ for is skipped.
pub(crate) fn fd_h_subjects_redone(
    model: &CompiledModel, population: &Population, params: &ModelParameters,
    etas: &[DVector<f64>], kappas: &[Vec<DVector<f64>>],
) -> usize {
    use rayon::prelude::*;
    if fd_jacobian_ode_override(model).is_none() {
        return 0;
    }
    let fit = crate::parser::model_parser::rhs_regcode::kernel_jit::current_fit();
    population
        .subjects
        .par_iter()
        .enumerate()
        .filter(|&(i, subject)| {
            let Some(eta) = etas.get(i) else {
                return false;
            };
            let subject_kappas = kappas.get(i).map_or(&[][..], Vec::as_slice);
            if iov_route(model, subject) && subject_kappas.is_empty() {
                return false;
            }
            let before = fd_h_redone_on_this_thread();
            crate::parser::model_parser::rhs_regcode::kernel_jit::in_fit(fit, || {
                ebe_h_matrix_of(model, subject, params, eta.as_slice(), subject_kappas)
            });
            fd_h_redone_on_this_thread() > before
        })
        .count()
}

/// Central differences of `predict` over η (`n_obs × n_eta`), at the step
/// [`with_fd_jacobian_integration`] chooses.
fn fd_jacobian_of(
    model: &CompiledModel, subject: &Subject, eta: &[f64],
    predict: &mut dyn FnMut(&[f64]) -> Vec<f64>,
) -> DMatrix<f64> {
    let (n_obs, n_eta) = (subject.obs_times.len(), eta.len());
    with_fd_jacobian_integration(model, n_obs, n_eta, |eps| {
        let mut h = DMatrix::zeros(n_obs, n_eta);
        let mut eta_pert = eta.to_vec();
        for j in 0..n_eta {
            let h_step = eps * (1.0 + eta[j].abs());
            eta_pert[j] = eta[j] + h_step;
            let preds_plus = predict(&eta_pert);
            eta_pert[j] = eta[j] - h_step;
            let preds_minus = predict(&eta_pert);
            for i in 0..n_obs {
                h[(i, j)] = (preds_plus[i] - preds_minus[i]) / (2.0 * h_step);
            }
            eta_pert[j] = eta[j];
        }
        h
    })
}

/// [`compute_jacobian_fd`] of an SDE model: its predictions are the filter's
/// (`ekf_rows`, #1285), which read σ and the observations.
fn sde_jacobian_fd(
    model: &CompiledModel, subject: &Subject, params: &ModelParameters, eta: &[f64],
) -> DMatrix<f64> {
    let ruv_mult = model.ruv_obs_mult(subject, &params.theta);
    fd_jacobian_of(model, subject, eta, &mut |e| {
        crate::stats::likelihood::ekf_rows(
            model,
            subject,
            &params.theta,
            e,
            &params.sigma.values,
            &params.residual_correlations,
            ruv_mult.as_deref(),
        )
        .0
    })
}

/// Compute Jacobian H = d(predictions)/d(eta) via finite differences.
/// H is n_obs x n_eta.
///
/// Reuses a caller-owned `EventPkParams` scratch and an optional
/// pre-built `EventSchedule` so each of the `2 * n_eta` perturbed
/// prediction calls avoids the per-event-param Vec allocation and
/// the per-call event-merge sort.
fn compute_jacobian_fd(
    model: &CompiledModel, subject: &Subject, theta: &[f64], eta: &[f64],
    scratch: &mut pk::EventPkParams, schedule: Option<&pk::event_driven::EventSchedule>,
) -> DMatrix<f64> {
    let mut h = fd_jacobian_of(model, subject, eta, &mut |e| {
        pk::compute_predictions_with_tv_into_with_schedule(
            model, subject, theta, e, scratch, schedule,
        )
    });

    // Overwrite FREM pseudo-observation rows with exact analytical Jacobian.
    // For FREMTYPE > 0 observations, prediction = theta[k] + eta[m], so
    // ∂Y/∂η_j = 1 if j == m, 0 otherwise. The FD values for these rows
    // are noisy (esp. cross-terms that should be exactly 0) and corrupt
    // the posterior Hessian used by the IS proposal.
    overwrite_frem_pseudo_obs_rows(&mut h, model, subject, eta.len());

    h
}

/// Run inner loop for all subjects (parallel via rayon).
/// Warm-starts from previous EBEs when available.
#[cfg(test)]
pub(crate) fn run_inner_loop(
    model: &CompiledModel, population: &Population, params: &ModelParameters, max_iter: usize,
    tol: f64,
) -> (Vec<DVector<f64>>, Vec<DMatrix<f64>>, InnerLoopStats, Vec<Vec<DVector<f64>>>) {
    run_inner_loop_warm(model, population, params, max_iter, tol, None, None, 0, 0)
}

/// Run inner loop with optional warm-start EBEs and optional mu-referencing shift.
///
/// `prev_etas` — previous-iteration EBEs in eta_true space (used as warm starts).
/// `mu_k`      — mu shift vector from `compute_mu_k`; `None` means no mu-referencing.
/// `min_obs`   — subjects with fewer observations than this are excluded from the
///               `n_unconverged` count in `InnerLoopStats` (but still run normally).
///               Pass `0` to count all subjects regardless of observation count.
///
/// Returns `(eta_hats, h_matrices, stats, kappas_per_subject)`.
/// `kappas_per_subject[i]` contains per-occasion kappa EBEs for subject i; it is
/// empty for non-IOV subjects or when `model.n_kappa == 0`.
#[allow(clippy::too_many_arguments)]
pub fn run_inner_loop_warm(
    model: &CompiledModel, population: &Population, params: &ModelParameters, max_iter: usize,
    tol: f64, prev_etas: Option<&[DVector<f64>]>, mu_k: Option<&[f64]>, min_obs: usize,
    restarts: usize,
) -> (Vec<DVector<f64>>, Vec<DMatrix<f64>>, InnerLoopStats, Vec<Vec<DVector<f64>>>) {
    // A population handed as read has no level cells under nested levels; give them here, as
    // `fit()` does, rather than have every subject refused (#3004).
    let cells = crate::stats::nested_levels::with_level_cells(model, population);
    let population = &*cells;
    let (etas, h_matrices, stats, kappas, _) = run_inner_loop_warm_map(
        model,
        population,
        params,
        max_iter,
        tol,
        prev_etas,
        mu_k,
        min_obs,
        restarts,
        InnerSolvePolicy::default(),
        None,
        |_, _| (),
    );
    (etas, h_matrices, stats, kappas)
}

/// [`run_inner_loop_warm`] with the stage's BFGS seed ([`InnerHessianSeed::for_options`]).
/// The estimation stages call this; the public entry point above is the unseeded solve.
#[allow(clippy::too_many_arguments)]
pub(crate) fn run_inner_loop_warm_seeded(
    model: &CompiledModel,
    population: &Population,
    params: &ModelParameters,
    max_iter: usize,
    tol: f64,
    prev_etas: Option<&[DVector<f64>]>,
    mu_k: Option<&[f64]>,
    min_obs: usize,
    restarts: usize,
    seed: InnerHessianSeed,
    // The stage whose marginal these EBEs feed. The residual-variance convention is
    // derived from it here ([`EbeVariance::for_options`]) rather than handed in, so no
    // caller can pass a convention that disagrees with its own options (#1722).
    stage: &crate::types::FitOptions,
    // What `prev_etas` are: a solve's output keeps an exactly-zero EBE warm.
    prev: PrevEtas,
) -> (Vec<DVector<f64>>, Vec<DMatrix<f64>>, InnerLoopStats, Vec<Vec<DVector<f64>>>) {
    let (etas, h_matrices, stats, kappas, _) = run_inner_loop_warm_map(
        model,
        population,
        params,
        max_iter,
        tol,
        prev_etas,
        mu_k,
        min_obs,
        restarts,
        InnerSolvePolicy { seed, ..InnerSolvePolicy::for_stage(stage, model) }.with_prev_etas(prev),
        // Not cancellable mid-pass (#574): this entry point feeds final readout passes,
        // Gauss–Newton and the trust region, which would carry a placeholder into a
        // returned result or an accepted state. Those poll at their own boundaries.
        None,
        |_, _| (),
    );
    (etas, h_matrices, stats, kappas)
}

/// Finish subject-local work on the same worker immediately after its EBE solve,
/// before the population barrier. The FOCE outer loop uses this to score the
/// marginal without launching another subject pass. Results retain subject order.
#[allow(clippy::too_many_arguments, clippy::type_complexity)]
pub(crate) fn run_inner_loop_warm_map<T: Send + Default>(
    model: &CompiledModel, population: &Population, params: &ModelParameters, max_iter: usize,
    tol: f64, prev_etas: Option<&[DVector<f64>]>, mu_k: Option<&[f64]>, min_obs: usize,
    restarts: usize, policy: InnerSolvePolicy, cancel: Option<&crate::cancel::CancelFlag>,
    finish_subject: impl Fn(&Subject, &EbeResult) -> T + Sync,
) -> (Vec<DVector<f64>>, Vec<DMatrix<f64>>, InnerLoopStats, Vec<Vec<DVector<f64>>>, Vec<T>) {
    run_inner_loop_warm_map_impl(
        model,
        population,
        params,
        max_iter,
        tol,
        prev_etas,
        None,
        mu_k,
        min_obs,
        restarts,
        None,
        policy,
        cancel,
        None,
        finish_subject,
    )
}

/// Same as [`run_inner_loop_warm_map`], but reuses a [`build_schedule_cache`] built once per
/// fit instead of paying a fresh [`cacheable_schedule`] rebuild for every subject on every
/// outer-loop evaluation. See [`find_ebe_cached`].
#[allow(clippy::too_many_arguments, clippy::type_complexity)]
pub(crate) fn run_inner_loop_warm_map_cached<T: Send + Default>(
    model: &CompiledModel, population: &Population, params: &ModelParameters, max_iter: usize,
    tol: f64, prev_etas: Option<&[DVector<f64>]>, mu_k: Option<&[f64]>, min_obs: usize,
    restarts: usize, schedules: &[Option<pk::event_driven::EventSchedule>],
    policy: InnerSolvePolicy, cancel: Option<&crate::cancel::CancelFlag>,
    guard_stop: Option<&GuardStop>, finish_subject: impl Fn(&Subject, &EbeResult) -> T + Sync,
) -> (Vec<DVector<f64>>, Vec<DMatrix<f64>>, InnerLoopStats, Vec<Vec<DVector<f64>>>, Vec<T>) {
    run_inner_loop_warm_map_impl(
        model,
        population,
        params,
        max_iter,
        tol,
        prev_etas,
        None,
        mu_k,
        min_obs,
        restarts,
        Some(schedules),
        policy,
        cancel,
        guard_stop,
        finish_subject,
    )
}

/// [`run_inner_loop_warm_map_cached`] from **predicted** starts (#2549): `prev_etas` are the
/// first-order predictions `η̂ + (dη̂/dx)·Δx` of the outer loop's warm-start predictor and
/// `predicted_from` the modes they were predicted from, with the carried seeds.
///
/// The prediction is the mode's exact first-order expansion, so on a smooth stretch of the
/// trajectory every subject solves from it and this is the plain warm pass, bit for bit. A
/// long line-search trial can still extrapolate a start out of its basin, where the
/// solve fails outright from it ([`solve_failed`]: a hard reject or a non-finite
/// objective); such a subject is solved again from its previous mode and keeps the lower
/// objective. The retry is triggered by a failed solve, not by a bound on the step, so it
/// changes nothing where the prediction works (#2549 review r2 #3).
#[allow(clippy::too_many_arguments, clippy::type_complexity)]
pub(crate) fn run_inner_loop_predicted_map_cached<T: Send + Default>(
    model: &CompiledModel, population: &Population, params: &ModelParameters, max_iter: usize,
    tol: f64, prev_etas: &[DVector<f64>], predicted_from: PredictedFromAll<'_>,
    mu_k: Option<&[f64]>, min_obs: usize, restarts: usize,
    schedules: Option<&[Option<pk::event_driven::EventSchedule>]>, policy: InnerSolvePolicy,
    cancel: Option<&crate::cancel::CancelFlag>, guard_stop: Option<&GuardStop>,
    finish_subject: impl Fn(&Subject, &EbeResult) -> T + Sync,
) -> (Vec<DVector<f64>>, Vec<DMatrix<f64>>, InnerLoopStats, Vec<Vec<DVector<f64>>>, Vec<T>) {
    run_inner_loop_warm_map_impl(
        model,
        population,
        params,
        max_iter,
        tol,
        Some(prev_etas),
        Some(predicted_from),
        mu_k,
        min_obs,
        restarts,
        schedules,
        policy,
        cancel,
        guard_stop,
        finish_subject,
    )
}

/// Replace a predicted start whose objective `at_start` is not usable (not finite, or on the
/// `SUBJECT_SENTINEL_NLL` rail) by the mode it was predicted from ([`find_ebe_cached_from`]).
///
/// Not by the mode wherever that scores lower: both are starts for one minimisation, but on
/// `pk2_big` under Laplace (#2585, ten `PERT = 0.3` starts) taking the lower one changed
/// which starts ended in a poor optimum without changing how many (one went from −3485.208
/// to −2688.01), the path dependence the predictor's smoothness argument predicts.
/// Returns whether it did.
fn start_at_fallback_if_unusable(at_start: f64, eta: &mut [f64], fallback: &[f64]) -> bool {
    let given_up = !crate::stats::likelihood::is_usable_subject_nll(at_start);
    if given_up {
        eta.copy_from_slice(fallback);
    }
    given_up
}

/// Whether an inner solve failed outright from its start: hard-rejected there, or ending on
/// an objective that is not usable (not finite, or on the `SUBJECT_SENTINEL_NLL` rail). Not
/// an unconverged or Nelder–Mead-certified end: on an ODE model
/// that is routinely the RK45 gradient-noise floor blocking `‖g‖ < tol` at a genuine mode
/// (#555), so treating it as a failed start re-solved healthy predictions and changed the
/// trajectory (`mm` 62 → 67 outer iterations, `ctmm_pd_2state` 130 → 145).
fn solve_failed(ebe: &EbeResult) -> bool {
    ebe.hard_reject || !crate::stats::likelihood::is_usable_subject_nll(ebe.nll)
}

/// The result of a search with no objective at any `η`: FOCE's residual variance is held at the
/// prediction for `η = 0`, and that solve did not finish
/// ([`variance_preds_missing`](crate::stats::likelihood::variance_preds_missing)). It is what a
/// search ends on whose individual solve fails everywhere: the start, unconverged, with no `H`.
/// The marginals make the same check, so none scores this start as if it were a mode.
fn undefined_ebe(
    model: &CompiledModel, subject: &Subject, eta: &[f64], kappas: Vec<DVector<f64>>,
) -> EbeResult {
    EbeResult {
        eta: DVector::from_column_slice(eta),
        h_matrix: DMatrix::from_element(subject.obs_times.len(), model.n_eta, f64::NAN),
        fd_h_redone: false,
        terminal_hessian: None,
        ipreds: None,
        converged: false,
        used_fallback: false,
        nm_polished: false,
        nll: SUBJECT_SENTINEL_NLL,
        kappas,
        hard_reject: false,
        screen_moved: false,
        twin_moved: false,
        kink_stall: false,
        iov_scan_moved: false,
    }
}

/// What a subject skipped by a cooperative cancel reports in place of its EBE (#574).
///
/// `hard_reject` makes the outer EBE guard reject the trial and `nll = +inf` keeps the
/// placeholder out of any OFV it might be summed into, so a cancelled pass can never be
/// accepted as an improvement. The shapes match a real result (η length `n_eta`, an
/// `n_obs × n_eta` zero H, one κ per occasion) so no consumer indexes out of bounds on the
/// way out; `fit()` returns `Err("cancelled by user")` before any of it is reported.
fn cancelled_ebe_placeholder(
    model: &CompiledModel, subject: &Subject, init: Option<&[f64]>,
) -> EbeResult {
    // A joint warm start (`η̂` then each cell's κ̂, #2261) leads with `η̂`.
    let eta = match init {
        Some(e) if e.len() >= model.n_eta => DVector::from_column_slice(&e[..model.n_eta]),
        _ => DVector::zeros(model.n_eta),
    };
    let n_occ = kappa_group_count(model, subject);
    EbeResult {
        eta,
        h_matrix: DMatrix::zeros(subject.obs_times.len(), model.n_eta),
        fd_h_redone: false,
        terminal_hessian: None,
        ipreds: None,
        converged: false,
        used_fallback: false,
        nm_polished: false,
        nll: f64::INFINITY,
        kappas: vec![DVector::zeros(model.n_kappa); n_occ],
        hard_reject: true,
        screen_moved: false,
        twin_moved: false,
        kink_stall: false,
        iov_scan_moved: false,
    }
}

/// Stops an outer evaluation's inner pass once the EBE convergence guard's rejection of it
/// is certain (#2709).
///
/// The guard (`outer_optimizer::ebe_guard_rejects`) rejects an evaluation on any hard start
/// rejection, or on more than `max_unconverged_frac` of the subjects unconverged; a rejected
/// evaluation is scored by a penalty that depends on the outer point alone, and no gradient
/// pass runs there. Both counts only grow as subjects finish, so once either is past its
/// threshold no subject still to be solved can change what the outer optimizer receives.
/// The remaining subjects get the #574 cancel placeholder instead of a solve. The
/// placeholder is a hard rejection, so a stopped pass is always rejected.
///
/// Counts mirror the end-of-pass [`InnerLoopStats`] exactly: an unconverged subject counts
/// only with at least `min_obs` scored rows, a hard rejection counts regardless. They are
/// taken from the subjects actually solved, so on a stopped pass they are lower bounds,
/// and with more than one worker which subjects were solved depends on scheduling.
pub(crate) struct GuardStop {
    n_subj: usize,
    min_obs: usize,
    max_unconverged_frac: f64,
    unconverged: AtomicUsize,
    start_rejected: AtomicUsize,
    fallback: AtomicUsize,
    nm_polished: AtomicUsize,
    solved: AtomicUsize,
    stopped: AtomicBool,
}

impl GuardStop {
    /// A token for one pass over `n_subj` subjects, judged as `ebe_guard_rejects` judges it.
    pub(crate) fn new(n_subj: usize, min_obs: usize, max_unconverged_frac: f64) -> Self {
        Self {
            n_subj,
            min_obs,
            max_unconverged_frac,
            unconverged: AtomicUsize::new(0),
            start_rejected: AtomicUsize::new(0),
            fallback: AtomicUsize::new(0),
            nm_polished: AtomicUsize::new(0),
            solved: AtomicUsize::new(0),
            stopped: AtomicBool::new(false),
        }
    }

    /// Records a finished subject's result and stops the pass when rejection is certain.
    ///
    /// "Certain" means the full pass's evaluation is rejected whatever the remaining subjects
    /// do. A hard rejection makes it certain at once. An unconverged count past the fraction
    /// threshold makes it certain because the count only grows: on a finite OFV the guard's
    /// fraction arm fires, and a non-finite OFV is rejected by the objective's own
    /// non-finite arm. The optimizer receives the same penalty either way.
    ///
    /// What can differ is which counter the rejection lands in. The objective is not known
    /// until every subject is scored, and the token fires before then, so it cannot tell
    /// the two cases apart. A stopped evaluation is always counted as a guard rejection
    /// (`FitResult.ebe_convergence_warnings`). The full pass, had its OFV been non-finite
    /// with only the fraction arm tripped, would have been counted as non-finite instead.
    pub(crate) fn record(&self, subject: &Subject, ebe: &EbeResult) {
        self.solved.fetch_add(1, Ordering::Relaxed);
        if ebe.used_fallback {
            self.fallback.fetch_add(1, Ordering::Relaxed);
        }
        if ebe.nm_polished {
            self.nm_polished.fetch_add(1, Ordering::Relaxed);
        }
        let mut certain = false;
        if ebe.hard_reject {
            self.start_rejected.fetch_add(1, Ordering::Relaxed);
            certain = true;
        }
        if !ebe.converged && subject.n_scored_rows() >= self.min_obs.max(1) {
            let n = self.unconverged.fetch_add(1, Ordering::Relaxed) + 1;
            // The same fraction test as `ebe_guard_rejects`' fraction arm.
            certain |= self.max_unconverged_frac >= 0.0
                && n as f64 / (self.n_subj as f64).max(1.0) > self.max_unconverged_frac;
        }
        if certain {
            self.stopped.store(true, Ordering::Relaxed);
        }
    }

    /// Whether the pass stopped: the guard rejects it whatever the unsolved subjects do.
    pub(crate) fn stopped(&self) -> bool {
        self.stopped.load(Ordering::Relaxed)
    }

    /// The statistics of the subjects actually solved, for a stopped pass's report.
    pub(crate) fn observed_stats(&self) -> InnerLoopStats {
        InnerLoopStats {
            n_unconverged: self.unconverged.load(Ordering::Relaxed),
            n_fallback: self.fallback.load(Ordering::Relaxed),
            n_nm_polished: self.nm_polished.load(Ordering::Relaxed),
            n_start_rejected: self.start_rejected.load(Ordering::Relaxed),
            iov_scan_moved: Vec::new(),
        }
    }

    /// How many subjects were solved before the pass stopped.
    pub(crate) fn solved(&self) -> usize {
        self.solved.load(Ordering::Relaxed)
    }
}

#[allow(clippy::too_many_arguments, clippy::type_complexity)]
fn run_inner_loop_warm_map_impl<T: Send + Default>(
    model: &CompiledModel,
    population: &Population,
    params: &ModelParameters,
    max_iter: usize,
    tol: f64,
    prev_etas: Option<&[DVector<f64>]>,
    predicted_from: Option<PredictedFromAll<'_>>,
    mu_k: Option<&[f64]>,
    min_obs: usize,
    restarts: usize,
    schedules: Option<&[Option<pk::event_driven::EventSchedule>]>,
    policy: InnerSolvePolicy,
    cancel: Option<&crate::cancel::CancelFlag>,
    // Polled per subject like `cancel`, and fed each finished subject ([`GuardStop`],
    // #2709). `None`: every subject is solved.
    guard_stop: Option<&GuardStop>,
    finish_subject: impl Fn(&Subject, &EbeResult) -> T + Sync,
) -> (Vec<DVector<f64>>, Vec<DMatrix<f64>>, InnerLoopStats, Vec<Vec<DVector<f64>>>, Vec<T>) {
    #[cfg(test)]
    let mut pass = 0;
    #[cfg(test)]
    with_recording(|r| {
        pass = r.n_passes;
        r.n_passes += 1;
        r.current_pass = Some(pass);
    });
    let results: Vec<(EbeResult, T)> = {
        let subjects = &population.subjects;
        crate::par::map(subjects.len(), |i| {
            let subject = &subjects[i];
            let init = prev_etas.map(|pe| pe[i].as_slice());
            // Cooperative cancel, polled per subject (#574): one outer evaluation of a
            // large ODE population is minutes of EBE solves, and the outer loops only
            // poll between evaluations. A subject that has not started when the flag
            // flips gets a placeholder instead of a solve, so the pass drains in the
            // time of the solves already in flight.
            // A pass the guard is certain to reject stops the same way (#2709).
            if cancel.is_some_and(crate::cancel::CancelFlag::is_cancelled)
                || guard_stop.is_some_and(GuardStop::stopped)
            {
                return (cancelled_ebe_placeholder(model, subject, init), T::default());
            }
            // Both arms route through `find_ebe_cached` so the policy reaches the solve
            // either way; the uncached arm just builds its schedule per call.
            let local_schedule =
                if schedules.is_none() { cacheable_schedule(model, subject) } else { None };
            let schedule = match schedules {
                Some(cache) => cache[i].as_ref(),
                None => local_schedule.as_ref(),
            };
            let from = predicted_from.map(|p| p.subject(i));
            let fallback = from.map(|p| p.mode);
            let mut ebe = find_ebe_cached_from(
                model, subject, params, max_iter, tol, init, mu_k, restarts, schedule, policy, from,
            );
            // A predicted start that the solve fails from is solved again from the
            // subject's previous mode, and the lower objective is kept (ties to the
            // prediction) — see [`run_inner_loop_predicted_map_cached`].
            if let Some(fallback) = fallback {
                if init != Some(fallback) && solve_failed(&ebe) {
                    let alt = find_ebe_cached(
                        model,
                        subject,
                        params,
                        max_iter,
                        tol,
                        Some(fallback),
                        mu_k,
                        restarts,
                        schedule,
                        policy,
                    );
                    // `!(a >= b)`: a non-finite objective from the prediction loses to
                    // any finite one.
                    if alt.nll.is_finite() && !(alt.nll >= ebe.nll) {
                        ebe = alt;
                    }
                }
            }
            if let Some(stop) = guard_stop {
                stop.record(subject, &ebe);
            }
            let extra = finish_subject(subject, &ebe);
            (ebe, extra)
        })
    };
    #[cfg(test)]
    with_recording(|r| {
        r.current_pass = None;
        for (i, ((ebe, _), subject)) in results.iter().zip(&population.subjects).enumerate() {
            r.passes.push(PassRecord {
                pass,
                subject: subject.id.clone(),
                certified: policy.init_is_mode,
                init: prev_etas.map(|pe| pe[i].as_slice().to_vec()),
                eta: ebe.eta.as_slice().to_vec(),
                kappas: ebe.kappas.iter().map(|k| k.as_slice().to_vec()).collect(),
                scan_moved: ebe.iov_scan_moved,
            });
        }
    });

    let stats = InnerLoopStats {
        n_unconverged: results
            .iter()
            .zip(population.subjects.iter())
            .filter(|((r, _), s)| !r.converged && s.n_scored_rows() >= min_obs.max(1))
            .count(),
        n_fallback: results.iter().filter(|(r, _)| r.used_fallback).count(),
        n_nm_polished: results.iter().filter(|(r, _)| r.nm_polished).count(),
        // No `min_obs` filter: a hard reject forces trial rejection even for a single
        // short-record subject, which the `n_unconverged` filter would otherwise drop.
        n_start_rejected: results.iter().filter(|(r, _)| r.hard_reject).count(),
        iov_scan_moved: results.iter().map(|(r, _)| r.iov_scan_moved).collect(),
    };
    let mut eta_hats = Vec::with_capacity(results.len());
    let mut h_matrices = Vec::with_capacity(results.len());
    let mut kappas = Vec::with_capacity(results.len());
    let mut extras = Vec::with_capacity(results.len());
    for (result, extra) in results {
        // Transfer the completed EBE buffers instead of cloning every subject's
        // eta vector and prediction Jacobian at each outer evaluation.
        eta_hats.push(result.eta);
        h_matrices.push(result.h_matrix);
        kappas.push(result.kappas);
        extras.push(extra);
    }

    (eta_hats, h_matrices, stats, kappas, extras)
}

#[cfg(test)]
#[path = "inner_kink_tests.rs"]
mod kink_tests;

#[cfg(test)]
#[path = "inner_optimizer_tests.rs"]
mod tests;

#[cfg(test)]
#[path = "inner_optimizer_iov_tests.rs"]
mod iov_tests;

#[cfg(test)]
#[path = "inner_optimizer_fd_jacobian_tests.rs"]
mod fd_jacobian_tests;

#[cfg(test)]
#[path = "inner_optimizer_screen_tests.rs"]
mod screen_tests;
