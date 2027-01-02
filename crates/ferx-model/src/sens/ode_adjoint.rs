//! The exact outer gradient — and, in `hessian`, the covariance R-matrix — of every
//! likelihood ferx estimates (FOCE, FOCEI, Laplace, AGQ), by the adjoint method, on one
//! recorder over the production predictor.
//!
//! At the EBE `η̂` (the minimiser of the inner objective `l`), the total subject gradient
//! — the curvature term and the EBE response `dη̂/dx` included — is the partial
//! derivative, at fixed `η̂` and fixed `w`, of one scalar:
//!
//! ```text
//!   Ψ(x) = F(x, η̂) − wᵀ ∇_η l(x, η̂),      w = H⁻¹ ∇_η F   (H = ∇²_η l, exact)
//! ```
//!
//! This is the implicit-function / Lagrangian identity: `dF/dx = ∂ₓF + (∇_η F)ᵀ dη̂/dx`
//! with `dη̂/dx = −H⁻¹ ∂ₓ∇_η l`, which is `∂ₓΨ`. It holds for any objective `F` built on
//! the EBE of `l`, so FOCEI (`F = l + ½log|H̃|`) and FOCE (the Sheiner–Beal marginal,
//! with FOCE's frozen-variance `l`) differ only in the kernel function. `Ψ` depends on
//! the structural parameters only through the predictions `f` and `G = ∂f/∂η`, so no
//! second-order sensitivity in θ is ever formed. The steps:
//!
//! 1. **Record** the subject's predictions once into a compiled plan (`parser::kernel_jit`,
//!    on the recording type `Tr`): θ and η are the plan's input slots and the
//!    individual-parameter program runs inside the recording (`taped_params`), so `∂p/∂θ`
//!    tables are never built. The solve is the production integrator's, so this is a discrete
//!    adjoint of exactly the predicted trajectory. One forward at the first-order layout gives
//!    `f` and `G = ∂f/∂η`.
//! 2. **The kernel.** The likelihood (`focei_kernel`, written once, generic over the number
//!    type and pinned to the f64 production objective) is itself a compiled plan
//!    (`ode_adjoint_kernel.rs`) whose leaves are `f`, `G`, η, Ω's packed Cholesky entries, σ,
//!    ρ, the serial ρ and (FREM) θ, and whose outputs are `F` and `∇_η l`. One multi-seed
//!    reverse gives every output's adjoint at every leaf: `∇_η F`, `H`, and from them `w` and
//!    `Ψ = F − wᵀ∇_η l` as fixed linear combinations.
//! 3. **Back through the predictions.** The adjoints of `f` and `G` seed one reverse of the
//!    prediction plan, carrying `∂Ψ` to the θ (and η) input lanes; the η-Hessian of `f` is
//!    only ever contracted with an adjoint of `G`, never formed.
//!
//! Its cost does not grow with the number of θ or individual parameters. IOV runs the same steps over the stacked
//! `[η, κ_0, …, κ_{K−1}]` with the block prior `Ω ⊕ (I_K ⊗ Ω_IOV)`.
//!
//! The same machinery serves FOCE, FOCEI and AGQ (both anchors; one exact-anchor node is
//! Laplace) — see [`run_agq`].
//!
//! The same recordings are replayed by value for the inner loop's η-Jacobians,
//! inner gradients and Hessians ([`exact_obs_grads`], [`exact_inner_hessian`], …).
//!
//! Out of scope (`None`, and the caller salvages the subject by finite differences): a model
//! no recorder serves (see `recorder_in_scope`) and the per-point plan failures. SDE models
//! and non-Gaussian records are served.
#![allow(clippy::needless_range_loop)]

use super::*;
use crate::estimation::parameterization::{lower_tri_entries, unpack_params};
use crate::sens::focei_kernel::{data_l, foce_f, focei_f_grad, inner_grad, inner_l, LikCtx, ParT};
use crate::sens::num::vm::VmNum;
use crate::types::{ModelParameters, ResidualCorrelation};
use nalgebra::{DMatrix, DVector};
use std::borrow::Cow;

/// The likelihood-side scope: a Gaussian diagonal-residual FOCEI subject whose `Ψ` is
/// the plain form below. Engine-side scope is decided by each engine.
pub fn likelihood_supported(
    _model: &CompiledModel, _subject: &Subject, _params: &ModelParameters,
) -> bool {
    _subject.obs_records.is_empty()
}

/// A recorder serves the model's predictions ([`recorder_in_scope`]) and its likelihood is
/// Gaussian. The production gates are [`outer_model_in_scope`] (which also serves non-Gaussian
/// endpoints) and [`recorder_in_scope`]; this narrower predicate is kept for the tests that
/// pin a Gaussian model's routing.
#[cfg(any(test, feature = "test-support"))]
pub fn model_in_scope(model: &CompiledModel) -> bool {
    recorder_in_scope(model) && !model.has_non_gaussian()
}

/// The FOCE/FOCEI outer gradient's model scope: a recorder serves the model's predictions
/// (or it is endpoint-only), and it also serves a model whose
/// non-Gaussian endpoints all have an exact channel (`run` folds their terms into the
/// objective, over the BSV block under IOV). AGQ (`analytic_score_supported`) and the EBE
/// predictor (`optimize_bfgs`) take the same scope.
pub fn outer_model_in_scope(model: &CompiledModel) -> bool {
    (recorder_in_scope(model) || endpoint_only(model))
        && (!model.has_non_gaussian()
            || crate::estimation::inner_settings::non_gaussian_endpoints_served(model))
}

/// A model with no structural part — only non-Gaussian endpoints (`[markov_model]`,
/// `[binary_model]` alone): no Gaussian rows to record, so no recorder is needed.
pub fn endpoint_only(model: &CompiledModel) -> bool {
    model.ode_spec.is_none()
        && !model.is_algebraic()
        && model.pk_indices.is_empty()
        && model.has_non_gaussian()
}

/// Whether a recorder serves the model's Gaussian predictions: the model-level half of
/// [`likelihood_supported`], plus the dual ODE walk or a closed form (or compartment-free
/// readout) with a parameter program over `[η, κ]`. The inner loop's scope: a subject
/// without non-Gaussian records is served even on a joint model.
///
/// Every parsed model carries the programs this reads (`parse_model_string` attaches them to
/// `indiv_param_partials` and the `OdeSpec`); only a `CompiledModel` assembled by hand through
/// the public struct literal lacks them. Its `rhs` / `pk_param_fn` are opaque Rust closures
/// that no recording can differentiate, so it is declined here and takes finite differences
/// (#3004: the one scope gap that is not a parser model).
pub fn recorder_in_scope(model: &CompiledModel) -> bool {
    match model.ode_spec.as_ref() {
        _ if model.is_algebraic() => model
            .indiv_param_partials
            .indiv_param_program
            .as_ref()
            .is_some_and(|p| p.n_eta_axis() == model.n_eta + model.n_kappa),
        Some(_) => crate::sens::ode_provider::ode_walk_model_scope(model),
        None => {
            crate::sens::provider::closed_form_model_scope(model)
                && crate::sens::provider::analytic_param_program(model)
                    .is_some_and(|p| p.n_eta_axis() == model.n_eta + model.n_kappa)
        }
    }
}

/// The subject objective whose gradient is wanted.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Objective {
    /// FOCE (Sheiner–Beal marginal; frozen-variance EBE).
    Foce,
    /// FOCEI (interaction; conditional EBE).
    Focei,
    /// Adaptive Gauss–Hermite quadrature with `n_agq` nodes per dimension around the
    /// conditional mode, scaled by the exact Hessian (`exact`: Laplace at one node) or by
    /// FOCEI's Gauss–Newton `H̃`.
    Agq { n_agq: usize, exact: bool },
    /// The joint `−log p(y, η)` at a given η, no mode or marginal: SAEM's standard errors
    /// (`subject_joint_derivatives`).
    Joint,
}

/// Exact per-subject FOCE/FOCEI packed gradient `dFᵢ/dx` (`pack_params` order, the same
/// quantity as `subject_packed_gradient` / `_foce`) by the adjoint method, or `None`
/// outside its scope.
#[cfg(any(test, feature = "test-support"))]
pub fn subject_adjoint_packed_gradient(
    model: &CompiledModel, subject: &Subject, template: &ModelParameters, x: &[f64],
    eta_hat: &[f64], interaction: bool,
) -> Option<Vec<f64>> {
    subject_adjoint_gradient(
        model,
        subject,
        template,
        x,
        eta_hat,
        if interaction { Objective::Focei } else { Objective::Foce },
    )
}

/// A subject inside the adjoint's scope: its effective model (a closed-form absorption
/// model may route to its ODE twin, exactly as the predictor resolves it), the unpacked
/// parameters, the dual width (`n_eta`, or the stacked `n_eta + K·n_kappa` under
/// IOV) and `η̂`.
pub(super) struct Scoped<'m> {
    pub model: &'m CompiledModel,
    /// The engine production evaluates FOCE's typical-value variance `R⁰ = f(η = 0)` on: the
    /// model resolved at `η = 0`, which an IG closed-form absorption model near its flip-flop
    /// switch may route differently from `model` (resolved at `η̂`).
    pub pop_model: &'m CompiledModel,
    pub params: &'m ModelParameters,
    pub width: usize,
    pub eta: Vec<f64>,
    /// The subject's layout under IOV, built once for every recording of the subject.
    pub layout: Option<crate::stats::stacked_layout::LayRef<'m>>,
}

/// A packed point unpacked once: `template`, the packed `x` and `unpack_params(x, template)`.
///
/// Every subject of a population gradient, covariance matrix or AGQ score sweep is
/// differentiated at the same packed point, so the population loops build one of these
/// before `par_iter` and hand it to the `*_at` entry points ([`subject_adjoint_gradient_at`],
/// [`subject_adjoint_cov_hessian_at`], …). Unpacking per subject rebuilt the whole
/// `ModelParameters` each time, every θ name a fresh `String`: on a 1,317-θ covariate network
/// that was a third of the gradient. The per-subject entry points without `_at` build their
/// own.
pub struct PackedPoint<'a> {
    pub template: &'a ModelParameters,
    pub x: &'a [f64],
    params: ModelParameters,
}

impl<'a> PackedPoint<'a> {
    /// `None` when `x` is not `template`'s packed length, the one shape `unpack_params`
    /// cannot read (it indexes `x` unchecked).
    pub fn new(template: &'a ModelParameters, x: &'a [f64]) -> Option<Self> {
        #[cfg(any(test, feature = "test-support"))]
        if let Ok(mut watch) = PACKED_POINT_WATCH.lock() {
            let addr = template as *const ModelParameters as usize;
            if let Some(e) = watch.iter_mut().find(|e| e.0 == addr) {
                e.1 += 1;
            }
        }
        let seg = crate::estimation::parameterization::packed_segments(template);
        let len = seg.theta
            + seg.omega
            + seg.sigma
            + seg.rho
            + seg.iov
            + seg.mixture_omega
            + seg.mixture_sigma;
        (x.len() == len).then(|| PackedPoint { template, x, params: unpack_params(x, template) })
    }
}

/// Test watch: per watched template `(address, count)` — the [`PackedPoint`]s built for it, on
/// **any** thread (a per-subject unpack would run on the rayon workers, where a thread-local
/// counter on the caller cannot see it). A list, so concurrent tests watching their own
/// templates neither count each other's unpacks nor overwrite each other's slot
/// ([`watch_packed_points`]).
#[cfg(any(test, feature = "test-support"))]
pub static PACKED_POINT_WATCH: std::sync::Mutex<Vec<(usize, usize)>> =
    std::sync::Mutex::new(Vec::new());

/// The [`PackedPoint`]s built for `template` while `f` runs (see [`PACKED_POINT_WATCH`]).
#[cfg(any(test, feature = "test-support"))]
pub fn watch_packed_points(template: &ModelParameters, f: &dyn Fn()) -> usize {
    let addr = template as *const ModelParameters as usize;
    PACKED_POINT_WATCH.lock().unwrap().push((addr, 0));
    f();
    let mut watch = PACKED_POINT_WATCH.lock().unwrap();
    let i = watch.iter().position(|e| e.0 == addr).expect("watched");
    watch.swap_remove(i).1
}

/// [`Scoped`] for a subject, or `None` outside the adjoint's scope: the shared prelude of
/// the gradient and the covariance Hessian. A subject carrying non-Gaussian records is
/// served when every one has an exact channel (`non_gaussian_terms_supported`): the
/// objectives fold the term in, over the BSV block under IOV.
pub(super) fn scope<'m>(
    model: &'m CompiledModel, subject: &Subject, pt: &'m PackedPoint<'_>, eta_hat: &[f64],
) -> Option<Scoped<'m>> {
    let (template, x, params) = (pt.template, pt.x, &pt.params);
    let pop_model = if model.n_kappa > 0 {
        crate::pk::effective_model_for_eval_iov(
            model,
            subject,
            &params.theta,
            &vec![0.0; eta_hat.len()],
        )
    } else {
        crate::pk::effective_model_for_eval(model, subject, &params.theta, &vec![0.0; model.n_eta])
    };
    let (model, width, eta, lay) = resolve(model, subject, &params.theta, eta_hat, None)?;
    let supported = if !subject.obs_records.is_empty() {
        non_gaussian_terms_supported(model, subject)
    } else {
        likelihood_supported(model, subject, &params)
    };
    if !supported {
        return None;
    }
    let seg = crate::estimation::parameterization::packed_segments(template);
    let n_iov_packed = if model.n_kappa > 0 {
        lower_tri_entries(model.n_kappa, params.omega_iov.as_ref()?.diagonal).len()
    } else {
        0
    };
    // A mixture's per-class gradient (`mixture::mixture_gradient`) arrives in the class
    // layout — the class's Ω and σ in the base slots, the class read under the caller's
    // `MixtureClassGuard` — so its override tail is inert here and gets zeros.
    if seg.iov != n_iov_packed
        || seg.omega != lower_tri_entries(model.n_eta, params.omega.diagonal).len()
        || x.len()
            != seg.theta
                + seg.omega
                + seg.sigma
                + seg.rho
                + seg.iov
                + seg.mixture_omega
                + seg.mixture_sigma
    {
        return None;
    }
    Some(Scoped { model, pop_model, params, width, eta, layout: lay })
}

/// `subject_adjoint_packed_gradient` for any [`Objective`].
#[cfg(any(test, feature = "test-support"))]
pub fn subject_adjoint_gradient(
    model: &CompiledModel, subject: &Subject, template: &ModelParameters, x: &[f64],
    eta_hat: &[f64], objective: Objective,
) -> Option<Vec<f64>> {
    let pt = PackedPoint::new(template, x)?;
    subject_adjoint_gradient_at(model, subject, &pt, eta_hat, objective)
}

/// `subject_adjoint_gradient` (the per-subject entry point, which unpacks its own `x`) at a [`PackedPoint`] the caller unpacked once for its
/// population.
pub fn subject_adjoint_gradient_at(
    model: &CompiledModel, subject: &Subject, pt: &PackedPoint<'_>, eta_hat: &[f64],
    objective: Objective,
) -> Option<Vec<f64>> {
    adjoint_gradient(model, subject, pt, eta_hat, objective, false, None)
}

/// [`subject_adjoint_gradient_at`] for FOCE/FOCEI, and with it the exact mode response
/// `dη̂/dx` of the fit's own inner problem — one vector of the BSV effects per packed
/// coordinate, the EBE warm-start predictor's Jacobian (Almquist Eq. 48) — formed from the
/// gradient's own recording: one more sweep per BSV effect, no second recording (#2549).
/// The response is `None` where the gradient is (the adjoint declined) or the inner Hessian
/// is singular.
#[cfg(any(test, feature = "test-support"))]
pub fn subject_adjoint_gradient_with_eta_dx_at(
    model: &CompiledModel, subject: &Subject, pt: &PackedPoint<'_>, eta_hat: &[f64],
    interaction: bool,
) -> (Option<Vec<f64>>, Option<Vec<DVector<f64>>>) {
    let objective = if interaction { Objective::Focei } else { Objective::Foce };
    subject_adjoint_gradient_and_eta_dx_at(model, subject, pt, eta_hat, objective)
}

/// [`subject_adjoint_gradient_with_eta_dx_at`] for any objective the adjoint serves: under
/// Laplace/AGQ (`Objective::Agq`) the response of the conditional mode the quadrature is
/// centred on, from the exact inner Hessian, out of the quadrature gradient's own plans.
#[cfg(any(test, feature = "test-support"))]
pub fn subject_adjoint_gradient_and_eta_dx_at(
    model: &CompiledModel, subject: &Subject, pt: &PackedPoint<'_>, eta_hat: &[f64],
    objective: Objective,
) -> (Option<Vec<f64>>, Option<Vec<DVector<f64>>>) {
    let mut out = ModeOut { want_dx: true, ..ModeOut::default() };
    let g = subject_adjoint_gradient_and_mode_at(model, subject, pt, eta_hat, objective, &mut out);
    (g, out.eta_dx)
}

/// [`subject_adjoint_gradient_at`], with whatever `out` asks for about the subject's mode
/// ([`ModeOut`]) formed from the same pass. Both are `None` where the gradient is.
pub fn subject_adjoint_gradient_and_mode_at(
    model: &CompiledModel, subject: &Subject, pt: &PackedPoint<'_>, eta_hat: &[f64],
    objective: Objective, out: &mut ModeOut,
) -> Option<Vec<f64>> {
    let g = adjoint_gradient(model, subject, pt, eta_hat, objective, false, Some(&mut *out));
    if g.is_none() {
        out.clear();
    }
    g
}

/// The **held-EBE** quadrature score: `∂Aᵢ/∂x` at a fixed `η̂`, without the EBE-response term.
/// No production route takes it (a runtime-declined subject is re-solved to its EBE and scored
/// exactly, `agq::ScoreRoute::ResolvedExact`); it is the biased score the tests hold that route
/// against. `None` for the FOCE/FOCEI objectives and wherever
/// [`subject_adjoint_gradient_at`] declines for a reason other than the mode identity.
#[cfg(any(test, feature = "test-support"))]
pub fn subject_adjoint_held_ebe_score(
    model: &CompiledModel, subject: &Subject, template: &ModelParameters, x: &[f64],
    eta_hat: &[f64], objective: Objective,
) -> Option<Vec<f64>> {
    let pt = PackedPoint::new(template, x)?;
    matches!(objective, Objective::Agq { .. })
        .then(|| adjoint_gradient(model, subject, &pt, eta_hat, objective, true, None))?
}

/// The fixed-EBE objective and its exact packed gradient at `η̂` with the linearisation
/// `H` held as given: `F(θ, Ω, σ; η̂, H)` — the analytic kernel's FOCE (`interaction =
/// false`, `R⁰` at `f(η = 0)` where the variance is f-dependent) or FOCEI objective, with
/// `H` and `η̂` constants. This is the score the outer optimizer's fixed-EBE paths
/// difference (GN, trust region, the S-matrix), taken exactly: one
/// reverse of the objective's kernel plan gives its adjoints in the predictions, `Ω` and `σ`,
/// and the predictions' θ-derivatives are contracted with them by one recording and one
/// reverse sweep each ([`fixed_eta_theta_contractions`]). Every feature the kernel scores —
/// M3 censoring, a dense residual, FREM rows, a residual-error η, a residual magnitude —
/// is covered by construction. `None` outside the kernel's or the recorders' scope, under
/// IOV (its linearisation is not a held `H`), or on a shape mismatch.
pub fn subject_fixed_ebe_score_at(
    model: &CompiledModel, subject: &Subject, pt: &PackedPoint<'_>, eta_hat: &[f64],
    h: &DMatrix<f64>, interaction: bool,
) -> Option<(f64, Vec<f64>)> {
    if model.n_kappa > 0 {
        // `eta_hat` is the stacked `[η̂, κ̂]`; `h` holds the BSV columns only.
        let sc = scope(model, subject, pt, eta_hat)?;
        if h.nrows() != subject.observations.len() || h.ncols() != model.n_eta {
            return None;
        }
        return fixed_ebe_score_iov(&sc, subject, pt, h, interaction);
    }
    let sc = scope(model, subject, pt, eta_hat)?;
    if h.nrows() != subject.observations.len() || h.ncols() != sc.width {
        return None;
    }
    fixed_ebe_score(&sc, subject, pt, eta_hat, h, interaction)
}

pub fn fixed_ebe_score(
    sc: &Scoped, subject: &Subject, pt: &PackedPoint<'_>, eta_hat: &[f64], h: &DMatrix<f64>,
    interaction: bool,
) -> Option<(f64, Vec<f64>)> {
    let (model, params, template) = (sc.model, sc.params, pt.template);
    let theta = &params.theta;
    let n_obs = subject.observations.len();
    // A subject's non-Gaussian records: `(q, ∇q, ∇²q)` at `η̂`. Beside them production scores
    // the conditional variance under either interaction setting (`focei_f_grad_ng`), so
    // FOCE's population variance point is not read.
    let n_bsv = model.n_eta;
    let ng = if subject.obs_records.is_empty() {
        None
    } else {
        Some(non_gaussian_eta_jets2(model, subject, theta, &eta_hat[..n_bsv])?)
    };
    let use_pop = ng.is_none() && !interaction && model.has_f_dependent_variance();
    // FOCE's variance point f(η = 0) is needed before the objective can be scored; its
    // values come from one plain evaluation, its θ-derivatives from its own recording below.
    let fpop = if use_pop {
        let zeros = vec![0.0; sc.eta.len()];
        let f0 = record::<f64>(
            sc.pop_model,
            subject,
            None,
            theta,
            &zeros,
            &ThetaLeaves::theta(theta),
            &zeros,
        )?;
        Some((f0.len() == n_obs).then_some(f0)?)
    } else {
        None
    };
    let ctx = LikCtx::new(model, subject, params);
    let so = stacked_omega(model, subject, template, params, sc.width);
    let pv = ParT::of_with_omega(
        model,
        subject,
        params,
        crate::sens::focei_kernel::OmegaT::from_chol_cached(so.chol.clone())?,
    );

    // The objective's kernel plan (`H` and `η̂` constants), scored inside the η̂
    // recording's weights callback on that recording's own prediction values — one
    // recording serves both the value and its θ-derivatives. Everything but the θ block
    // is assembled there; the θ block is linear in `theta_adj` and added afterwards.
    let scored: std::cell::RefCell<Option<(f64, Vec<f64>, Vec<f64>)>> = Default::default();
    let ng_adj: std::cell::RefCell<Option<(f64, Vec<f64>, Vec<Vec<f64>>)>> = Default::default();
    let score = |f: &[f64]| -> Option<Vec<Vec<f64>>> {
        let jets = ng.as_ref().map(|(q, g, hq)| NgJets::to_second(*q, g, hq));
        // An SDE subject's variance rows (`f` holds `2n`) carry no η-jets here: `η̂` is held.
        let g = |j: usize, k: usize| if j < n_obs { h[(j, k)] } else { 0.0 };
        let at = ObjectiveAt {
            ctx: &ctx,
            so: &so,
            pv: &pv,
            interaction,
            f,
            g: &g,
            eta: &sc.eta,
            fpop: fpop.as_deref(),
            ng: jets.as_ref(),
        };
        let kr = objective_plan::objective_run(1, model, subject, &at, false)?;
        let psi_of = |x: kernel::Leaf| -> f64 { x.adj(&kr.base[0]) };
        if let Some(ngr) = kr.ng.as_ref() {
            *ng_adj.borrow_mut() = Some(ng_adjoints(ngr, n_bsv, psi_of));
        }
        let wf: Vec<f64> = kr.f.iter().map(|&x| psi_of(x)).collect();
        let wp: Vec<f64> =
            kr.fpop.as_ref().map(|p0| p0.iter().map(|&x| psi_of(x)).collect()).unwrap_or_default();
        let (pr, om) = (&kr.pr, &kr.om);
        let base =
            packed_gradient(model, template, params, pt.x.len(), &[], &psi_of, pr, om, &so, &pv);
        *scored.borrow_mut() = Some((kr.value, base, wp));
        Some(vec![wf])
    };
    // An endpoint-only subject has no prediction to record: its θ enter through the term.
    let theta_mode = if n_obs == 0 && ng.is_some() {
        score(&[])?;
        vec![0.0; theta.len()]
    } else {
        fixed_eta_theta_sigma_contractions(
            model,
            subject,
            theta,
            &filter_sigma(&params.sigma.values, &params.residual_correlations),
            eta_hat,
            score,
        )?
        .pop()?
    };
    let (nll, mut grad, wp) = scored.into_inner()?;
    let mut theta_adj = theta_mode;
    if let Some((a_q, a_g, a_h)) = ng_adj.into_inner() {
        let part = NgSeed { eta: &eta_hat[..n_bsv], a_q, a_g: &a_g, a_h: &a_h };
        let d = ng_theta_adjoint(model, subject, theta, &[part])?;
        for (t, dv) in theta_adj.iter_mut().zip(d) {
            *t += dv;
        }
    }
    if use_pop {
        let zeros_eta = vec![0.0; eta_hat.len()];
        let at_pop =
            fixed_eta_theta_contractions(sc.pop_model, subject, theta, &zeros_eta, |_| {
                Some(vec![wp])
            })?
            .pop()?;
        for (a, b) in theta_adj.iter_mut().zip(at_pop) {
            *a += b;
        }
    }
    add_theta_sigma_adjoint(template, params, &theta_adj, &mut grad);
    (nll.is_finite() && grad.iter().all(|g| g.is_finite())).then_some((nll, grad))
}

/// `∂/∂θ` (raw θ, then σ for an SDE subject's variance rows) added onto a packed gradient
/// through each block's packing chain, as [`packed_gradient`] does for its `theta_adj`.
pub fn add_theta_sigma_adjoint(
    template: &ModelParameters, params: &ModelParameters, theta_adj: &[f64], grad: &mut [f64],
) {
    let theta = &params.theta;
    for (m, &a) in theta_adj.iter().take(theta.len()).enumerate() {
        grad[m] += a * crate::estimation::sens_outer_gradient::theta_dx_chain(template, theta, m);
    }
    add_sigma_rho_adjoint(template, params, &theta_adj[theta.len().min(theta_adj.len())..], grad);
}

/// An SDE subject's adjoints of the [`filter_sigma`] slots added onto a packed gradient
/// through σ's `exp` and ρ's `tanh`.
fn add_sigma_rho_adjoint(
    template: &ModelParameters, params: &ModelParameters, adj: &[f64], grad: &mut [f64],
) {
    for (k, &a) in adj.iter().enumerate() {
        let (x, d1, _) = filter_sigma_chain(template, params, k);
        grad[x] += a * d1;
    }
}

/// Slot `k` of [`filter_sigma`]: its packed coordinate, `dv/dx` and `d²v/dx²`.
fn filter_sigma_chain(
    template: &ModelParameters, params: &ModelParameters, k: usize,
) -> (usize, f64, f64) {
    use crate::estimation::parameterization::{packed_segments, rho_chain, rho_packed_start};
    match params.sigma.values.get(k) {
        Some(&s) => (packed_segments(template).sigma_start() + k, s, s),
        None => {
            let r = k - params.sigma.values.len();
            let rho = params.residual_correlations[r].rho;
            (rho_packed_start(template) + r, rho_chain(rho), -2.0 * rho * rho_chain(rho))
        }
    }
}

/// [`fixed_ebe_score`] under IOV: production's held objective (`foce_subject_nll_iov`) holds
/// the BSV columns of `H` and `b̂ = [η̂, κ̂]`, and rebuilds the κ columns `∂f/∂κ` at `b̂` from
/// θ. So the predictions are recorded with their κ-tangents in the prediction plan (θ leaves,
/// `b` free), the kernel's objective over the stacked system is scored on its kernel plan
/// with the BSV columns constant and the κ columns as inputs, and one sweep seeded with both
/// adjoints carries `∂f/∂θ` and `∂²f/∂κ∂θ` to the θ leaves together.
pub fn fixed_ebe_score_iov(
    sc: &Scoped, subject: &Subject, pt: &PackedPoint<'_>, h: &DMatrix<f64>, interaction: bool,
) -> Option<(f64, Vec<f64>)> {
    let (model, params, template) = (sc.model, sc.params, pt.template);
    // An SDE model has no IOV (`E_SDE_UNSUPPORTED_SHAPE`): its filter reads one parameter set.
    if model.is_sde() {
        return None;
    }
    let theta = &params.theta;
    let lay = sc.layout.as_deref();
    let eta = &sc.eta[..];
    let n_bsv = model.n_eta;
    // The plan's first-order forward: the predictions and their `[η, κ]` columns, kept for
    // one reverse to θ. An endpoint-only subject has no prediction rows.
    let n_obs = subject.observations.len();
    let l1 = terms::layout1(sc.width);
    let lw = l1.lanes();
    let planned =
        if n_obs == 0 { None } else { Some(plan_forward(model, subject, lay, theta, eta, l1)?) };
    let lanes = planned.as_ref().map_or(&[][..], |p| p.1.as_slice());
    // Non-Gaussian records: `(q, ∇q, ∇²q)` on the BSV block, production's conditional
    // variance under either interaction setting (as `fixed_ebe_score`).
    let ng = if subject.obs_records.is_empty() {
        None
    } else {
        Some(non_gaussian_eta_jets2(model, subject, theta, &eta[..n_bsv])?)
    };
    let pop = if n_obs > 0 && ng.is_none() && !interaction && model.has_f_dependent_variance() {
        let zeros = vec![0.0; sc.width];
        let f64l = crate::sens::num::vm::Layout::F64;
        Some(plan_forward(sc.pop_model, subject, lay, theta, &zeros, f64l)?)
    } else {
        None
    };
    let ctx = LikCtx::new(model, subject, params);
    let so = stacked_omega(model, subject, template, params, sc.width);
    let pv = ParT::of_with_omega(
        model,
        subject,
        params,
        crate::sens::focei_kernel::OmegaT::from_chol_cached(so.chol.clone())?,
    );

    let f: Vec<f64> = (0..n_obs).map(|j| lanes[j * lw]).collect();
    // The BSV columns held at `h`, the κ columns the plan's own.
    let g = |j: usize, k: usize| if k < n_bsv { h[(j, k)] } else { lanes[j * lw + 1 + k] };
    let jets = ng.as_ref().map(|(q, g, hq)| NgJets::to_second(*q, g, hq));
    let at = ObjectiveAt {
        ctx: &ctx,
        so: &so,
        pv: &pv,
        interaction,
        f: &f,
        g: &g,
        eta,
        fpop: pop.as_ref().map(|(_, v, _)| v.as_slice()),
        ng: jets.as_ref(),
    };
    let kr = objective_plan::objective_run(2, model, subject, &at, false)?;
    let psi_of = |x: kernel::Leaf| -> f64 { x.adj(&kr.base[0]) };
    let ng_adj = kr.ng.as_ref().map(|ngr| ng_adjoints(ngr, n_bsv, psi_of));

    // θ's adjoint: the predictions' (their value and κ-column seeds) through the plan's
    // reverse, and FOCE's population predictions' through theirs.
    let n_th = theta.len();
    let mut theta_adj = vec![0.0; n_th];
    if let Some((plan, _, fwd)) = planned.as_ref() {
        let mut du_bar = vec![0.0; n_obs * lw];
        for j in 0..n_obs {
            du_bar[j * lw] = psi_of(kr.f[j]);
            for k in n_bsv..sc.width {
                du_bar[j * lw + 1 + k] = kr.g_bar[j * sc.width + k];
            }
        }
        let (mut ub, mut pb) = (vec![0.0; sc.width * lw], vec![0.0; n_th * lw]);
        if !plan.reverse_from(fwd, l1, 1, &mut ub, &mut pb, &du_bar) {
            return None;
        }
        for (m, t) in theta_adj.iter_mut().enumerate() {
            *t += pb[m * lw];
        }
    }
    if let (Some((pp, _, pf)), Some(r0)) = (pop.as_ref(), kr.fpop.as_ref()) {
        let du_bar: Vec<f64> = r0.iter().map(|&x| psi_of(x)).collect();
        let (mut ub, mut pb) = (vec![0.0; sc.width], vec![0.0; n_th]);
        if !pp.reverse_from(pf, crate::sens::num::vm::Layout::F64, 1, &mut ub, &mut pb, &du_bar) {
            return None;
        }
        for (t, d) in theta_adj.iter_mut().zip(&pb) {
            *t += d;
        }
    }
    if let Some((a_q, a_g, a_h)) = ng_adj {
        let part = NgSeed { eta: &eta[..n_bsv], a_q, a_g: &a_g, a_h: &a_h };
        let d = ng_theta_adjoint(model, subject, theta, &[part])?;
        for (t, dv) in theta_adj.iter_mut().zip(d) {
            *t += dv;
        }
    }
    let grad = packed_gradient(
        model,
        template,
        params,
        pt.x.len(),
        &theta_adj,
        &psi_of,
        &kr.pr,
        &kr.om,
        &so,
        &pv,
    );
    let nll = kr.value;
    (nll.is_finite() && grad.iter().all(|g| g.is_finite())).then_some((nll, grad))
}

pub fn adjoint_gradient(
    model: &CompiledModel, subject: &Subject, pt: &PackedPoint<'_>, eta_hat: &[f64],
    objective: Objective, held: bool, eta_dx: Option<&mut ModeOut>,
) -> Option<Vec<f64>> {
    let (template, x) = (pt.template, pt.x);
    // A reused `out` starts each pass without a cause, so a decline elsewhere cannot
    // inherit the last pass's (#2713).
    let mut eta_dx = eta_dx;
    if let Some(o) = eta_dx.as_deref_mut() {
        o.mode_system_declined = false;
        o.polish = None;
        o.polishing = false;
        o.eta_polished = None;
        o.objective = None;
    }
    let sc = scope(model, subject, pt, eta_hat)?;
    let objective = match objective {
        // No random effects: both anchors are the empty `H`, and `Ψ = F`.
        Objective::Agq { n_agq, exact: true } if sc.width == 0 => {
            Objective::Agq { n_agq, exact: false }
        }
        objective => objective,
    };
    #[allow(clippy::too_many_arguments)]
    fn go(
        model: &CompiledModel, sc: &Scoped, subject: &Subject, template: &ModelParameters,
        x: &[f64], objective: Objective, held: bool, eta_dx: Option<&mut ModeOut>,
    ) -> Option<Vec<f64>> {
        // A polish step can cross the walk/twin switch, so each attempt records on the engine
        // its own `eta` routes to, never on the one `scope` resolved at `η̂` (#3234). `eta` is
        // in the recordings' axis basis; the router reads the stacked vector.
        let engine = |eta: &[f64]| -> Option<&CompiledModel> {
            let theta = &sc.params.theta;
            Some(match expand_nested(model, sc.layout.as_deref(), eta, eta)? {
                Some((stacked, _)) => engine_at(model, subject, theta, &stacked),
                None => engine_at(model, subject, theta, eta),
            })
        };
        let go_run = |eta: &[f64], eta_dx: Option<&mut ModeOut>| match objective {
            Objective::Agq { n_agq, exact } => run_agq(
                engine(eta)?,
                subject,
                sc.layout.as_deref(),
                template,
                sc.params,
                x,
                eta,
                n_agq,
                exact,
                held,
                eta_dx,
            ),
            _ => run(
                engine(eta)?,
                sc.pop_model,
                subject,
                sc.layout.as_deref(),
                template,
                sc.params,
                x,
                eta,
                objective != Objective::Foce,
                eta_dx,
            ),
        };
        let attempt = |eta: &[f64], eta_dx: Option<&mut ModeOut>| match eta_dx {
            None => go_run(eta, None),
            // The mode response shares the gradient's sweeps, and a lane that fails there (a
            // non-finite row adjoint, say from a near-singular `H`) fails the whole pass. The
            // gradient must not depend on whether the response was asked for, so a failed
            // fused pass is re-run as the gradient alone, whose Ψ is the same arithmetic, and
            // reports no response (#2549 review r2 #2).
            Some(o) => match go_run(eta, Some(&mut *o)) {
                Some(g) => Some(g),
                None if o.want_dx => {
                    let mut lite = ModeOut { want_hessian: o.want_hessian, ..ModeOut::default() };
                    let g = go_run(eta, Some(&mut lite));
                    o.eta_dx = None;
                    o.hessian = lite.hessian;
                    g
                }
                None => None,
            },
        };
        let mut own = ModeOut::default();
        let o = eta_dx.unwrap_or(&mut own);
        let first = attempt(&sc.eta, Some(&mut *o));
        let g = if first.is_some() || held {
            first
        } else {
            polish_mode(&sc.eta, o, polish_steps(), |eta, o| attempt(eta, Some(o)))
        };
        // The caller's modes hold one κ block per occasion cell; under nested levels the pass
        // ran over one axis per group.
        for c in o.eta_dx.iter_mut().flatten() {
            if let Some((v, _)) =
                expand_nested(model, sc.layout.as_deref(), c.as_slice(), c.as_slice())?
            {
                *c = DVector::from_vec(v);
            }
        }
        g
    }
    go(model, &sc, subject, template, x, objective, held, eta_dx)
}

/// Every row of `∂(∇_η l)/∂(η, θ)` through a plan's predictions ([`curvature_rows`]).
pub(super) struct CurvatureRows {
    n: usize,
    u: Vec<f64>,
    p: Vec<f64>,
}

impl CurvatureRows {
    /// `∂(∇_η l)_o/∂η_k`, through the predictions.
    pub(super) fn eta(&self, o: usize, k: usize) -> f64 {
        self.u[k * (1 + self.n) + 1 + o]
    }
    /// `∂(∇_η l)_o/∂θ_j`, through the predictions.
    pub(super) fn theta(&self, o: usize, j: usize) -> f64 {
        self.p[j * (1 + self.n) + 1 + o]
    }
}

/// The derivatives of `∇_η l` through the first-order forward `fwd` of `plan` in one sweep
/// ([`kj_fwd::Plan::reverse_curvature_from`]). `seed(o, j)` is `(∂(∇_η l)_o/∂f_j,
/// ∂(∇_η l)_o/∂G_jo)`: `l` meets η through row `j` only as `f_j`, so by the chain rule
/// `(∇_η l)_o` reads `G_j` as `w_j·G_jo`, `w_j = ∂l/∂f_j` the same for every `o`, whatever
/// couples the rows. `None` where the plan's reverse does not run; no rows without an η.
pub(super) fn curvature_rows(
    plan: &kj_fwd::Plan, fwd: &kj_fwd::Fwd, n: usize, seed: impl Fn(usize, usize) -> (f64, f64),
) -> Option<CurvatureRows> {
    if n == 0 {
        return Some(CurvatureRows { n, u: Vec::new(), p: Vec::new() });
    }
    #[cfg(any(test, feature = "test-support"))]
    if CURVATURE_BY_SEEDS.with(|c| c.get()) {
        return curvature_rows_by_seeds(plan, fwd, n, seed);
    }
    let l = 1 + n;
    let mut du_bar = vec![0.0; plan.n_out() * l];
    curvature_seeds(n, seed, &mut du_bar);
    let (mut u, mut p) = (vec![0.0; n * l], vec![0.0; plan.n_theta() * l]);
    if !plan.reverse_curvature_from(fwd, &mut u, &mut p, &du_bar) {
        return None;
    }
    #[cfg(any(test, feature = "test-support"))]
    CURVATURE_SWEEPS.with(|c| c.set(c.get() + 1));
    Some(CurvatureRows { n, u, p })
}

/// [`curvature_rows`]' output adjoints: row `j`'s `w_j` on its value lane, `d_oj` on lane `1 + o`.
fn curvature_seeds(n: usize, seed: impl Fn(usize, usize) -> (f64, f64), du_bar: &mut [f64]) {
    for (j, row) in du_bar.chunks_exact_mut(1 + n).enumerate() {
        for o in 0..n {
            (row[1 + o], row[0]) = seed(o, j);
        }
    }
}

/// An objective's own first-order reverse of `plan`, seeded with `du_bar`, and
/// [`curvature_rows`], in one walk back through the plan
/// ([`kj_fwd::Plan::reverse_gradient_from`]): the η and θ adjoints (`1 + n` lanes each), and the
/// rows.
pub(super) fn gradient_and_curvature_rows(
    plan: &kj_fwd::Plan, fwd: &kj_fwd::Fwd, n: usize, mut du_bar: Vec<f64>,
    seed: impl Fn(usize, usize) -> (f64, f64),
) -> Option<(Vec<f64>, Vec<f64>, CurvatureRows)> {
    let l = 1 + n;
    let (nu, np) = (n * l, plan.n_theta() * l);
    #[cfg(any(test, feature = "test-support"))]
    let by_seeds = CURVATURE_BY_SEEDS.with(|c| c.get());
    #[cfg(not(any(test, feature = "test-support")))]
    let by_seeds = false;
    if n == 0 || by_seeds {
        let (mut u, mut p) = (vec![0.0; nu], vec![0.0; np]);
        if !plan.reverse_from(fwd, terms::layout1(n), 1, &mut u, &mut p, &du_bar) {
            return None;
        }
        return Some((u, p, curvature_rows(plan, fwd, n, seed)?));
    }
    let w = du_bar.len();
    du_bar.resize(2 * w, 0.0);
    curvature_seeds(n, seed, &mut du_bar[w..]);
    let (mut u, mut p) = (vec![0.0; 2 * nu], vec![0.0; 2 * np]);
    if !plan.reverse_gradient_from(fwd, &mut u, &mut p, &du_bar) {
        return None;
    }
    #[cfg(any(test, feature = "test-support"))]
    CURVATURE_SWEEPS.with(|c| c.set(c.get() + 1));
    let rows = CurvatureRows { n, u: u.split_off(nu), p: p.split_off(np) };
    Some((u, p, rows))
}

#[cfg(any(test, feature = "test-support"))]
thread_local! {
    /// Test switch: [`curvature_rows`] by one first-order reverse per row.
    pub static CURVATURE_BY_SEEDS: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
    /// The curvature sweeps that served on this thread, alone or with the objective's reverse.
    pub static CURVATURE_SWEEPS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

/// [`curvature_rows`]' oracle: row `o` from its own seed of the first-order reverse.
#[cfg(any(test, feature = "test-support"))]
fn curvature_rows_by_seeds(
    plan: &kj_fwd::Plan, fwd: &kj_fwd::Fwd, n: usize, seed: impl Fn(usize, usize) -> (f64, f64),
) -> Option<CurvatureRows> {
    let (l, np) = (1 + n, plan.n_theta());
    let mut out = CurvatureRows { n, u: vec![0.0; n * l], p: vec![0.0; np * l] };
    for o in 0..n {
        let mut du = vec![0.0; plan.n_out() * l];
        for j in 0..plan.n_out() {
            (du[j * l], du[j * l + 1 + o]) = seed(o, j);
        }
        let (mut u, mut p) = (vec![0.0; n * l], vec![0.0; np * l]);
        if !plan.reverse_from(fwd, terms::layout1(n), 1, &mut u, &mut p, &du) {
            return None;
        }
        (0..n).for_each(|k| out.u[k * l + 1 + o] = u[k * l]);
        (0..np).for_each(|j| out.p[j * l + 1 + o] = p[j * l]);
    }
    Some(out)
}

/// The gradient [`polish_mode`] walks `‖∇_η l‖∞` down to.
pub const POLISH_TARGET_TOL: f64 = MODE_STATIONARY_TOL * 0.1;

/// What a pass hands [`polish_mode`] at an `η̂` off the mode: the damped Newton step from it, the
/// `‖∇_η l‖∞` it was taken at, and that gradient itself (for the step's directional merit).
#[derive(Debug)]
pub struct PolishStep {
    pub dir: Vec<f64>,
    pub gn: f64,
    pub grad: Vec<f64>,
}

/// [`newton_polish_step`] with the `∇_η l` (and its `‖·‖∞`) it was taken at.
pub fn polish_proposal(h: &DMatrix<f64>, grad_l: &[f64]) -> Option<PolishStep> {
    newton_polish_step(h, grad_l).map(|dir| PolishStep {
        dir,
        gn: crate::sens::num::nan_max_abs(grad_l.iter().copied()),
        grad: grad_l.to_vec(),
    })
}

/// Whether the step `d` taken between the gradients `g0` and `g1` is a descent of the inner
/// objective: the trapezoid estimate of its change, `½(g0 + g1)·d`, is negative. Exact for a
/// quadratic. The reflected Newton step walks a negative-curvature direction downhill in `l`,
/// where `‖∇l‖` grows with the step however short, so `‖∇l‖` alone refuses every step off a
/// saddle region.
pub fn descends(g0: &[f64], g1: &[f64], d: &[f64]) -> bool {
    let est: f64 = g0.iter().zip(g1).zip(d).map(|((a, b), s)| (a + b) * s).sum();
    est < 0.0
}

/// The most damped Newton steps [`polish_mode`] takes before it gives the subject up.
pub const POLISH_STEPS: usize = 40;

/// The longest polish step, in the stacked random-effect units (log-scale effects).
pub const POLISH_RADIUS: f64 = 1.0;

#[cfg(any(test, feature = "test-support"))]
thread_local! {
    /// Test hook: the polish budget in place of [`POLISH_STEPS`] (0 reads the decline itself).
    pub static POLISH_BUDGET: std::cell::Cell<usize> =
        const { std::cell::Cell::new(POLISH_STEPS) };
}

/// Test guard: the polish off for its lifetime, to read the decline and its salvage.
#[cfg(any(test, feature = "test-support"))]
pub struct PolishOff(usize);

#[cfg(any(test, feature = "test-support"))]
impl PolishOff {
    pub fn new() -> Self {
        PolishOff(POLISH_BUDGET.with(|c| c.replace(0)))
    }
}

#[cfg(any(test, feature = "test-support"))]
impl Drop for PolishOff {
    fn drop(&mut self) {
        POLISH_BUDGET.with(|c| c.set(self.0));
    }
}

/// Test hook: how many AGQ node reverses this thread's streaming loop has run, a proof that a
/// grid went through it.
#[cfg(any(test, feature = "test-support"))]
pub fn agq_node_reverses() -> usize {
    agq::NODE_REVERSES.with(|c| c.get())
}

pub fn polish_steps() -> usize {
    #[cfg(any(test, feature = "test-support"))]
    return POLISH_BUDGET.with(|c| c.get());
    #[cfg(not(any(test, feature = "test-support")))]
    POLISH_STEPS
}

/// A pass that declined at its mode system (an `η̂` the inner search left off the mode, on
/// an indefinite or singular `H`) is not an FD subject: the objective is defined at the
/// inner optimum, so walk `η̂` to it with damped Newton steps on the plan's own exact
/// gradient and `H` ([`newton_polish_step`]), re-running `pass` at each iterate, and take
/// the exact gradient there (a served pass still above [`POLISH_TARGET_TOL`] goes on; the
/// last served gradient is the answer if the budget runs out). A step that does not shrink `‖∇_η l‖∞` is halved (backtracking
/// along the same direction) up to six times. `None` when the pass declined for any other
/// reason (no proposal), or the budget ran out with the mode system still declining;
/// `out` then carries that last decline, and the caller's salvage is unchanged.
///
/// A pass that is served at the given `η̂` never reaches this, so every stationary subject
/// keeps its values bit for bit.
pub fn polish_mode(
    eta0: &[f64], out: &mut ModeOut, steps: usize,
    mut pass: impl FnMut(&[f64], &mut ModeOut) -> Option<Vec<f64>>,
) -> Option<Vec<f64>> {
    out.polishing = true;
    let mut last: Option<(Vec<f64>, Vec<f64>, Option<f64>)> = None;
    let mut at = eta0.to_vec();
    // The iterate the current direction started from.
    let mut base: Option<Base> = None;
    for _ in 0..steps {
        let Some(PolishStep { dir, gn, grad }) = out.polish.take() else {
            return finish(out, last);
        };
        let (from, dir, gn, grad, halvings) = match base.take() {
            // The step is not a descent of `‖∇_η l‖∞` and not of `l` (an overshoot): back off
            // along the direction it was taken in.
            Some(b) if !(gn < b.gn) && !descends(&b.grad, &grad, &b.dir) => {
                if b.halvings >= 6 {
                    return finish(out, last);
                }
                (b.from, b.dir, b.gn, b.grad, b.halvings + 1)
            }
            _ => (at.clone(), dir, gn, grad, 0),
        };
        let scale = 0.5_f64.powi(halvings as i32);
        at = from.iter().zip(&dir).map(|(e, d)| e + scale * d).collect();
        base = Some(Base { from, dir, gn, grad, halvings });
        *out = ModeOut {
            want_dx: out.want_dx,
            want_hessian: out.want_hessian,
            polishing: true,
            ..ModeOut::default()
        };
        if let Some(g) = pass(&at, out) {
            let served = (g, at.clone(), out.objective);
            if out.polish.is_none() {
                return finish(out, Some(served));
            }
            last = Some(served);
        }
    }
    finish(out, last)
}

/// The iterate a [`polish_mode`] direction started from, with the gradient it was taken at.
pub struct Base {
    from: Vec<f64>,
    dir: Vec<f64>,
    gn: f64,
    grad: Vec<f64>,
    halvings: u32,
}

/// [`polish_mode`]'s result: the gradient, with its `η̂` and objective left on `out`.
pub fn finish(
    out: &mut ModeOut, served: Option<(Vec<f64>, Vec<f64>, Option<f64>)>,
) -> Option<Vec<f64>> {
    let (g, eta, objective) = served?;
    out.eta_polished = Some(eta);
    out.objective = objective;
    Some(g)
}

/// `H⁻¹b` for the mode system `H w = ∇_η F` (`H` the exact inner Hessian at `η̂`): a
/// Cholesky solve at a strict mode, else a pivoted LU. The identity `Ψ = F − wᵀ∇_η l` needs
/// `η̂` stationary and `H` nonsingular, not definite, and an EBE that the inner search's
/// fallback left at a stationary point whose exact `H` is indefinite is still one: declining
/// it sent the subject to the reconverged finite-difference score, `2·n_x` EBE re-solves (on
/// a 141-weight covariate network under Laplace, 43 such subject-iterations were most of the
/// fit). `None` when `H` is singular or the solve is not finite.
///
/// The indefinite branch also needs the stationarity the identity rests on: there `η̂` came
/// from a certified or iteration-limited inner search, which need not be stationary in
/// `‖g‖∞` (see [`MODE_STATIONARY_TOL`]), and the gradient `wᵀ∇_η l` drops is then not zero. `grad_l` is `∇_η l(η̂)`; above
/// [`MODE_STATIONARY_TOL`] the subject declines (#2093 review), and the caller re-solves its EBE
/// and scores it there (`agq::ScoreRoute::ResolvedExact`) rather than take a held-EBE score.
///
/// The SPD branch takes no such gate, deliberately. Near a strict mode `η̂ = η* + ε` and
/// `∂Ψ/∂x` misses the converged objective's total derivative by `O(|∇_η l|)` only, while
/// every salvage a decline could take drops the EBE response, an `O(1)` error: measured off
/// a Laplace mode, 2.1e-3 vs 3.0 at `|ε| ≈ 1e-3` and 2.1e-2 vs 2.6 at 1e-2
/// (`off_the_mode_the_identity_beats_the_held_ebe_gradient`). An indefinite `H` off the mode
/// is not near a minimum at all, which is what the gate above refuses.
///
/// A declined gate is judged again by `inner` — the gradient the inner search converged on
/// ([`inner_search_gradient`]) — which is evaluated only then: a definite `H` never reads a
/// gradient, and a singular `H` or a non-finite `w` declines whatever the gradient, so
/// neither pays its recording.
pub fn mode_solve(
    h: &DMatrix<f64>, b: &DVector<f64>, grad_l: &[f64], inner: impl FnOnce() -> Option<Vec<f64>>,
) -> Option<DVector<f64>> {
    if let Some(c) = h.clone().cholesky() {
        return Some(c.solve(b));
    }
    let stationary =
        |g: &[f64]| crate::sens::num::nan_max_abs(g.iter().copied()) <= MODE_STATIONARY_TOL;
    if !(stationary(grad_l) || inner().is_some_and(|g| stationary(&g))) {
        return None;
    }
    // A stationary point whose `H` is not definite. Nonsingular: the plain solve. Singular
    // (exactly, or to within `PINV_RCOND` of its largest eigenvalue, where the solve is
    // rounding): the pseudo-inverse response, `dη̂/dx` in the range of `H`, which is the
    // limit the objective has.
    h.clone()
        .full_piv_lu()
        .solve(b)
        .filter(|w| w.iter().all(|v| v.is_finite()) && !nearly_singular(h))
        .or_else(|| pinv_solve(h, b))
}

/// The eigenvalues below this fraction of `H`'s largest, in magnitude, are a null space.
pub const PINV_RCOND: f64 = 1e-12;

pub fn nearly_singular(h: &DMatrix<f64>) -> bool {
    let ev = h.clone().symmetric_eigen().eigenvalues;
    let top = crate::sens::num::nan_max_abs(ev.iter().copied());
    !top.is_finite() || ev.iter().any(|v| v.abs() <= PINV_RCOND * top)
}

/// `H⁺ b`: the Moore–Penrose solve over the eigenvalues above [`PINV_RCOND`]. `None` when
/// `H` is not finite.
pub fn pinv_solve(h: &DMatrix<f64>, b: &DVector<f64>) -> Option<DVector<f64>> {
    if !h.iter().all(|v| v.is_finite()) {
        return None;
    }
    let eig = h.clone().symmetric_eigen();
    let top = crate::sens::num::nan_max_abs(eig.eigenvalues.iter().copied());
    let mut w = DVector::zeros(b.len());
    for (k, &lam) in eig.eigenvalues.iter().enumerate() {
        if lam.abs() > PINV_RCOND * top {
            let v = eig.eigenvectors.column(k);
            w += &v * (v.dot(b) / lam);
        }
    }
    w.iter().all(|v| v.is_finite()).then_some(w)
}

/// A damped Newton step on the inner objective from `η̂` where `∇_η l = g`, `∇²_η l = H`:
/// `−Σ_k v_k (v_kᵀg) / max(|λ_k|, floor)`, the spectrum reflected (a negative eigenvalue is
/// walked downhill, not up) and floored at `PINV_RCOND` of its largest, the same
/// Levenberg-style safeguard as the inner search's fallback. `None` when `H` or `g` is not
/// finite.
pub fn newton_polish_step(h: &DMatrix<f64>, g: &[f64]) -> Option<Vec<f64>> {
    if !h.iter().chain(g).all(|v| v.is_finite()) {
        return None;
    }
    let eig = h.clone().symmetric_eigen();
    let top = crate::sens::num::nan_max_abs(eig.eigenvalues.iter().copied());
    let floor = (1e-8 * top).max(f64::MIN_POSITIVE);
    let gv = DVector::from_column_slice(g);
    let mut step = DVector::zeros(g.len());
    for (k, &lam) in eig.eigenvalues.iter().enumerate() {
        let v = eig.eigenvectors.column(k);
        step -= &v * (v.dot(&gv) / lam.abs().max(floor));
    }
    // A trust radius: a reflected Newton step from far off the mode (a flat direction, a
    // saddle) can be arbitrarily long, and the objective is not quadratic out there.
    let norm = step.norm();
    if norm > POLISH_RADIUS {
        step *= POLISH_RADIUS / norm;
    }
    step.iter().all(|v| v.is_finite()).then(|| step.as_slice().to_vec())
}

/// `∇_η l(η̂)` by the engine the inner search converged with ([`exact_inner_gradient`]'s
/// η-space recording), for [`mode_solve`]'s stationarity gate. The identity's own recording
/// may have been lifted from PK space, and both are exact derivatives of the solve — but of
/// two different floating-point computations, which part by the solver's tolerance where
/// the tangents are not error-controlled: an explicit method stepping at its stability
/// edge amplifies their rounding as it amplifies the values' (measured on a two-compartment
/// RK45 subject, `3.5e-5` of the derivative row at the last observation, values bit for
/// bit). Whether `η̂` is stationary is a statement about the gradient the search drove to
/// zero, so on a declined gate it is judged by that gradient. `None` outside its scope.
#[allow(clippy::too_many_arguments)]
pub fn inner_search_gradient(
    model: &CompiledModel, subject: &Subject,
    lay: Option<&crate::stats::stacked_layout::StackedLayout>, theta: &[f64], eta: &[f64],
    ctx: &LikCtx, pv: &ParT<f64>, frozen: Option<&[f64]>,
) -> Option<Vec<f64>> {
    let sigma = filter_sigma(&ctx.params.sigma.values, &ctx.params.residual_correlations);
    let p = canonical_jets1(model, subject, lay, theta, Some(&sigma), eta)?;
    let (f, g) = p.f_g();
    inner_grad(ctx, &f, &g, eta, pv, frozen)
}

/// The largest `|∇_η l(η̂)|∞` [`mode_solve`] treats as a stationary point on its indefinite
/// branch: ten times the inner search's default gradient tolerance (`inner_tol = 1e-5`).
///
/// A gradient test of its own, **not** the inner search's certificate restated: a certified
/// EBE can fail it (#2557). `FallbackCertifier`'s gradient arm (`‖g‖ < tol`) meets it at the
/// default `inner_tol` in the raw metric, but not above `inner_tol = 1e-4`, and not under
/// FREM's preconditioned stop (#406), whose posterior-variance weights (~1e-6 on the covariate
/// pseudo-observation dimensions) admit a raw `|g|∞` near 1e-2. Its Newton-step arm
/// (`‖H⁻¹g‖ < tol`) admits `|g|` up to `c·tol` along a direction of curvature `c`, and its
/// resolution arm (`½gᵀH⁻¹g ≤ INNER_FTOL_REL·(1 + |f|)`) bounds no gradient. Measured under
/// `inner_optimizer = nelder_mead`: a `one_cpt_infusion` EBE certified by the Newton arm at
/// `‖g‖∞ = 0.18`, curvature ~3e4. The stall stop on a numerical objective bounds no gradient
/// either. Such a point declines here, to the same route as any other decline.
///
/// Kept rather than widened to accept those arms. The bound the identity's error obeys at a
/// certified point, `√(2·INNER_FTOL_REL·(1 + |f|))` SEs, rests on a positive definite `H`, and
/// both Newton arms need the certifier's finite-difference Hessian to factor. A certified
/// point that reaches this branch is one where that Hessian and the exact one disagree on
/// definiteness: the case the bound says nothing about. `mode_solve` also does not know
/// whether `η̂` was certified.
pub const MODE_STATIONARY_TOL: f64 = 1e-4;

/// The θ leaves of one recording and, when the weights reach the likelihood through the
/// networks' outputs alone (`hessian::NnReduction`), those outputs on the **same** number
/// type: the recording reads them in place of evaluating the networks over the weights. The
/// type is the guarantee — a recording can only be handed outputs of its own type, so there
/// is no thread-local channel to miss or to nest (#2293 review).
pub struct ThetaLeaves<'a, T> {
    pub(super) theta: &'a [T],
    /// σ as leaves, for an SDE subject's recording of its EKF variance rows ([`record_sde_rows`]).
    pub(super) sigma: Option<&'a [T]>,
    #[cfg(feature = "nn")]
    pub(super) nn: Option<&'a [Vec<T>]>,
}

impl<'a, T> ThetaLeaves<'a, T> {
    /// θ leaves alone: every network is evaluated on the recording's number type.
    pub fn theta(theta: &'a [T]) -> Self {
        ThetaLeaves {
            theta,
            sigma: None,
            #[cfg(feature = "nn")]
            nn: None,
        }
    }

    /// These leaves with σ as parameter slots after θ.
    pub(super) fn with_sigma(mut self, sigma: Option<&'a [T]>) -> Self {
        self.sigma = sigma;
        self
    }

    /// θ leaves with the networks' outputs (`None`: evaluate the networks; without the `nn`
    /// feature a model has no networks to stand aside).
    pub(super) fn with_nn(theta: &'a [T], nn: Option<&'a [Vec<T>]>) -> Self {
        #[cfg(not(feature = "nn"))]
        let _ = nn;
        ThetaLeaves {
            theta,
            sigma: None,
            #[cfg(feature = "nn")]
            nn,
        }
    }
}

impl<T> std::ops::Deref for ThetaLeaves<'_, T> {
    type Target = [T];
    fn deref(&self) -> &[T] {
        self.theta
    }
}

/// The individual parameters over the tape, placed in their PK slots (`None` where the
/// program writes no slot): the parameter program itself evaluated on the recording's number type, so its
/// η-tangents are `∂p/∂η`, its payload `∂²p/∂η²`, and its θ-dependence is on the tape.
pub fn taped_params<T: VmNum>(
    model: &CompiledModel, prog: &crate::parser::model_parser::IndivParamProgram, n_slots: usize,
    theta: &ThetaLeaves<'_, T>, eta: &[T], cov: &std::collections::HashMap<String, f64>,
) -> Vec<Option<T>> {
    // `[covariate_nn]` outputs on `T`, handed to the program as an argument: the ones the
    // recording was given (`ThetaLeaves::nn`), or the networks over the θ (weight) inputs.
    #[cfg(feature = "nn")]
    let computed: Vec<Vec<T>>;
    #[cfg(feature = "nn")]
    let nn: &[Vec<T>] = match theta.nn {
        Some(z) => z,
        None if model.covariate_nns.is_empty() => &[],
        None => {
            computed = model
                .covariate_nns
                .iter()
                .map(|nn| {
                    let w =
                        &theta[nn.weights_offset..nn.weights_offset + nn.mapper.mlp().n_weights()];
                    // Weights with no derivative (every inner recording): the network on
                    // `f64` — memoised across the solve — lifted, not on the dual.
                    if w.iter().all(|t| t.is_constant()) {
                        if let Some(wf) =
                            w.iter().map(|t| t.nonrec_val()).collect::<Option<Vec<f64>>>()
                        {
                            if let Ok(y) = nn.mapper.forward_raw(&wf, cov) {
                                return y.into_iter().map(T::from_f64).collect();
                            }
                        }
                    }
                    nn.mapper.forward_raw_g(w, cov)
                })
                .collect();
            &computed
        }
    };
    #[cfg(not(feature = "nn"))]
    let nn: &[Vec<T>] = {
        let _ = model;
        &[]
    };
    let vals = prog.eval_params_g(theta, eta, cov, nn);
    let mut by_slot = crate::scratch::take_for_opt::<T>(n_slots);
    by_slot.resize(n_slots, None);
    for (&(slot, _), &v) in prog.pk_var_slots().iter().zip(vals.iter()) {
        if slot < n_slots {
            by_slot[slot] = Some(v);
        }
    }
    crate::scratch::give_for(vals);
    by_slot
}

/// `y / s` where the `[scaling]` divisor is a finite positive number, else `NaN`: production's
/// `divide_by_obs_scale`, a prediction the model cannot make at this `(θ, η)`.
///
/// The recording serves such a point as the plan it is — a branch guard on `s` and constant `NaN`
/// predictions — instead of declining. A decline here (`None`) condemned the whole subject to
/// finite differences for the rest of the fit, and the point is an ordinary one: an inner search
/// that overshoots to an extreme η (`V = TVV·exp(η)` underflowing to 0) records its first plan
/// there. A diverged subject is a `NaN` value, as on the non-finite timeline (#1189), which the
/// objective already turns into a rejected trial point.
pub fn divide_by_scale<T: VmNum>(y: T, s: T) -> T {
    // `0 < s < ∞`: a `NaN` fails both.
    if s.br_cmp_c(crate::sens::num::BranchCmp::Gt, 0.0)
        && s.br_cmp_c(crate::sens::num::BranchCmp::Lt, f64::INFINITY)
    {
        y / s
    } else {
        T::from_f64(f64::NAN)
    }
}

/// An expression or per-CMT `obs_scale` divisor, applied after an ODE walk as the providers
/// do: each prediction divided by its observation's scale (`divide_by_obs_scales`), then the
/// LTBS log. A uniform constant scale was already divided in the walk
/// (`apply_output_transform`), so only an expression or per-CMT scale comes through.
pub fn apply_expression_scale<T: VmNum>(
    model: &CompiledModel, subject: &Subject, theta: &[T], eta: &[T], key: &dyn Fn(usize) -> usize,
    slot: &dyn Fn(usize, usize) -> T, mut preds: Vec<T>,
) -> Option<Vec<T>> {
    if !matches!(model.scaling, ScalingSpec::ExpressionScale { .. } | ScalingSpec::PerCmt(_)) {
        return Some(preds);
    }
    divide_by_obs_scales(model, subject, theta, eta, key, slot, &mut preds)?;
    if model.log_transform {
        for y in preds.iter_mut() {
            // Production's order: the scale, then the LTBS log (`apply_output_transform`
            // left it for here).
            *y = crate::pk::ltbs_log_g(*y);
        }
    }
    Some(preds)
}

/// Each prediction divided by its observation's `[scaling]` divisor on the tape, as
/// production's `pk::obs_scale_divisors` (#3248): its CMT's entry (a CMT with no entry a `NaN`
/// prediction) at observation `j`'s own taped individual parameters `slot(j, ·)` and
/// covariates. Observations with one `key(j)` read one parameter set, so each CMT's scale is
/// recorded once per key. `None` for an expression with no compiled program or a nested
/// per-CMT map, which the parser never builds.
fn divide_by_obs_scales<T: VmNum>(
    model: &CompiledModel, subject: &Subject, theta: &[T], eta: &[T], key: &dyn Fn(usize) -> usize,
    slot: &dyn Fn(usize, usize) -> T, preds: &mut [T],
) -> Option<()> {
    let mut scales: std::collections::HashMap<(usize, usize), Option<T>> = Default::default();
    for (j, y) in preds.iter_mut().enumerate() {
        let (spec, cmt) = match &model.scaling {
            ScalingSpec::PerCmt(map) => {
                let cmt = *subject.obs_cmts.get(j)?;
                (map.get(&cmt), cmt)
            }
            spec => (Some(spec), 0),
        };
        let s = match scales.get(&(key(j), cmt)) {
            Some(&s) => s,
            None => {
                let s = match spec {
                    Some(spec) => {
                        scale_of_spec(spec, theta, eta, subject.obs_cov(j), &|sl| slot(j, sl))?
                    }
                    None => Some(T::from_f64(f64::NAN)),
                };
                scales.insert((key(j), cmt), s);
                s
            }
        };
        if let Some(s) = s {
            *y = divide_by_scale(*y, s);
        }
    }
    Some(())
}

/// One `[scaling]` entry's divisor over the tape (`None`: no division): a constant, or the
/// expression on `theta`/`eta` with the individual parameters `slot` reads. `None` for an
/// entry with no compiled program or a nested per-CMT map, which the parser never builds.
pub fn scale_of_spec<T: VmNum>(
    spec: &ScalingSpec, theta: &[T], eta: &[T],
    covariates: &std::collections::HashMap<String, f64>, slot: &dyn Fn(usize) -> T,
) -> Option<Option<T>> {
    Some(match spec {
        ScalingSpec::None => None,
        ScalingSpec::ScalarScale(k) => Some(T::from_f64(*k)),
        ScalingSpec::ExpressionScale { deriv: Some(prog), .. } => {
            let vars: Vec<T> = prog.var_to_pk_slot().iter().map(|&sl| slot(sl)).collect();
            Some(prog.eval_scale_g(theta, eta, covariates, &vars))
        }
        ScalingSpec::ExpressionScale { .. } | ScalingSpec::PerCmt(_) => return None,
    })
}

/// What a readout reads directly beside the individual parameters, as the recording's own
/// values: the θ leaves and the BSV η (a readout cannot name a κ).
pub fn readout_leaves<'a, T>(
    model: &CompiledModel, th: &'a ThetaLeaves<'_, T>, et: &'a [T],
) -> crate::sens::ode_provider::ReadoutLeaves<'a, T> {
    crate::sens::ode_provider::ReadoutLeaves { theta: th.theta, eta: &et[..model.n_eta] }
}

/// ODE engine: the static superposition walk, or (time-varying covariates, lag times,
/// steady state, modeled doses, `TIME`, resets) the event-driven walk, with `init(...)`
/// on either through the compiled init program (`init_seed`).
pub fn record_ode<T: VmNum>(
    model: &CompiledModel, subject: &Subject, theta: &[f64], eta: &[f64], th: &ThetaLeaves<'_, T>,
    et: &[T],
) -> Option<Vec<T>> {
    let ode = model.ode_spec.as_ref()?;
    let prog = ode.indiv_param_program.as_ref()?;
    // A modified-release subject the value path serves in closed form is recorded as that
    // closed form, not as the integration of its ODE twin (no solver loop in the plan).
    #[cfg(any(test, feature = "test-support"))]
    let mr_off = MR_PLAN_OFF.with(|c| c.get());
    #[cfg(not(any(test, feature = "test-support")))]
    let mr_off = false;
    if let Some(s) = crate::pk::modified_release::mr_scope_any_domain(model, subject, theta, eta)
        .filter(|_| !mr_off)
    {
        // [`mr_scope`](crate::pk::modified_release::mr_scope)'s test of the point, made on the
        // recording's values: whichever engine records below, the plan's guard holds only
        // where a recording would pick the same one (#3745).
        let by_slot = taped_params(model, prog, s.pk.values.len(), th, et, &subject.covariates);
        let params: Vec<T> =
            by_slot.iter().zip(&s.pk.values).map(|(d, &v)| d.unwrap_or(T::from_f64(v))).collect();
        let dp = crate::pk::modified_release::recover_disp_params_g::<T>(
            s.spec,
            &s.disp,
            &params,
            &subject.covariates,
        )?;
        if !crate::pk::modified_release::routes_flip(s.spec, &dp, &params) {
            return record_modified_release(model, subject, &s, th, et, &by_slot, &params, &dp);
        }
    }
    if static_walk_subject_supported(model, subject) {
        let pk = (model.pk_param_fn)(theta, eta, &subject.covariates, 0.0);
        let by_slot = taped_params(model, prog, pk.values.len(), th, et, &subject.covariates);
        let params_dual: Vec<T> =
            by_slot.iter().zip(&pk.values).map(|(d, &v)| d.unwrap_or(T::from_f64(v))).collect();
        let init_state = init_seed::<T>(ode, &params_dual)
            .unwrap_or_else(|| vec![T::from_f64(0.0); ode.n_states]);
        let preds = integrate_seeded_duals(
            model,
            subject,
            &pk.values,
            &params_dual,
            &init_state,
            readout_leaves(model, th, et),
        )?;
        let slot =
            |_: usize, sl: usize| by_slot.get(sl).copied().flatten().unwrap_or(T::from_f64(0.0));
        return apply_expression_scale(model, subject, th, et, &|_| 0, &slot, preds);
    }
    if !event_walk_subject_supported(model, subject) {
        return None;
    }
    let uses_time = crate::parser::model_parser::compiled_model_uses_time_builtin(model);
    let (pk_at_dose, pk_at_obs, pk_at_pk_only, pk_at_reset) =
        seed_tvcov_snapshots::<T>(model, subject, uses_time, |cov, time| {
            // One taped parameter set per distinct covariate snapshot (the seeder caches by key).
            let _time_guard =
                crate::parser::model_parser::ModelTimeGuard::enter_if(uses_time, time);
            let pk = (model.pk_param_fn)(theta, eta, cov, time);
            let by_slot = taped_params(model, prog, pk.values.len(), th, et, cov);
            Some(
                by_slot.iter().zip(&pk.values).map(|(d, &v)| d.unwrap_or(T::from_f64(v))).collect(),
            )
        })?;
    let preds = integrate_tvcov_readout::<T>(
        model,
        subject,
        &pk_at_dose,
        &pk_at_obs,
        &pk_at_pk_only,
        &pk_at_reset,
        readout_leaves(model, th, et),
        true,
    );
    // Each observation's scale at its own record's parameters (production's
    // `obs_scale_divisors`, #3248); a subject whose records all read one set records it once.
    let per_obs = subject.has_tv_covariates() || uses_time;
    let key = |j: usize| if per_obs { j } else { 0 };
    let slot = |j: usize, sl: usize| pk_at_obs[j].get(sl).copied().unwrap_or(T::from_f64(0.0));
    apply_expression_scale(model, subject, th, et, &key, &slot, preds)
}

#[cfg(any(test, feature = "test-support"))]
thread_local! {
    /// Test switch: record a modified-release subject as its ODE twin, as before the closed
    /// form was recorded, for the tests whose subject is the ODE walk (its onset anchoring, its
    /// cross-check against the closed form). Read at recording time only, so it is set around a
    /// fresh model, whose plans are its own.
    pub static MR_PLAN_OFF: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// Modified-release closed form on the tape: the one generic kernel the value path runs
/// (`pk::modified_release::mr_observable_g`) over the recording type, its disposition
/// recovered from the compiled RHS and readout programs on the taped parameters
/// (`recover_disp_params_g`), then the output transforms and scale as the ODE walks apply them.
/// Admission (`mr_scope`) is the value path's own gate, so value and plan serve one set of
/// subjects; a point where a recorded branch (a flip-flop domain, a non-positive slope) flips
/// fails the plan's guard and is re-recorded, where the gate declines to the ODE walk.
#[allow(clippy::too_many_arguments)]
pub fn record_modified_release<T: VmNum>(
    model: &CompiledModel, subject: &Subject, s: &crate::pk::modified_release::MrScope<'_>,
    th: &ThetaLeaves<'_, T>, et: &[T], by_slot: &[Option<T>], params: &[T],
    dp: &crate::pk::modified_release::DispParams<T>,
) -> Option<Vec<T>> {
    use crate::types::{PK_IDX_F, PK_IDX_LAGTIME};
    let (lag_cmt, f_bio) = (params[PK_IDX_LAGTIME], params[PK_IDX_F]);
    let preds: Vec<T> = subject
        .obs_times
        .iter()
        .map(|&t| {
            let y = crate::pk::modified_release::mr_observable_g(
                dp,
                &s.spec.input_rate,
                &subject.doses,
                T::from_f64(t),
                params,
                lag_cmt,
                f_bio,
            );
            crate::sens::ode_provider::apply_output_transform(model, y)
        })
        .collect();
    let slot = |_: usize, sl: usize| by_slot.get(sl).copied().flatten().unwrap_or(T::from_f64(0.0));
    apply_expression_scale(model, subject, th, et, &|_| 0, &slot, preds)
}

/// An SDE subject's EKF rows ([`crate::stats::likelihood::ekf_rows`], #1285) as recorded
/// outputs: the `n` one-step-ahead predictions, then the `n` pre-update variances
/// `P[obs, obs]`, from the one filter
/// ([`crate::ode::ekf::solve_ekf_g`]) over the recording type, its individual parameters the
/// parameter program on the η and θ leaves, its Kalman `R` the residual variance at the
/// filter's own mean (production's: one solve) with σ (then the `block_sigma` ρ) as the leaves after θ, and its diffusion variances the θ leaves from
/// `diffusion_theta_start`, floored at zero. A modeled `RATE=-1/-2` dose is resolved on the
/// values, as production resolves it, and its `R`/`D` handed to the filter as the parameter it
/// is, so the moving window end carries its derivatives. The records it conditions on, and
/// their values, are production's (`ekf_assimilated_value`).
pub fn record_sde_rows<T: VmNum>(
    model: &CompiledModel, subject: &Subject, theta: &[f64], eta: &[f64], th: &ThetaLeaves<'_, T>,
    et: &[T], sigma: &[T],
) -> Option<Vec<T>> {
    use crate::sens::num::BranchCmp;
    let ode = model.ode_spec.as_ref()?;
    let prog = ode.indiv_param_program.as_ref()?;
    let start = model.diffusion_theta_start?;
    // Production's `ekf_rows` is one filter pass over one parameter set: the BSV η̂ alone
    // under IOV (κ = 0), the subject's static covariates, `TIME = 0`; its Kalman `R` reads
    // the filter's own mean, before any output scale or LTBS. So none of those
    // is a decline here, and tv covariates, toggles and `TIME` are read exactly as it reads
    // them (not at all).
    let (eta, et) = (&eta[..model.n_eta], &et[..model.n_eta]);
    let pk = (model.pk_param_fn)(theta, eta, &subject.covariates, 0.0);
    let by_slot = taped_params(model, prog, pk.values.len(), th, et, &subject.covariates);
    let params: Vec<T> =
        by_slot.iter().zip(&pk.values).map(|(d, &v)| d.unwrap_or(T::from_f64(v))).collect();
    let zero = T::from_f64(0.0);
    let init = init_seed::<T>(ode, &params).unwrap_or_else(|| vec![zero; ode.n_states]);
    let modeled: Vec<Option<T>> = subject
        .doses
        .iter()
        .map(|d| modeled_slot_for(&ode.dose_attr_map, d).map(|(_, slot)| params[slot]))
        .collect();
    let resolved = crate::dosing::resolve_subject_doses(subject, &ode.dose_attr_map, &pk.values);
    let mut diffusion = vec![zero; ode.n_states];
    for (k, &state) in model.diffusion_state_indices.iter().enumerate() {
        if let (Some(&x), true) = (th.get(start + k), state < ode.n_states) {
            diffusion[state] = if x.br_cmp_c(BranchCmp::Lt, 0.0) { zero } else { x };
        }
    }
    let dose_f: Vec<T> =
        resolved.doses.iter().map(|d| dose_f_bio(ode, &params, d.cmt_raw())).collect();
    // The Kalman `R` of record `j` is that row's scored variance (#3126), production's
    // `row_residual_variance`: the magnitude row (`weight =`, a `power` exponent) over the θ
    // leaves, and `exp(2η_r)` on the η leaves. The row is θ/covariate/TIME-only, so it is
    // evaluated once here.
    let rows: Option<Vec<Vec<T>>> = match model.ruv_magnitude.as_ref().filter(|rm| rm.is_active()) {
        Some(rm) => Some(
            (0..subject.observations.len())
                .map(|j| rm.eval_subject_obs_g(&model.error_spec, subject, j, th.theta))
                .collect::<Option<Vec<_>>>()?,
        ),
        None => None,
    };
    let ruv = match model.residual_error_eta {
        Some(r) => (T::from_f64(2.0) * et[r]).exp(),
        None => T::from_f64(1.0),
    };
    let keys = model.error_spec.obs_keys(subject);
    // The σ leaves are followed by the `block_sigma` ρ's ([`filter_sigma`]).
    let (sigma, rho) = sigma.split_at(model.default_params.sigma.values.len());
    let n_shape = sigma.len();
    let r_of = |j: usize, f: T| -> T {
        let (loads, n) = crate::sens::focei_kernel::row_loadings_g(
            &model.error_spec,
            keys.get(j).copied().unwrap_or(0),
            n_shape,
            sigma.len(),
            f,
            rows.as_ref().and_then(|m| m.get(j)).map(Vec::as_slice),
        );
        let pairs = &model.residual_correlations;
        let v = crate::stats::residual_error::loadings_variance_g(&loads[..n], sigma, pairs, |k| {
            rho[k]
        }) * ruv;
        // `ode_predictions_ekf_with_diffusion`'s guard: an unusable variance reads as 1.
        if v.br_cmp_c(BranchCmp::Gt, 0.0) && v.br_cmp_c(BranchCmp::Lt, f64::INFINITY) {
            v
        } else {
            T::from_f64(1.0)
        }
    };
    let correlated = match &model.residual_serial {
        Some(s) => Some(crate::stats::residual_error::serial_covariance_g(
            model,
            subject,
            sigma,
            *th.get(s.rho_theta)?,
            ruv,
            |j, f| {
                crate::sens::focei_kernel::serial_loadings(
                    model,
                    keys.get(j).copied().unwrap_or(0),
                    sigma.len(),
                    f,
                    rows.as_ref().and_then(|m| m.get(j)).map(Vec::as_slice),
                )
            },
        )?),
        None => None,
    };
    let pts = crate::ode::ekf::solve_ekf_correlated_g::<T, _>(
        &crate::ode::ekf::ProgramRhs(ode.rhs_program.as_ref()?),
        ode.n_states,
        ode.obs_cmt_idx()?,
        &diffusion,
        &params,
        &dose_f,
        &modeled,
        &init,
        &resolved.doses,
        &resolved.obs_times,
        &r_of,
        correlated.as_ref().map(|c| c as crate::ode::ekf::ResidualCovariance<'_, T>),
        &|j, _| crate::stats::likelihood::ekf_assimilated_value(model, subject, j).map(T::from_f64),
        ode.effective_solver_opts(),
    );
    Some(pts.iter().map(|p| p.ipred).chain(pts.iter().map(|p| p.p_obs)).collect())
}

/// Closed-form engine: static superposition (lag, SS, readout, scalar scale, LTBS).
pub fn record_analytic<T: VmNum>(
    model: &CompiledModel, subject: &Subject, theta: &[f64], eta: &[f64], th: &ThetaLeaves<'_, T>,
    et: &[T],
) -> Option<Vec<T>> {
    if !closed_form_serves(model, subject)
        || crate::sens::provider::closed_form_walks(model, subject)
    {
        return None;
    }
    let prog = crate::sens::provider::analytic_param_program(model)?;
    let pk = (model.pk_param_fn)(theta, eta, &subject.covariates, 0.0);
    let by_slot = taped_params(model, prog, pk.values.len(), th, et, &subject.covariates);
    let preds = crate::sens::provider::analytic_static_predictions(
        model,
        subject,
        &pk,
        |slot| by_slot.get(slot).copied().flatten(),
        th,
        et,
    );
    crate::scratch::give_opt_for::<T>(by_slot);
    let preds = preds?;
    closed_form_finish(model, subject, theta, eta, th, et, prog, None, preds)
}

/// ODE IOV engine: the event walk fed per-occasion-group parameter sets
/// (`seed_iov_events`, as `predict_iov` does), each the parameter program evaluated on
/// the combined `[η_bsv, κ_g]` leaves of its group (κ held at zero for an ungrouped
/// pk-only row). `eta`/`et` are the stacked `[η_bsv, κ_0, …, κ_{K−1}]`.
pub fn record_ode_iov<T: VmNum>(
    model: &CompiledModel, subject: &Subject, layout: &crate::stats::stacked_layout::StackedLayout,
    theta: &[f64], eta: &[f64], th: &ThetaLeaves<'_, T>, et: &[T],
) -> Option<Vec<T>> {
    let ode = model.ode_spec.as_ref()?;
    let prog = ode.indiv_param_program.as_ref()?;
    ode_iov_walk_scope(model, subject, layout)?;
    if layout.n_stacked() > et.len() {
        return None;
    }
    let n_eta = model.n_eta;
    let uses_time = crate::parser::model_parser::compiled_model_uses_time_builtin(model);
    let combined = |g: Option<usize>| -> (Vec<f64>, Vec<T>) {
        let mut d: Vec<T> = et[..n_eta].to_vec();
        match g {
            Some(g) => d.extend_from_slice(&et[layout.kappa_range(g)]),
            None => d.extend(std::iter::repeat_n(T::from_f64(0.0), model.n_kappa)),
        }
        let v = match g {
            Some(g) => layout.combined_effect(eta, g),
            None => layout.combined_pk_only(eta),
        };
        (v, d)
    };
    let seed = |g: Option<usize>,
                cov: &std::collections::HashMap<String, f64>,
                time: f64|
     -> Option<Vec<T>> {
        let _time_guard = crate::parser::model_parser::ModelTimeGuard::enter_if(uses_time, time);
        let (v, d) = combined(g);
        let pk = (model.pk_param_fn)(theta, &v, cov, time);
        let by_slot = taped_params(model, prog, pk.values.len(), th, &d, cov);
        Some(by_slot.iter().zip(&pk.values).map(|(d, &v)| d.unwrap_or(T::from_f64(v))).collect())
    };
    let cov = &subject.covariates;
    let k = layout.n_groups();
    let static_groups =
        || -> Option<Vec<Vec<T>>> { (0..k).map(|g| seed(Some(g), cov, 0.0)).collect() };
    let per_event = iov_walk_per_event(model, subject);
    let shared = if per_event { None } else { Some(static_groups()?) };
    let (pk_at_dose, pk_at_obs, pk_at_pk_only, pk_at_reset) = seed_iov_events::<T>(
        model,
        subject,
        layout.occ_to_group(),
        k,
        per_event,
        cov,
        shared.as_deref(),
        |g, c, t| seed(Some(g), c, t),
        |c, t| seed(None, c, t),
    )?;
    let preds = integrate_tvcov_readout::<T>(
        model,
        subject,
        &pk_at_dose,
        &pk_at_obs,
        &pk_at_pk_only,
        &pk_at_reset,
        readout_leaves(model, th, et),
        true,
    );
    if !matches!(model.scaling, ScalingSpec::ExpressionScale { .. } | ScalingSpec::PerCmt(_)) {
        return Some(preds);
    }
    // Each observation's scale at its own record's parameters, which carry its occasion
    // group's κ (`predict_iov`'s per-occasion `apply_scaling`, per observation since #3248).
    // Without a covariate or `TIME` moving them, a group's records share one set.
    let group: Vec<usize> = (0..preds.len())
        .map(|j| layout.group_of(*subject.occasions.get(j)?))
        .collect::<Option<_>>()?;
    let per_obs = subject.has_tv_covariates() || uses_time;
    let key = |j: usize| if per_obs { j } else { group[j] };
    let slot = |j: usize, sl: usize| pk_at_obs[j].get(sl).copied().unwrap_or(T::from_f64(0.0));
    apply_expression_scale(model, subject, th, &et[..n_eta], &key, &slot, preds)
}

/// A rate-defined infusion under an estimated bioavailability, which production
/// *reshapes* (#419: the rate held, the window stretched to `F·dur`). The superposition
/// kernels take each window as a fixed f64, so these subjects take the closed-form event
/// walk, whose dose resolution carries the stretched window as a moving boundary.
pub fn closed_form_reshapes_f_window(model: &CompiledModel, subject: &Subject) -> bool {
    model.has_bioavailability() && subject.has_rate_defined_infusion()
}

/// An analytic `init(...)` re-seeded at a reset row whose `$PK` inputs can differ from the
/// `t = 0` ones: the row carries its own covariates, or the model reads `TIME`. Production
/// evaluates the re-seed's amount and decay at that row (#3304), which the static
/// superposition's one snapshot cannot, so these subjects take the closed-form event walk.
pub fn closed_form_init_reseeds_per_row(model: &CompiledModel, subject: &Subject) -> bool {
    !model.analytical_init.is_empty()
        && subject.has_resets()
        && (!subject.reset_covariates.is_empty()
            || crate::parser::model_parser::compiled_model_uses_time_builtin(model))
}

/// What either closed-form recorder needs from the model and subject, beyond its own
/// engine: the closed form's model scope (`closed_form_model_scope`), and a subject it
/// predicts at all (`subject_feeds_analytical_pk`).
pub fn closed_form_serves(model: &CompiledModel, subject: &Subject) -> bool {
    crate::sens::provider::closed_form_model_scope(model)
        && crate::pk::subject_feeds_analytical_pk(model, subject)
}

/// The closed-form output stage on the tape, as production's `apply_scaling` then
/// `apply_log_transform`: each observation divided by its scale (`divide_by_obs_scales`) —
/// none, a constant, an expression, or per compartment any of those — then the LTBS log.
/// `obs` gives each observation's key and taped parameters (the event engine's records);
/// `None` reads the subject-static `t = 0` parameters for every observation. `None` for an
/// invalid scale or one with no compiled program.
#[allow(clippy::too_many_arguments)]
pub fn closed_form_finish<T: VmNum>(
    model: &CompiledModel, subject: &Subject, theta: &[f64], eta: &[f64], th: &ThetaLeaves<'_, T>,
    et: &[T], prog: &crate::parser::model_parser::IndivParamProgram,
    obs: Option<(&dyn Fn(usize) -> usize, &dyn Fn(usize, usize) -> T)>, mut preds: Vec<T>,
) -> Option<Vec<T>> {
    let n_eta = model.n_eta;
    let static_slots: std::cell::OnceCell<Vec<Option<T>>> = std::cell::OnceCell::new();
    let static_slot = |_: usize, sl: usize| {
        let slots = static_slots.get_or_init(|| {
            let n =
                (model.pk_param_fn)(theta, &eta[..n_eta], &subject.covariates, 0.0).values.len();
            taped_params(model, prog, n, th, et, &subject.covariates)
        });
        slots.get(sl).copied().flatten().unwrap_or(T::from_f64(0.0))
    };
    let (key, slot): (&dyn Fn(usize) -> usize, &dyn Fn(usize, usize) -> T) =
        obs.unwrap_or((&|_| 0, &static_slot));
    // No scale: no division and no per-observation lookup (#2549 W1).
    if !matches!(model.scaling, ScalingSpec::None) {
        divide_by_obs_scales(model, subject, th, &et[..n_eta], key, slot, &mut preds)?;
    }
    if model.log_transform {
        preds.iter_mut().for_each(|y| *y = crate::pk::ltbs_log_g(*y));
    }
    Some(preds)
}

/// Closed-form event engine: the event-driven walk (`closed_form_event_predictions`) fed
/// each dose, observation and pk-only row its own parameter set — its covariate snapshot
/// and time, and under IOV its occasion's `[η, κ_g]` — exactly as `fill_record_params` /
/// `fill_iov_record_params` build them. Serves time-varying covariates, `TIME`, oral
/// infusion and closed-form IOV, with analytic `init(...)` impulses, a Form C readout
/// (at each observation's own parameters, as production evaluates it under IOV too) and
/// output scaling (per observation, under its occasion's κ under IOV, #3248).
pub fn record_analytic_events<T: VmNum>(
    model: &CompiledModel, subject: &Subject,
    lay: Option<&crate::stats::stacked_layout::StackedLayout>, theta: &[f64], eta: &[f64],
    th: &ThetaLeaves<'_, T>, et: &[T],
) -> Option<Vec<T>> {
    use crate::sens::propagate::PkDual;
    use crate::sens::provider as pv;
    use crate::types::{
        PK_IDX_CL, PK_IDX_F, PK_IDX_KA, PK_IDX_Q, PK_IDX_Q3, PK_IDX_V, PK_IDX_V2, PK_IDX_V3,
    };
    let iov = model.n_kappa > 0;
    // The program must cover every slot the closed form reads, and read the combined
    // `[η, κ]` the records hand it.
    let prog = pv::analytic_param_program(model)
        .filter(|p| p.n_eta_axis() == model.n_eta + model.n_kappa)?;
    // Only what the shared walk or production semantics require — the forward provider's
    // readout-slot and IOV gates do not apply to a recorder that hands the
    // walk taped parameters: a compartment-free model has no walk; a modeled dose needs its
    // slot.
    if model.is_algebraic()
        || !closed_form_serves(model, subject)
        || !pv::modeled_dose_analytic_gate(model, subject)
    {
        return None;
    }
    let uses_time = crate::parser::model_parser::compiled_model_uses_time_builtin(model);
    let n_eta = model.n_eta;
    let layout = if iov { Some(lay?) } else { None };
    // The `[η, κ_g]` a record of occasion `occ` reads (κ = 0 for an ungrouped occasion):
    // values for `pk_param_fn`, tape leaves for the program.
    let combined = |occ: u32| -> (Vec<f64>, Vec<T>) {
        let Some(l) = layout else {
            return (eta.to_vec(), et.to_vec());
        };
        let mut v = eta[..n_eta].to_vec();
        let mut d = et[..n_eta].to_vec();
        match l.group_of(occ) {
            Some(g) => {
                v.extend_from_slice(&eta[l.kappa_range(g)]);
                d.extend_from_slice(&et[l.kappa_range(g)]);
            }
            None => {
                v.extend(std::iter::repeat_n(0.0, model.n_kappa));
                d.extend(std::iter::repeat_n(T::from_f64(0.0), model.n_kappa));
            }
        }
        (v, d)
    };
    let at = |occ: u32,
              cov: &std::collections::HashMap<String, f64>,
              time: f64|
     -> (crate::types::PkParams, Vec<T>) {
        let _time_guard = crate::parser::model_parser::ModelTimeGuard::enter_if(uses_time, time);
        let (v, d) = combined(occ);
        let pk = (model.pk_param_fn)(theta, &v, cov, time);
        let by_slot = taped_params(model, prog, pk.values.len(), th, &d, cov);
        let full =
            by_slot.iter().zip(&pk.values).map(|(d, &v)| d.unwrap_or(T::from_f64(v))).collect();
        (pk, full)
    };
    // Every record's `$PK` inputs: doses, then observations, then PK-only rows.
    let (n_dose, n_obs) = (subject.doses.len(), subject.obs_times.len());
    let records = crate::pk::record_pk_inputs(subject);
    let group = |occ: u32| layout.and_then(|l| l.group_of(occ));
    // `first[i]`: the record whose evaluation record `i` reuses (itself when none);
    // `None` when every record is its own. With subject-static covariates and no `TIME`
    // read, every record of one occasion group reads the same parameters, so it shares by
    // group alone (#2558: `SharingScope`).
    let first: Option<std::rc::Rc<[usize]>> =
        crate::pk::sharing_scope::first_record_with_same_pk_inputs(
            model,
            subject,
            crate::pk::sharing_scope::ShareSite::Recorder,
            records.iter().map(|&(occ, cov, _)| (group(occ), cov)),
        );
    // The distinct evaluations, and which one each record reads. Reserved for one per
    // record: a `PkParams` is 1 KiB, and growing into the vector re-copied every
    // evaluation already made, about 2% of a FOCEI fit on a model whose records cannot
    // share (#2543 review r1, row 3).
    let mut snaps: Vec<(crate::types::PkParams, Vec<T>)> = Vec::with_capacity(records.len());
    let mut snap_of: Vec<usize> = Vec::with_capacity(records.len());
    for (i, &(occ, cov, time)) in records.iter().enumerate() {
        match first.as_ref().map(|f| f[i]).filter(|&f| f != i) {
            None => {
                snap_of.push(snaps.len());
                snaps.push(at(occ, cov, time));
            }
            Some(f) => snap_of.push(snap_of[f]),
        }
    }
    // An `ADDL`-implied dose's lag is its parent row's (#1909), value and dual alike:
    // `inherit_parent_dose_attrs{,_g}` over the `(PkParams, Vec<T>)` pair, so the copies
    // come from the same `parent_dose_attr_copies`. An implied dose whose evaluation other
    // records read gets its own copy first, so they keep their lag.
    let mut readers: Option<Vec<u32>> = None;
    for (k, p, slot) in crate::pk::parent_dose_attr_copies(model, subject) {
        if snap_of[k] == snap_of[p] {
            continue;
        }
        let readers = readers.get_or_insert_with(|| {
            let mut n = vec![0; snaps.len()];
            snap_of.iter().for_each(|&s| n[s] += 1);
            n
        });
        if readers[snap_of[k]] > 1 {
            readers[snap_of[k]] -= 1;
            snaps.push(snaps[snap_of[k]].clone());
            readers.push(1);
            snap_of[k] = snaps.len() - 1;
        }
        let (dk, dp) = (snap_of[k], snap_of[p]);
        snaps[dk].0.values[slot] = snaps[dp].0.values[slot];
        debug_assert!(
            slot < snaps[dp].1.len() && slot < snaps[dk].1.len(),
            "dual seed too short for parent-dose slot {slot}"
        );
        if slot < snaps[dp].1.len() && slot < snaps[dk].1.len() {
            snaps[dk].1[slot] = snaps[dp].1[slot];
        }
    }
    let doses = &snap_of[..n_dose];
    let obs = &snap_of[n_dose..n_dose + n_obs];
    let pk_only = &snap_of[n_dose + n_obs..];
    let dual = |p: &[T]| PkDual {
        cl: p[PK_IDX_CL],
        v: p[PK_IDX_V],
        q: p[PK_IDX_Q],
        v2: p[PK_IDX_V2],
        ka: p[PK_IDX_KA],
        q3: p[PK_IDX_Q3],
        v3: p[PK_IDX_V3],
        f: p[PK_IDX_F],
    };
    let dose_pk: Vec<crate::types::PkParams> = doses.iter().map(|&s| snaps[s].0).collect();
    // A dose's `F` is its own compartment's (`F{n}`, else for compartment 1 the bare slot,
    // else 1, #3620): the walk scales a bolus by `at_dose[k].f`.
    let map = model.active_dose_attr_map();
    let at_dose: Vec<_> = doses
        .iter()
        .zip(&subject.doses)
        .map(|(&s, d)| {
            let p = &snaps[s].1;
            PkDual { f: map.f_slot(d.cmt_raw()).map_or(T::from_f64(1.0), |sl| p[sl]), ..dual(p) }
        })
        .collect();
    let at_obs: Vec<_> = obs.iter().map(|&s| dual(&snaps[s].1)).collect();
    let at_pk_only: Vec<_> = pk_only.iter().map(|&s| dual(&snaps[s].1)).collect();
    let slot_dual =
        |k: usize, slot: usize| snaps[doses[k]].1.get(slot).copied().unwrap_or(T::from_f64(0.0));
    let obs_params = |j: usize| -> [T; crate::types::MAX_PK_PARAMS] {
        let p = &snaps[obs[j]].1;
        std::array::from_fn(|s| p.get(s).copied().unwrap_or(T::from_f64(0.0)))
    };
    let mut preds = pv::closed_form_event_predictions(
        model,
        subject,
        &dose_pk,
        &at_dose,
        &at_obs,
        &at_pk_only,
        &slot_dual,
    )?;
    // Analytic `init(...)` impulses before scaling, each at its lay-down record's inputs (the
    // first record's `t = 0` snapshot or the reset row's, #3304): the amount with BSV η only
    // under IOV (κ = 0, as `predict_iov`), the decay at the same inputs, under IOV with each
    // observation's occasion κ.
    if !model.analytical_init.is_empty() {
        let t_first = crate::ode::predictions::subject_integration_start(subject);
        let amount = |row: Option<usize>| {
            let (cov, time) = pv::init_origin_inputs(subject, t_first, row);
            Some(at(u32::MAX, cov, time).1)
        };
        // Once per (origin, occasion): observations sharing both share one recording.
        let memo: std::cell::RefCell<std::collections::HashMap<(Option<usize>, u32), Vec<T>>> =
            Default::default();
        let decay = |row: Option<usize>, j: usize| {
            let occ = crate::pk::obs_row_occasion(subject, j).unwrap_or(u32::MAX);
            let mut memo = memo.borrow_mut();
            let p = memo.entry((row, occ)).or_insert_with(|| {
                let (cov, time) = pv::init_origin_inputs(subject, t_first, row);
                at(occ, cov, time).1
            });
            Some(p.clone())
        };
        let decay: Option<&dyn Fn(Option<usize>, usize) -> Option<Vec<T>>> = iov.then_some(&decay);
        pv::add_closed_form_init_g(model, subject, th, &et[..n_eta], &amount, decay, &mut preds)?;
    }
    // The Form C readout, after the init impulses (production's order): at each observation's
    // own parameters, beside the depot amount at the occasion's subject-static `t = 0` snapshot
    // where it reads one.
    if let Some(ar) = model.analytic_readout.as_ref() {
        let depot: Option<Vec<T>> = if ar.references_depot() {
            let mut by_group: std::collections::HashMap<Option<usize>, Vec<T>> =
                std::collections::HashMap::new();
            let mut v = Vec::with_capacity(n_obs);
            for j in 0..n_obs {
                let occ = subject.occasions.get(j).copied().unwrap_or(u32::MAX);
                let all = by_group.entry(group(occ)).or_insert_with(|| {
                    let (pk0, full) = at(occ, &subject.covariates, 0.0);
                    pv::closed_form_depot_amounts_g(subject, &pk0, &|slot, value| {
                        full.get(slot).copied().unwrap_or(T::from_f64(value))
                    })
                });
                v.push(all[j]);
            }
            Some(v)
        } else {
            None
        };
        preds = pv::apply_closed_form_readout_g(
            model,
            subject,
            preds,
            depot.as_deref(),
            &|j| std::borrow::Cow::Owned(obs_params(j)),
            readout_leaves(model, th, et),
        )?;
    }
    // Scaling then LTBS, each observation at its own record's parameters (its occasion's
    // `[η, κ_g]` under IOV): production's per-observation `obs_scale_divisors` (#3248).
    // An unlabelled observation reads κ = 0, as in `predict_iov` (`obs_row_occasion`, #3271).
    let key = |j: usize| obs[j];
    let slot = |j: usize, sl: usize| snaps[obs[j]].1.get(sl).copied().unwrap_or(T::from_f64(0.0));
    closed_form_finish(model, subject, theta, eta, th, et, prog, Some((&key, &slot)), preds)
}

/// Compartment-free engine (`$PRED`-equivalent): the readout program over the
/// individual parameters, per observation, with production's cadence
/// (`pk::apply_analytic_readout`): one subject-static snapshot unless a covariate or the
/// `TIME` built-in moves the parameters between rows, each row at its occasion's
/// `[η, κ_g]` under IOV, both clocks the TIME as written, then the output transform.
pub fn record_algebraic<T: VmNum>(
    model: &CompiledModel, subject: &Subject,
    lay: Option<&crate::stats::stacked_layout::StackedLayout>, theta: &[f64], eta: &[f64],
    th: &ThetaLeaves<'_, T>, et: &[T],
) -> Option<Vec<T>> {
    let readout = model.analytic_readout.as_ref()?;
    let prog = model
        .indiv_param_partials
        .indiv_param_program
        .as_ref()
        .filter(|p| p.n_eta_axis() == model.n_eta + model.n_kappa)?;
    let iov = model.n_kappa > 0;
    let layout = if iov { Some(lay?) } else { None };
    let uses_time = crate::parser::model_parser::compiled_model_uses_time_builtin(model);
    let per_obs = iov || subject.has_tv_covariates() || uses_time;
    let n_eta = model.n_eta;
    let at = |j: Option<usize>| -> Option<Vec<T>> {
        let (cov, time) = match j {
            Some(j) => (subject.obs_cov(j), subject.param_time_obs(j)),
            None => (&subject.covariates, 0.0),
        };
        // The row's `[η, κ_g]` (κ = 0 for an unlabelled row): values and tape inputs.
        let (v, d): (Vec<f64>, Vec<T>) = match (layout, j) {
            (Some(l), Some(j)) => {
                let g = match subject.occasions.get(j) {
                    Some(&occ) => Some(l.group_of(occ)?),
                    None => None,
                };
                let mut d: Vec<T> = et[..n_eta].to_vec();
                match g {
                    Some(g) => d.extend_from_slice(&et[l.kappa_range(g)]),
                    None => d.extend(std::iter::repeat_n(T::from_f64(0.0), model.n_kappa)),
                }
                (g.map_or_else(|| l.combined_pk_only(eta), |g| l.combined_effect(eta, g)), d)
            }
            _ => (eta.to_vec(), et.to_vec()),
        };
        let _time_guard = crate::parser::model_parser::ModelTimeGuard::enter_if(uses_time, time);
        let pk = (model.pk_param_fn)(theta, &v, cov, time);
        let by_slot = taped_params(model, prog, pk.values.len(), th, &d, cov);
        Some(by_slot.iter().zip(&pk.values).map(|(d, &v)| d.unwrap_or(T::from_f64(v))).collect())
    };
    let shared = if per_obs { None } else { Some(at(None)?) };
    let (mut vars, mut stack) = (Vec::new(), Vec::new());
    (0..subject.obs_times.len())
        .map(|j| {
            let owned;
            let params: &[T] = match &shared {
                Some(p) => p,
                None => {
                    owned = at(Some(j))?;
                    &owned
                }
            };
            let _guard =
                crate::parser::model_parser::ModelTimeGuard::enter(subject.readout_time(j));
            // The uniform program, or the observation's CMT's (none: a `NaN` prediction).
            let y = match crate::sens::provider::readout_program_at(readout, subject, j)? {
                Some(prog_out) => prog_out.eval_output_g::<T>(
                    &[],
                    params,
                    th.theta,
                    &et[..n_eta],
                    subject.obs_cov(j),
                    &mut vars,
                    &mut stack,
                ),
                None => T::from_f64(f64::NAN),
            };
            Some(crate::sens::ode_provider::apply_output_transform(model, y))
        })
        .collect()
}

/// The predictions at `η` over the tape (either engine), from the shared leaves.
///
/// `lay` is the subject's layout under IOV
/// ([`StackedLayout::sens_of`](crate::stats::stacked_layout::StackedLayout::sens_of)): the
/// caller's, so an EBE search builds it once rather than once per recording (#2037), or
/// built here when the caller has none.
pub fn record<T: VmNum>(
    model: &CompiledModel, subject: &Subject,
    lay: Option<&crate::stats::stacked_layout::StackedLayout>, theta: &[f64], eta: &[f64],
    th: &ThetaLeaves<'_, T>, et: &[T],
) -> Option<Vec<T>> {
    let built;
    let lay = match lay {
        None if model.n_kappa > 0 => {
            built = crate::stats::stacked_layout::StackedLayout::sens_of_cached(model, subject)?;
            Some(&*built)
        }
        lay => lay,
    };
    if let Some((eta, et)) = expand_nested(model, lay, eta, et)? {
        return record_cells(model, subject, lay, theta, &eta, th, &et);
    }
    record_cells(model, subject, lay, theta, eta, th, et)
}

/// [`record`] on inputs laid out per cell: the engine dispatch.
pub fn record_cells<T: VmNum>(
    model: &CompiledModel, subject: &Subject,
    lay: Option<&crate::stats::stacked_layout::StackedLayout>, theta: &[f64], eta: &[f64],
    th: &ThetaLeaves<'_, T>, et: &[T],
) -> Option<Vec<T>> {
    if model.is_algebraic() {
        return record_algebraic(model, subject, lay, theta, eta, th, et);
    }
    // An SDE subject's variance rows: the filter, not the predictions.
    if let (true, Some(sigma)) = (model.is_sde(), th.sigma) {
        return record_sde_rows(model, subject, theta, eta, th, et, sigma);
    }
    match (model.ode_spec.is_some(), model.n_kappa > 0) {
        (true, true) => record_ode_iov(model, subject, lay?, theta, eta, th, et),
        (true, false) => record_ode(model, subject, theta, eta, th, et),
        (false, true) => record_analytic_events(model, subject, lay, theta, eta, th, et),
        // Production's own route: the event walk for TV covariates / `TIME` / oral
        // infusion, the `t = 0` static superposition otherwise.
        (false, false) if crate::sens::provider::closed_form_walks(model, subject) => {
            record_analytic_events(model, subject, None, theta, eta, th, et)
        }
        (false, false) => record_analytic(model, subject, theta, eta, th, et),
    }
}

/// The subject objective `F` and the inner gradient `∇_η l` its EBE zeroes: FOCEI's
/// conditional pair, or FOCE's Sheiner–Beal marginal with the frozen-variance `l`
/// (`EbeVariance::Population`, `fpop = f(η = 0)`).
#[allow(clippy::too_many_arguments)]
pub fn objective<T: crate::sens::num::PkNum>(
    ctx: &LikCtx, interaction: bool, f: &[T], g: &[Vec<T>], eta: &[T], fpop: Option<&[T]>,
    p: &ParT<T>,
) -> Option<(T, Vec<T>)> {
    if interaction {
        focei_f_grad(ctx, f, g, eta, p)
    } else if !ctx.densities.is_empty() {
        // FOCE under a density (#1716): the conditional form, and the EBE's inner gradient
        // under FOCE's frozen variance where it has one (as `objective_ng`).
        let (fv, lg) = crate::sens::focei_kernel::foce_f_grad_density(ctx, f, g, eta, p)?;
        match fpop {
            Some(_) => Some((fv, inner_grad(ctx, f, g, eta, p, fpop)?)),
            None => Some((fv, lg)),
        }
    } else {
        Some((foce_f(ctx, f, g, eta, fpop, p)?, inner_grad(ctx, f, g, eta, p, fpop)?))
    }
}

/// [`objective`] of a subject carrying non-Gaussian records: `F` is production's one form
/// for both interaction settings (`focei_f_grad_ng`: conditional variance, `½·c̃ᵀc̃` under
/// FOCEI only, the term folded in); `∇_η l` is the inner objective's the EBE is stationary
/// for — under FOCE the frozen-variance one at `fpop` (#1722) — plus `∇q`.
#[cfg(feature = "survival")]
pub(super) fn objective_ng<T: crate::sens::num::PkNum>(
    ctx: &LikCtx, interaction: bool, f: &[T], g: &[Vec<T>], eta: &[T], fpop: Option<&[T]>,
    ng: &crate::sens::focei_kernel::NonGauss<T>, p: &ParT<T>,
) -> Option<(T, Vec<T>)> {
    let (fv, lg) = ng_f_grad(ctx, f, g, eta, p, ng, interaction)?;
    match fpop {
        Some(f0) if !interaction => {
            let mut frozen = inner_grad(ctx, f, g, eta, p, Some(f0))?;
            for k in 0..ng.g.len() {
                frozen[k] = frozen[k] + ng.g[k];
            }
            Some((fv, frozen))
        }
        _ => Some((fv, lg)),
    }
}

/// Without the `survival` feature there are no non-Gaussian records, so no term: a stub, so a
/// default build compiles none of the term's objective for any width.
#[cfg(not(feature = "survival"))]
#[allow(clippy::too_many_arguments)]
pub(super) fn objective_ng<T: crate::sens::num::PkNum>(
    _: &LikCtx, _: bool, _: &[T], _: &[Vec<T>], _: &[T], _: Option<&[T]>,
    _: &crate::sens::focei_kernel::NonGauss<T>, _: &ParT<T>,
) -> Option<(T, Vec<T>)> {
    None
}

/// `focei_f_grad_ng` — production's objective with a non-Gaussian term — under `survival`, a
/// stub (no term exists) without it.
#[cfg(feature = "survival")]
pub fn ng_f_grad<T: crate::sens::num::PkNum>(
    ctx: &LikCtx, f: &[T], g: &[Vec<T>], eta: &[T], p: &ParT<T>,
    ng: &crate::sens::focei_kernel::NonGauss<T>, interaction: bool,
) -> Option<(T, Vec<T>)> {
    crate::sens::focei_kernel::focei_f_grad_ng(ctx, f, g, eta, p, ng, interaction)
}

#[cfg(not(feature = "survival"))]
pub fn ng_f_grad<T: crate::sens::num::PkNum>(
    _: &LikCtx, _: &[T], _: &[Vec<T>], _: &[T], _: &ParT<T>,
    _: &crate::sens::focei_kernel::NonGauss<T>, _: bool,
) -> Option<(T, Vec<T>)> {
    None
}

/// The canonical recording at `eta` (any engine the adjoint serves): per observation the
/// prediction, its η-gradient and its packed η-Hessian, or `None` outside the recorders'
/// scope. Shared by [`exact_inner_hessian`] and the AGQ/Laplace anchor.
pub fn canonical_jets(
    model: &CompiledModel, subject: &Subject,
    lay: Option<&crate::stats::stacked_layout::StackedLayout>, theta: &[f64],
    sigma: Option<&[f64]>, eta: &[f64],
) -> Option<PredLanes<Vec<f64>>> {
    // An SDE subject's kernel rows are the filter's: its predictions, then its variances
    // (`record_sde_rows`, #1285).
    let (_, du, _) = plan_forward_in(
        model,
        subject,
        lay,
        theta,
        sde_sigma(model, sigma)?,
        eta,
        terms::layout2(eta.len()),
    )?;
    Some(PredLanes::new(du, eta.len(), true))
}

/// [`canonical_jets`] at first order (`(f, ∂f/∂η)`), the inner loop's per-step recording: the
/// plan's forward at the first-order layout.
pub fn canonical_jets1(
    model: &CompiledModel, subject: &Subject,
    lay: Option<&crate::stats::stacked_layout::StackedLayout>, theta: &[f64],
    sigma: Option<&[f64]>, eta: &[f64],
) -> Option<PredLanes<Vec<f64>>> {
    let sigma = sde_sigma(model, sigma)?;
    let n_out = subject.observations.len() * if sigma.is_some() { 2 } else { 1 };
    let ts: Vec<f64> = theta.iter().chain(sigma.into_iter().flatten()).copied().collect();
    with_plan_in(model, subject, lay, theta, sigma, eta, &mut |plan| {
        kjit_run(plan, &ts, eta, n_out)
    })
}

/// The σ an SDE subject's filter rows are recorded over: σ, then each `block_sigma` ρ in the
/// order of the model's correlations, at the values of `pairs` (live under FOCE, #847).
pub fn filter_sigma<'a>(sigma: &'a [f64], pairs: &[ResidualCorrelation]) -> Cow<'a, [f64]> {
    if pairs.is_empty() {
        sigma.into()
    } else {
        sigma.iter().copied().chain(pairs.iter().map(|c| c.rho)).collect::<Vec<_>>().into()
    }
}

/// The σ an SDE subject's plan reads (its rows are the filter's, `record_sde_rows`), `None`
/// for any other model; `None` outright (no plan) for an SDE subject recorded without the
/// model's σ, whose predictions are not the ODE's (#1285).
fn sde_sigma<'a>(model: &CompiledModel, sigma: Option<&'a [f64]>) -> Option<Option<&'a [f64]>> {
    match (model.is_sde(), sigma) {
        (true, Some(s))
            if s.len()
                == model.default_params.sigma.values.len() + model.residual_correlations.len() =>
        {
            Some(Some(s))
        }
        (true, _) => None,
        (false, _) => Some(None),
    }
}

/// The subject's predictions at `eta` (the stacked `[η, κ]` under IOV) into `out`, from the
/// compiled plan's value-only forward ([`kj_fwd::Plan::run_values`]) instead of the native
/// predictor; `false` leaves the native predictor to answer. Served only where the plan is
/// exact (`is_exact`): a closed form, or an `[odes]` model on the exact linear
/// path. Both are one implementation with the native walk (the same generic kernels over `f64`
/// and over the recording type, host analyses shared), so the values are bit-equal to it (pinned
/// by `plan_values_are_bit_equal_to_the_native_predictor` and
/// `linear_ode_plan_values_are_bit_equal_to_the_native_predictor`). A nonlinear ODE drives a
/// solver loop, so its plan is not exact and declines; so do a closed form rerouted to
/// its ODE twin, an SDE and a FREM model, and a recording that is open.
pub fn plan_values(
    model: &CompiledModel, subject: &Subject,
    layout: Option<&crate::stats::stacked_layout::StackedLayout>, theta: &[f64], eta: &[f64],
    out: &mut Vec<f64>,
) -> bool {
    if subject.observations.is_empty()
        || model.is_sde()
        || model.frem_config.is_some()
        || kj_fwd::recording_open()
    {
        return false;
    }
    let Some((eff, _, eta_p, lay)) = resolve(model, subject, theta, eta, layout) else {
        return false;
    };
    // A closed form rerouted to its ODE twin is a different formula from the native walk's.
    if eff.ode_spec.is_some() && model.ode_spec.is_none() {
        crate::scratch::give(eta_p);
        return false;
    }
    let n_obs = subject.observations.len();
    out.clear();
    out.resize(n_obs, 0.0);
    // A point no plan serves is the native predictor's (the same values): recording it would
    // cost a full recording for one objective value.
    let served =
        with_plan_in_or(eff, subject, lay.as_deref(), theta, None, &eta_p, false, &mut |plan| {
            if plan.n_out() != n_obs {
                return None;
            }
            // Declined, not unserved: the plan is fine for the gradient, and must not be marked bad.
            if !plan.is_exact() {
                return Some(false);
            }
            plan.run_values(theta, &eta_p, out).then_some(true)
        });
    crate::scratch::give(eta_p);
    served == Some(true)
}

/// An SDE subject's variance-row plan's `kj::SubjectKey` kind (kernels are 8, the covariance
/// step's reduced basis 9).
pub const SDE_P_KIND: u8 = 10;

/// A subject's compiled plan (#2786).
pub type PlanArc = std::sync::Arc<crate::parser::model_parser::rhs_regcode::kernel_jit::Plan>;

/// The first of the subject's plans for `eta.len()` random effects that `serves` — the caller
/// runs the plan at its own layout and returns `None` where the plan's guard does not hold
/// there — recording a variant at `(theta, eta)` when no cached one does (#2786). `None`
/// where the subject has no prediction rows or cannot be recorded.
pub fn with_plan<R>(
    model: &CompiledModel, subject: &Subject,
    lay: Option<&crate::stats::stacked_layout::StackedLayout>, theta: &[f64], eta: &[f64],
    serves: &mut dyn FnMut(&PlanArc) -> Option<R>,
) -> Option<R> {
    with_plan_in(model, subject, lay, theta, None, eta, serves)
}

/// [`with_plan`] for an SDE subject's variance rows when `sigma` is given: a plan of its own
/// kind whose parameter slots are θ then σ (the Kalman `R` reads σ), its outputs the EKF's
/// `p_obs_j` ([`record_sde_rows`]).
pub fn with_plan_in<R>(
    model: &CompiledModel, subject: &Subject,
    lay: Option<&crate::stats::stacked_layout::StackedLayout>, theta: &[f64],
    sigma: Option<&[f64]>, eta: &[f64], serves: &mut dyn FnMut(&PlanArc) -> Option<R>,
) -> Option<R> {
    with_plan_in_or(model, subject, lay, theta, sigma, eta, true, serves)
}

/// [`with_plan_in`]; `record_miss = false` records only a subject that has no plan yet, and
/// answers `None` where its plans do not serve the point (`plan_or_record`).
#[allow(clippy::too_many_arguments)]
pub fn with_plan_in_or<R>(
    model: &CompiledModel, subject: &Subject,
    lay: Option<&crate::stats::stacked_layout::StackedLayout>, theta: &[f64],
    sigma: Option<&[f64]>, eta: &[f64], record_miss: bool,
    serves: &mut dyn FnMut(&PlanArc) -> Option<R>,
) -> Option<R> {
    use crate::parser::model_parser::rhs_regcode::kernel_jit as kj;
    // An endpoint-only subject has no prediction rows to record (its terms have their own
    // plans, `terms::term_plans`).
    if subject.observations.is_empty() {
        return None;
    }
    let (n, n_obs) = (eta.len(), subject.observations.len());
    let n_in = theta.len() + sigma.map_or(0, <[f64]>::len);
    // An SDE plan's outputs are the filter's `n` predictions then its `n` variances, and it
    // bakes in the observed values the filter conditions on (#1285).
    let n_out = if sigma.is_some() { 2 * n_obs } else { n_obs };
    let fits = |p: &PlanArc| p.n_out() == n_out && p.n_eta() == n && p.n_theta() == n_in;
    let hot_key = kj::HotKey::new(model, subject, n, n_in, u8::from(sigma.is_some()));
    let build = || {
        let key = kj::SubjectKey::new(model, subject, n, n_in).with_layout(lay);
        if sigma.is_some() {
            key.with_kind(SDE_P_KIND).with_observed(subject)
        } else {
            key
        }
    };
    plan_or_record(
        model,
        subject,
        lay,
        Some(hot_key),
        &build,
        &fits,
        &|key| kjit_record(model, subject, lay, theta, eta, None, sigma, key),
        record_miss,
        serves,
    )
}

/// The subject's plan under the key `build` makes that `serves`, else a variant recorded at
/// `(theta, eta)` (the one lookup and record path of every plan kind): `None` where the subject
/// is bad or the plan declines. A variant joins the cache once it serves, so a trial point where
/// it cannot (a recording whose predictions overflow) never evicts a good one. With a `hot` key
/// the variants this thread last found for the subject are tried before the key's fingerprints
/// and registry reads are paid for (`build` runs only on a hot miss, or to record); when they do
/// not serve, the plans are not tried a second time through the lookup. With `record_miss`
/// false a subject whose plans do not serve the point is answered `None`, not recorded again:
/// a caller with another way to the answer (the value pass's native predictor,
/// [`plan_values`]) does not pay a recording for a point whose structure — an infusion end
/// that moved with η across an observation — no plan has.
#[allow(clippy::too_many_arguments)]
pub(super) fn plan_or_record<R>(
    model: &CompiledModel, subject: &Subject,
    lay: Option<&crate::stats::stacked_layout::StackedLayout>,
    hot: Option<crate::parser::model_parser::rhs_regcode::kernel_jit::HotKey>,
    build: &dyn Fn() -> crate::parser::model_parser::rhs_regcode::kernel_jit::SubjectKey,
    fits: &dyn Fn(&PlanArc) -> bool,
    record: &dyn Fn(
        &crate::parser::model_parser::rhs_regcode::kernel_jit::SubjectKey,
    ) -> Option<(PlanArc, bool)>,
    record_miss: bool, serves: &mut dyn FnMut(&PlanArc) -> Option<R>,
) -> Option<R> {
    use crate::parser::model_parser::rhs_regcode::kernel_jit as kj;
    use std::sync::atomic::Ordering::Relaxed;
    let stamp = kj::hot_stamp();
    let hot_found = hot.as_ref().and_then(|k| kj::hot_get(k, stamp, lay));
    let mut key_cell: Option<kj::SubjectKey> = None;
    let found = match hot_found {
        Some(ks) => Some(ks),
        None => {
            let key = key_cell.insert(build());
            match kj::lookup(key) {
                kj::Lookup::Bad => return None,
                kj::Lookup::Found(ks) => {
                    if let Some(hk) = hot {
                        kj::hot_put(hk, stamp, model, subject, key, &ks);
                    }
                    Some(ks)
                }
                kj::Lookup::Missing => {
                    if let Some(why) = kj::model_bad(key) {
                        kj::mark_bad(key, &why);
                        return None;
                    }
                    None
                }
            }
        }
    };
    if let Some(ks) = found {
        for (i, plan) in ks.order().filter(|(_, p)| fits(p)) {
            if let Some(r) = serves(plan) {
                ks.hit(i);
                return Some(r);
            }
        }
        kj::STATS.guard_fail.fetch_add(1, Relaxed);
        if !record_miss {
            return None;
        }
    }
    let key = key_cell.unwrap_or_else(build);
    let (plan, sane) = record(&key)?;
    let r = serves(&plan);
    if r.is_some() {
        kj::add(&key, plan);
    } else if sane {
        // A recording that does not serve at its own point never will: recording again on
        // every call would only repeat it. (At a point whose predictions are not finite the
        // guard has no finite values to hold at: that call is declined, not the subject.)
        kj::mark_bad(&key, "the plan does not serve at its own recording point");
    }
    r
}

/// [`with_plan`] for the covariance step's reduced basis (`hessian::NnReduction`): the
/// predictions recorded with the networks' raw outputs `nn_z` as parameter slots after θ, so
/// they are inputs a direction can move — with `sigma`, an SDE subject's variance rows
/// ([`with_plan_in`]), σ's slots after the outputs'. Keyed apart from the subject's plain plans.
pub fn with_plan_nn<R>(
    model: &CompiledModel, subject: &Subject, theta: &[f64], eta: &[f64], nn_z: &[Vec<f64>],
    sigma: Option<&[f64]>, serves: &mut dyn FnMut(&PlanArc) -> Option<R>,
) -> Option<R> {
    use crate::parser::model_parser::rhs_regcode::kernel_jit as kj;
    if subject.observations.is_empty() {
        return None;
    }
    let n_in =
        theta.len() + nn_z.iter().map(Vec::len).sum::<usize>() + sigma.map_or(0, <[f64]>::len);
    let shape = kernel::variant_of(&(
        nn_z.iter().map(Vec::len).collect::<Vec<_>>(),
        sigma.map(<[f64]>::len),
    ));
    let build = || {
        kj::SubjectKey::new(model, subject, eta.len(), n_in)
            .with_kind(9)
            .with_variant(shape.clone())
    };
    let fits = |p: &PlanArc| p.n_eta() == eta.len() && p.n_theta() == n_in;
    // No hot entry: its key does not carry the networks' shape variant.
    plan_or_record(
        model,
        subject,
        None,
        None,
        &build,
        &fits,
        &|key| kjit_record(model, subject, None, theta, eta, Some(nn_z), sigma, key),
        true,
        serves,
    )
}

/// [`with_plan`] with `serves` also told the plan's width, `eta.len()`.
pub(super) fn with_plan_width<R>(
    model: &CompiledModel, subject: &Subject,
    lay: Option<&crate::stats::stacked_layout::StackedLayout>, theta: &[f64], eta: &[f64],
    serves: &mut dyn FnMut(usize, &PlanArc) -> Option<R>,
) -> Option<R> {
    let n = eta.len();
    with_plan(model, subject, lay, theta, eta, &mut |p| serves(n, p))
}

/// Record the subject on the recording type at `(theta, eta)` and plan it (#2786): the
/// variant is the caller's to add to `key`'s once it serves. `None` — and the subject (or, for a reason of the model's, the
/// model) marked so no caller tries again — where the recording fails.
#[allow(clippy::too_many_arguments)]
pub fn kjit_record(
    model: &CompiledModel, subject: &Subject,
    lay: Option<&crate::stats::stacked_layout::StackedLayout>, theta: &[f64], eta: &[f64],
    nn_z: Option<&[Vec<f64>]>, sigma: Option<&[f64]>,
    key: &crate::parser::model_parser::rhs_regcode::kernel_jit::SubjectKey,
) -> Option<(PlanArc, bool)> {
    use crate::parser::model_parser::rhs_regcode::kernel_jit as kj;
    use std::sync::atomic::Ordering::Relaxed;
    // An SDE subject's outputs are its filter's predictions then its variances.
    let n_out = subject.observations.len() * if sigma.is_some() { 2 } else { 1 };
    let t = std::time::Instant::now();
    // The parameter slots: θ, then the reduced basis's network outputs and an SDE subject's σ.
    let slot = theta.len()
        + nn_z.map_or(0, |z| z.iter().map(Vec::len).sum())
        + sigma.map_or(0, <[f64]>::len);
    // Whether the predictions the recording computed are all finite: they are what the value
    // path scores at this point, and a non-finite one is the repel sentinel's.
    let sane = std::cell::Cell::new(true);
    let rec = kj::recorded(&key.family(), || {
        let mut slot = theta.len();
        kj::hold(key);
        let th: Vec<kj::Tr> = theta.iter().enumerate().map(|(j, &v)| kj::Tr::theta(j, v)).collect();
        let et: Vec<kj::Tr> = eta.iter().enumerate().map(|(k, &v)| kj::Tr::eta(k, v)).collect();
        // The reduced basis's network outputs, parameter slots after θ: the networks stand aside.
        let z: Option<Vec<Vec<kj::Tr>>> = nn_z.map(|z| {
            z.iter()
                .map(|net| {
                    net.iter()
                        .map(|&v| {
                            slot += 1;
                            kj::Tr::theta(slot - 1, v)
                        })
                        .collect()
                })
                .collect()
        });
        // An SDE subject's σ, parameter slots after θ.
        let sg: Option<Vec<kj::Tr>> = sigma.map(|s| {
            s.iter()
                .map(|&v| {
                    slot += 1;
                    kj::Tr::theta(slot - 1, v)
                })
                .collect()
        });
        record(
            model,
            subject,
            lay,
            theta,
            eta,
            &ThetaLeaves::with_nn(&th, z.as_deref()).with_sigma(sg.as_deref()),
            &et,
        )
        .filter(|p| p.len() == n_out)
        .map(|p| {
            sane.set(p.iter().all(|x| x.recorded().is_finite()));
            p.iter().map(|x| x.reg()).collect()
        })
    });
    kj::STATS.record_us.fetch_add(t.elapsed().as_micros() as usize, Relaxed);
    let rec = match rec {
        Ok(r) => r,
        Err((why, scope)) => {
            if kj::debug() {
                eprintln!("kjit: subject not recorded: {why}");
            }
            // A failure at a point the value path cannot predict (non-finite values) or whose
            // record-time run failed on this point's values is that point's, not the subject's:
            // declined, not condemned ([`kj::settle_failure`]).
            kj::settle_failure(key, &why, scope);
            return None;
        }
    };
    // A trial point the value path cannot score (an overflowed or `NaN` output: the repel
    // sentinel) says nothing about the plan, whichever way it serves there.
    let sane = sane.get() && rec.finite();
    if kj::debug() {
        rec.replay_check();
    }
    let layout = terms::layout1(eta.len());
    let Some(plan) = rec.plan(layout, eta.len(), slot).map(std::sync::Arc::new) else {
        kj::mark_bad(key, "the recording could not be planned");
        return None;
    };
    Some((plan, sane))
}

/// The subject's plan whose guard holds at `(theta, eta)` ([`with_plan`]) and its forward at
/// `layout` (η seeded one-hot, θ values): the observations' lanes and the forward, kept for
/// the plan's reverse passes.
pub fn plan_forward(
    model: &CompiledModel, subject: &Subject,
    lay: Option<&crate::stats::stacked_layout::StackedLayout>, theta: &[f64], eta: &[f64],
    layout: crate::sens::num::vm::Layout,
) -> Option<(PlanArc, Vec<f64>, kj_fwd::Fwd)> {
    plan_forward_in(model, subject, lay, theta, None, eta, layout)
}

/// [`plan_forward`] of an SDE subject's filter rows — its predictions, then its variances
/// (`record_sde_rows`) — when `sigma` is given ([`with_plan_in`]): σ's slots carry values
/// only, their adjoints in the reverse's `p_bar` after θ's.
pub fn plan_forward_in(
    model: &CompiledModel, subject: &Subject,
    lay: Option<&crate::stats::stacked_layout::StackedLayout>, theta: &[f64],
    sigma: Option<&[f64]>, eta: &[f64], layout: crate::sens::num::vm::Layout,
) -> Option<(PlanArc, Vec<f64>, kj_fwd::Fwd)> {
    plan_forward_as(model, subject, lay, theta, sigma, eta, layout, false)
}

/// [`plan_forward_in`]; `pairs`: at the first-order layout, kept for the predictions' curvature
/// ([`kj_fwd::Plan::curvature_of`]).
#[allow(clippy::too_many_arguments)]
fn plan_forward_as(
    model: &CompiledModel, subject: &Subject,
    lay: Option<&crate::stats::stacked_layout::StackedLayout>, theta: &[f64],
    sigma: Option<&[f64]>, eta: &[f64], layout: crate::sens::num::vm::Layout, pairs: bool,
) -> Option<(PlanArc, Vec<f64>, kj_fwd::Fwd)> {
    let (n, n_obs) = (eta.len(), subject.observations.len());
    let n_out = if sigma.is_some() { 2 * n_obs } else { n_obs };
    let l = layout.lanes();
    let mut u = kj_fwd::Buf::new(n * l);
    for k in 0..n {
        u[k * l] = eta[k];
        if layout.n > 0 {
            u[k * l + 1 + k] = 1.0;
        }
    }
    let mut p = kj_fwd::Buf::new((theta.len() + sigma.map_or(0, <[f64]>::len)) * l);
    for (j, &v) in theta.iter().chain(sigma.unwrap_or(&[])).enumerate() {
        p[j * l] = v;
    }
    let owner = subject as *const Subject as usize;
    with_plan_in(model, subject, lay, theta, sigma, eta, &mut |plan| {
        // The forward the subject's inner solve ended on, at exactly this point: adopted, not
        // computed again ([`keep_forward`]). Only the plain predictions' plan.
        if sigma.is_none() {
            if let Some(fwd) = plan.adopt(owner, layout, theta, eta) {
                let mut du = vec![0.0; n_obs * l];
                for i in 0..n_obs {
                    du[i * l..(i + 1) * l].copy_from_slice(plan.kept_out(&fwd, i));
                }
                if !plan.kept_guard(&fwd) {
                    return None;
                }
                return Some((plan.clone(), du, fwd));
            }
        }
        serve_forward_as(plan, layout, &u, &p, n_out, pairs)
    })
}

/// `plan`'s forward at `layout` over the inputs `u` (η) and `p` (θ, σ): its observation lanes
/// and the kept forward, `None` where its guard does not hold at them.
pub fn serve_forward(
    plan: &PlanArc, layout: crate::sens::num::vm::Layout, u: &[f64], p: &[f64], n_obs: usize,
) -> Option<(PlanArc, Vec<f64>, kj_fwd::Fwd)> {
    serve_forward_as(plan, layout, u, p, n_obs, false)
}

fn serve_forward_as(
    plan: &PlanArc, layout: crate::sens::num::vm::Layout, u: &[f64], p: &[f64], n_obs: usize,
    pairs: bool,
) -> Option<(PlanArc, Vec<f64>, kj_fwd::Fwd)> {
    let l = layout.lanes();
    let mut du = vec![0.0; (n_obs + 1) * l];
    let fwd = match pairs {
        true => plan.forward_pairs(u, p, &mut du)?,
        false => plan.forward_layout(layout, u, p, &mut du)?,
    };
    if du[n_obs * l] != 1.0 {
        return None;
    }
    du.truncate(n_obs * l);
    Some((plan.clone(), du, fwd))
}

/// [`plan_forward`] at the values-only layout, trying `first` (a plan that served this
/// subject at its mode) before the registry: a quadrature node is the same subject at another
/// η, so its guard usually holds and the lookup is skipped; where it does not, the lookup
/// serves as before.
pub(super) fn plan_forward_f64(
    first: Option<&PlanArc>, model: &CompiledModel, subject: &Subject,
    lay: Option<&crate::stats::stacked_layout::StackedLayout>, theta: &[f64], eta: &[f64],
) -> Option<(PlanArc, Vec<f64>, kj_fwd::Fwd)> {
    let layout = crate::sens::num::vm::Layout::F64;
    if let Some(plan) = first.filter(|p| {
        p.n_out() == subject.observations.len()
            && p.n_eta() == eta.len()
            && p.n_theta() == theta.len()
    }) {
        let mut u = kj_fwd::Buf::new(eta.len());
        u.copy_from_slice(eta);
        let mut p = kj_fwd::Buf::new(theta.len());
        p.copy_from_slice(theta);
        if let Some(r) = serve_forward(plan, layout, &u, &p, subject.observations.len()) {
            return Some(r);
        }
    }
    plan_forward(model, subject, lay, theta, eta, layout)
}

/// Keep, for the outer gradient, the forward the subject's inner solve last took at `eta`
/// ([`kj_fwd::keep_last_run`]): [`plan_forward`] adopts it at the same `(θ, η̂)` instead of
/// running the plan again.
pub fn keep_forward(model: &CompiledModel, subject: &Subject, theta: &[f64], eta: &[f64]) {
    kj_fwd::keep_last_run(subject as *const Subject as usize, model.plan_id.get(), theta, eta);
}

/// The observations' lanes of a plan's forward over `n` random effects: per observation the
/// value, the η-gradient and (second order) the packed η-Hessian, `l` lanes each.
pub struct PredLanes<D> {
    pub du: D,
    n: usize,
    l: usize,
}

impl<D: AsRef<[f64]>> PredLanes<D> {
    pub fn new(du: D, n: usize, second: bool) -> Self {
        let l = 1 + n + if second { n * (n + 1) / 2 } else { 0 };
        PredLanes { du, n, l }
    }
    pub fn rows(&self) -> usize {
        self.du.as_ref().len() / self.l
    }
    fn lanes(&self, j: usize) -> &[f64] {
        &self.du.as_ref()[j * self.l..(j + 1) * self.l]
    }
    pub fn v(&self, j: usize) -> f64 {
        self.lanes(j)[0]
    }
    /// Observation `j`'s η-gradient.
    fn row_g(&self, j: usize) -> &[f64] {
        &self.lanes(j)[1..1 + self.n]
    }
    fn g(&self, j: usize, k: usize) -> f64 {
        self.lanes(j)[1 + k]
    }
    /// Observation `j`'s packed η-Hessian.
    pub fn row_q(&self, j: usize) -> &[f64] {
        &self.lanes(j)[1 + self.n..]
    }
    fn q(&self, j: usize, t: usize) -> f64 {
        self.row_q(j)[t]
    }
    /// The predictions and their η-gradients, as the likelihood kernel reads them.
    pub fn f_g(&self) -> (Vec<f64>, Vec<Vec<f64>>) {
        (
            (0..self.rows()).map(|j| self.v(j)).collect(),
            (0..self.rows()).map(|j| self.row_g(j).to_vec()).collect(),
        )
    }
}

#[path = "ode_adjoint_coupled.rs"]
mod coupled;
#[path = "ode_adjoint_kernel.rs"]
pub mod kernel;
#[path = "ode_adjoint_objective.rs"]
pub mod objective_plan;
use objective_plan::{ObjectiveAt, ObjectiveRun};
#[path = "ode_adjoint_terms.rs"]
pub mod terms;
use crate::parser::model_parser::rhs_regcode::kernel_jit as kj_tr;

#[path = "ode_adjoint_agq.rs"]
mod agq;
#[cfg(any(test, feature = "test-support"))]
pub use agq::SPLIT_W;

use crate::parser::model_parser::rhs_regcode::kernel_jit as kj_fwd;

/// Run a subject's compiled plan at `(theta, eta)`: its predictions' value and η-gradient
/// lanes, `None` when a guard fails. Every branch a parameter can move — an absorption lag
/// crossing an observation (`lagged_elapsed`), the event schedule's arrival order, a modeled
/// infusion window — is a guard in the recording (#2786), so a plan whose guard holds is exact.
pub fn kjit_run(
    plan: &crate::parser::model_parser::rhs_regcode::kernel_jit::Plan, theta: &[f64], eta: &[f64],
    n_obs: usize,
) -> Option<PredLanes<Vec<f64>>> {
    if plan.n_out() != n_obs {
        return None;
    }
    // From this thread's pool: the consumers hand `du` back (`scratch::give`), so a steady
    // state allocates nothing per gradient (#2986).
    let mut du: Vec<f64> = crate::scratch::take();
    du.resize(n_obs * (1 + eta.len()), 0.0);
    let mut out = PredLanes::new(du, eta.len(), false);
    if !plan.run(theta, eta, &mut out.du) {
        return None;
    }
    Some(out)
}

/// The model the predictor would evaluate for this subject (a closed-form absorption model
/// may route to its ODE twin), the dual width and `eta` in the recordings' basis. The width is
/// `n_eta`, the stacked `[η, κ]` under IOV, or — under nested levels (#1082) — the compact axis
/// count: `eta` arrives per cell and is recorded over the axes it expands from
/// ([`StackedLayout::sens_of`](crate::stats::stacked_layout::StackedLayout::sens_of)), so each
/// derivative is over the vector the EBE search moves. `None` when `eta` is not the subject's
/// width, and for a nested-level subject no recording lays out (one never given its cells).
#[allow(clippy::type_complexity)]
pub fn resolve<'m, 'l>(
    model: &'m CompiledModel, subject: &Subject, theta: &[f64], eta: &[f64],
    layout: Option<&'l crate::stats::stacked_layout::StackedLayout>,
) -> Option<(&'m CompiledModel, usize, Vec<f64>, Option<crate::stats::stacked_layout::LayRef<'l>>)>
{
    let eff = engine_at(model, subject, theta, eta);
    let (eff, w, e, lay) = if model.n_kappa > 0 {
        // The caller's layout is the subject's under any route: an ODE twin has the
        // model's `n_eta` / `n_kappa` and, being parsed from the emitted source, its levels.
        let lay = match layout {
            Some(l) => crate::stats::stacked_layout::LayRef::Borrowed(l),
            None => crate::stats::stacked_layout::LayRef::Shared(
                crate::stats::stacked_layout::StackedLayout::sens_of_cached(eff, subject)?,
            ),
        };
        if model.has_nested_levels() && lay.nested().is_none() {
            return None;
        }
        (eff, lay.n_axes(), lay.to_axes(eta)?, Some(lay))
    } else {
        if eta.len() != model.n_eta {
            return None;
        }
        let mut e = crate::scratch::take_with_capacity(eta.len());
        e.extend_from_slice(eta);
        (eff, model.n_eta, e, None)
    };
    Some((eff, w, e, lay))
}

/// The engine the predictor evaluates `subject` on at `(theta, eta)` (`eta` stacked under
/// IOV): an IG closed-form absorption model may route to its ODE twin near its flip-flop switch.
/// [`resolve`] and every polish attempt of [`adjoint_gradient`] ask it at their own point, so
/// a derivative is recorded on the engine its point routes to (#3234).
fn engine_at<'m>(
    model: &'m CompiledModel, subject: &Subject, theta: &[f64], eta: &[f64],
) -> &'m CompiledModel {
    if model.n_kappa > 0 {
        crate::pk::effective_model_for_eval_iov(model, subject, theta, eta)
    } else {
        crate::pk::effective_model_for_eval(model, subject, theta, eta)
    }
}

/// The number of random effects a recording of `subject` is over: `n_eta`, the stacked
/// `[η, κ]` under IOV, or the compact axes under nested levels (tests' fixtures only).
#[cfg(any(test, feature = "test-support"))]
pub fn subject_width(model: &CompiledModel, subject: &Subject) -> Option<usize> {
    if model.n_kappa == 0 {
        return Some(model.n_eta);
    }
    Some(crate::stats::stacked_layout::StackedLayout::sens_of(model, subject)?.n_axes())
}

/// A nested-level recording's inputs per cell (#1082): `eta` and `et` over the compact
/// axes, expanded to the stacked `[η, κ_cell0, κ_cell1, …]` every engine reads, each
/// cell's κ the *same* leaf as its group's axis — so the cells of one group share one
/// derivative direction. `None` without nested levels (the inputs are the stack itself).
pub fn expand_nested<T: Copy>(
    model: &CompiledModel, lay: Option<&crate::stats::stacked_layout::StackedLayout>, eta: &[f64],
    et: &[T],
) -> Option<Option<(Vec<f64>, Vec<T>)>> {
    if !model.has_nested_levels() {
        return Some(None);
    }
    let layout = lay?;
    layout.nested()?;
    let n_eta = layout.n_eta();
    if et.len() < layout.n_axes() || eta.len() < layout.n_axes() {
        return None;
    }
    let mut v = eta[..n_eta].to_vec();
    let mut d = et[..n_eta].to_vec();
    for g in 0..layout.n_groups() {
        for k in 0..layout.n_kappa() {
            let ax = layout.kappa_axis(g, k);
            v.push(eta[ax]);
            d.push(et[ax]);
        }
    }
    Some(Some((v, d)))
}

/// The predictions and their η-Jacobian from one recording — [`exact_eta_jacobian`] with
/// the values it already computes.
pub fn eta_values_and_jacobian(
    model: &CompiledModel, subject: &Subject, theta: &[f64], sigma: &[f64], eta: &[f64],
) -> Option<(Vec<f64>, DMatrix<f64>)> {
    let (model, w, eta, lay) = resolve(model, subject, theta, eta, None)?;
    let p = canonical_jets1(model, subject, lay.as_deref(), theta, Some(sigma), &eta)?;
    // An SDE recording's variance rows follow its predictions; these are the predictions.
    let n = subject.observations.len().min(p.rows());
    Some(((0..n).map(|j| p.v(j)).collect(), DMatrix::from_fn(n, w, |j, k| p.g(j, k))))
}

/// The exact `∂f/∂η` (`n_obs × width`, stacked `[η, κ]` under IOV) from one first-order
/// recording — the analytic replacement for a finite-difference η-Jacobian wherever the
/// recorders serve the subject. `sigma` is read by an SDE model only, whose predictions are
/// the filter's (#1285).
pub fn exact_eta_jacobian(
    model: &CompiledModel, subject: &Subject, theta: &[f64], sigma: &[f64], eta: &[f64],
) -> Option<DMatrix<f64>> {
    eta_values_and_jacobian(model, subject, theta, sigma, eta).map(|(_, jac)| jac)
}

/// [`exact_eta_jacobian`]'s κ columns alone (`n_obs × width`, the BSV η columns left zero),
/// for callers that already hold the η columns (the IOV linearisation, the
/// importance-sampling proposal): the subject's first-order plan's (#2786), which carries
/// every column. `None` without IOV, under `gradient = fd` or `FERX_NO_ANALYTIC_INNER=1` (so
/// every caller takes its central difference, as the η columns do, #3515), or where
/// [`exact_eta_jacobian`] declines.
pub fn exact_kappa_jacobian(
    model: &CompiledModel, subject: &Subject, theta: &[f64], eta: &[f64],
) -> Option<DMatrix<f64>> {
    // An SDE model has no IOV (`E_SDE_UNSUPPORTED_SHAPE`): its filter reads one parameter set.
    if model.n_kappa == 0
        || model.is_sde()
        || crate::estimation::inner_settings::analytic_inner_common_bail(model)
    {
        return None;
    }
    let mut jac = exact_eta_jacobian(model, subject, theta, &[], eta)?;
    let n_bsv = model.n_eta.min(jac.ncols());
    if jac.ncols() == n_bsv {
        return None;
    }
    jac.columns_mut(0, n_bsv).fill(0.0);
    // A FREM covariate row predicts `θ_i + η_e`: no κ reaches it.
    if model.frem_config.is_some() {
        for (mut row, &ft) in jac.row_iter_mut().zip(&subject.fremtype) {
            if ft > 0 {
                row.fill(0.0);
            }
        }
    }
    Some(jac)
}

/// Per observation `(f, ∂f/∂η)` at `eta` (the stacked `[η, κ]` under IOV) from one
/// tape-free first-order recording: the inner loop's η-Jacobian, in the light
/// provider's row layout. `sigma` is read by an SDE model only, whose predictions are its
/// filter's (#1285); its variance rows are not returned.
pub fn exact_obs_grads(
    model: &CompiledModel, subject: &Subject, theta: &[f64], sigma: &[f64], eta: &[f64],
) -> Option<Vec<crate::sens::provider::ObsGrad>> {
    let mut rows =
        exact_obs_grads_in(model, subject, None, theta, model.is_sde().then_some(sigma), eta)?;
    rows.truncate(subject.observations.len());
    Some(rows)
}

/// [`exact_obs_grads`] over a caller-built `layout` (the subject's
/// [`StackedLayout::sens_of`](crate::stats::stacked_layout::StackedLayout::sens_of) under
/// IOV), so an EBE search builds it once rather than once per gradient (#2037). With `sigma`,
/// an SDE subject's rows are followed by its EKF variance rows ([`exact_obs_grads_into`]).
pub fn exact_obs_grads_in(
    model: &CompiledModel, subject: &Subject,
    layout: Option<&crate::stats::stacked_layout::StackedLayout>, theta: &[f64],
    sigma: Option<&[f64]>, eta: &[f64],
) -> Option<Vec<crate::sens::provider::ObsGrad>> {
    let mut rows = Vec::new();
    exact_obs_grads_into(model, subject, layout, theta, sigma, eta, &mut rows).then_some(rows)
}

/// The exact θ-derivatives of the predictions at a fixed `eta`, contracted with the
/// caller's per-observation `weights`: `Σ_j w_j ∂f_j/∂θ_m` for every θ coordinate (raw θ,
/// not packed), by one recording on the vector tape — θ as leaves, η as plain values — and
/// one reverse sweep seeded with `w`. With `want_jac`, also every `∂f_j/∂θ_m`
/// (row-major `n_obs × n_theta`), from sweeps of eight observations at a time.
///
/// The fixed-η score of SAEM's M-step and of variational inference, where η is a draw
/// rather than a mode: the cost of one solve and one sweep however many θ there are, where
/// a difference quotient pays one solve per θ. `None` outside the recorders' scope (the
/// caller keeps its own path), on a recording whose length is not the subject's
/// observation count, or when `weights` is not one per observation.
pub struct FixedEtaTheta {
    pub grad: Vec<f64>,
    pub jac: Option<Vec<f64>>,
}

#[cfg(any(test, feature = "test-support"))]
pub fn fixed_eta_theta_adjoint(
    model: &CompiledModel, subject: &Subject, theta: &[f64], eta: &[f64], want_jac: bool,
    weights: &[f64],
) -> Option<FixedEtaTheta> {
    let all: Vec<usize> = (0..theta.len()).collect();
    fixed_eta_theta_adjoint_cols(model, subject, theta, eta, want_jac.then_some(&all), weights)
}

/// `fixed_eta_theta_adjoint` with the Jacobian over the θ coordinates `jac_cols` alone
/// (`None`: no Jacobian, the gradient over every θ). With `Some`, the gradient and the
/// Jacobian are exact for those coordinates and unspecified for every other θ — a caller
/// that holds them pinned reads neither. That is what lets the Jacobian be read off one
/// forward pass carrying one tangent per coordinate instead of one reverse per observation
/// ([`tangent_jac_wins`]).
pub fn fixed_eta_theta_adjoint_cols(
    model: &CompiledModel, subject: &Subject, theta: &[f64], eta: &[f64],
    jac_cols: Option<&Vec<usize>>, weights: &[f64],
) -> Option<FixedEtaTheta> {
    let (mut rows, jac) = fixed_eta_theta_sweeps(
        model,
        subject,
        theta,
        None,
        eta,
        jac_cols.map(Vec::as_slice),
        |f| (weights.len() == f.len()).then(|| vec![weights.to_vec()]),
    )?;
    let grad = rows.pop()?;
    Some(FixedEtaTheta { jac: jac.map(|j| j.into_iter().flatten().collect()), grad })
}

/// `Σ_j w_j ∂f_j/∂θ_m` for each weight row `w` the caller computes from the predictions
/// `f` at a fixed `eta`, for every θ coordinate (raw θ; a θ no recording reads has a zero
/// derivative). One recording on the vector tape — θ as leaves, η as plain values — and one
/// reverse sweep per (up to) eight rows, however many θ there are: the exact replacement for
/// a difference quotient of the predictions in θ. `None` outside the recorders' scope, on a
/// recording whose length is not the subject's observation count, when `weights`
/// declines, or on a non-finite result.
pub fn fixed_eta_theta_contractions(
    model: &CompiledModel, subject: &Subject, theta: &[f64], eta: &[f64],
    weights: impl FnOnce(&[f64]) -> Option<Vec<Vec<f64>>>,
) -> Option<Vec<Vec<f64>>> {
    fixed_eta_theta_sweeps(model, subject, theta, None, eta, None, weights).map(|(rows, _)| rows)
}

/// [`fixed_eta_theta_contractions`] of an SDE subject's kernel rows: `weights` gets the `2n`
/// rows the kernel scores (the predictions `f`, then the EKF's variances `p_obs`, both at the
/// fixed `eta`) and returns weight rows of that length; each contraction is over `θ` then `σ`
/// (the Kalman `R` reads σ), the variance rows' adjoints reversed through their own plan
/// ([`record_sde_rows`]). Any other model is [`fixed_eta_theta_contractions`]'s.
pub fn fixed_eta_theta_sigma_contractions(
    model: &CompiledModel, subject: &Subject, theta: &[f64], sigma: &[f64], eta: &[f64],
    weights: impl FnOnce(&[f64]) -> Option<Vec<Vec<f64>>>,
) -> Option<Vec<Vec<f64>>> {
    fixed_eta_theta_sweeps(model, subject, theta, Some(sigma), eta, None, weights)
        .map(|(rows, _)| rows)
}

#[cfg(any(test, feature = "test-support"))]
thread_local! {
    /// Test switch: take the Jacobian by one reverse per observation even where forward
    /// tangents serve it, for the test pinning the two against each other.
    pub static JAC_REVERSE_FORCE: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
    /// Test counter: the Jacobians [`fixed_eta_theta_sweeps`] took from forward tangents, so a
    /// parity test can assert the tangent path ran rather than the reverse one it compares with.
    pub static TANGENT_JACS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

/// Whether the Jacobian over `d` θ coordinates of `n_obs` predictions is cheaper by forward
/// tangents than by reverse seeds: a tangent pass carries one direction per coordinate and a
/// reverse sweep one seed per observation, each added to the same recorded trajectory, but the
/// tangents need no kept forward, no run log and no second pass. The forward kernels exist for
/// up to 48 directions (`rhs_ir::MAX_N`).
pub fn tangent_jac_wins(d: usize, n_obs: usize) -> bool {
    #[cfg(any(test, feature = "test-support"))]
    if JAC_REVERSE_FORCE.with(|c| c.get()) {
        return false;
    }
    (1..=n_obs.min(48)).contains(&d)
}

/// The predictions and `∂f_j/∂θ_{cols[c]}` (row-major `n_obs × cols.len()`) from one forward
/// of the subject's plan with a tangent per column, θ's unit tangents seeded in `params`; the
/// first `over_eta` columns are `∂f_j/∂η` instead, seeded in η. `None` where the plan cannot run that layout — it still serves the F64 forward,
/// so the caller's reverse path runs — or where the guard fails at this point.
pub fn tangent_forward(
    model: &CompiledModel, subject: &Subject,
    lay: Option<&crate::stats::stacked_layout::StackedLayout>, theta: &[f64], axes: &[f64],
    over_eta: usize, cols: &[usize],
) -> Option<(Vec<f64>, Vec<f64>)> {
    use crate::sens::num::vm::Layout;
    let n_obs = subject.observations.len();
    let d = over_eta + cols.len();
    let layout = Layout { tan: u8::try_from(d).ok()?, ..Layout::F64 };
    let l = layout.lanes();
    // `Some(None)`: the plan serves, but not at this layout — it must stay in the cache
    // (a `None` from `serves` is a guard failure, and a plan failing at its own recording
    // point is marked bad for every caller).
    let du = with_plan_width(model, subject, lay, theta, axes, &mut |pn, plan| {
        let mut u = vec![0.0; pn * l];
        for (k, &a) in axes.iter().enumerate() {
            u[k * l] = a;
            if k < over_eta {
                u[k * l + 1 + k] = 1.0;
            }
        }
        let mut p = vec![0.0; theta.len() * l];
        for (i, &t) in theta.iter().enumerate() {
            p[i * l] = t;
        }
        for (c, &m) in cols.iter().enumerate() {
            p[m * l + 1 + over_eta + c] = 1.0;
        }
        let mut du = vec![0.0; (n_obs + 1) * l];
        match plan.forward_unkept(layout, &u, &p, &mut du) {
            None => Some(None),
            Some(true) => Some(Some(du)),
            Some(false) => None,
        }
    })??;
    let vals = (0..n_obs).map(|j| du[j * l]).collect();
    let mut jac = vec![0.0; n_obs * d];
    for j in 0..n_obs {
        jac[j * d..(j + 1) * d].copy_from_slice(&du[j * l + 1..j * l + 1 + d]);
    }
    Some((vals, jac))
}

/// The predictions and their derivatives in every effect and in θ `cols` (row-major
/// `n_obs × (n_eta + cols.len())`, under nested levels `n_axes + cols.len()`), from one forward.
/// `None` outside the recorders' scope, for an SDE model, or beyond the widest kernel. A FREM
/// covariate row holds the PK prediction's values, for the caller to replace.
pub fn joint_jacobian(
    model: &CompiledModel, subject: &Subject, theta: &[f64], eta: &[f64], cols: &[usize],
) -> Option<(Vec<f64>, Vec<f64>)> {
    if model.is_sde() || !recorder_in_scope(model) || eta.len() + cols.len() > 48 {
        return None;
    }
    let (rec, _, axes, lay) = resolve(model, subject, theta, eta, None)?;
    let shared = model.has_nested_levels();
    if (axes.len() != eta.len() && !shared) || !(std::ptr::eq(rec, model) || recorder_in_scope(rec))
    {
        return None;
    }
    tangent_forward(rec, subject, lay.as_deref(), theta, &axes, axes.len(), cols)
        .filter(|(f, j)| f.iter().chain(j).all(|v| v.is_finite()))
}

/// The plan reverses behind [`fixed_eta_theta_contractions`] and [`fixed_eta_theta_adjoint_cols`]:
/// the subject's plan, its value forward at `(θ, eta)` kept, and one value
/// reverse seeded with every weight row (and, with `want_jac`, one with every observation's
/// unit seed): the rows' contractions over raw θ.
pub fn fixed_eta_theta_sweeps(
    model: &CompiledModel, subject: &Subject, theta: &[f64], sigma: Option<&[f64]>, eta: &[f64],
    jac_cols: Option<&[usize]>, weights: impl FnOnce(&[f64]) -> Option<Vec<Vec<f64>>>,
) -> Option<(Vec<Vec<f64>>, Option<Vec<Vec<f64>>>)> {
    use crate::sens::num::vm::Layout;
    let want_jac = jac_cols.is_some();
    // An SDE subject's score has variance rows beside the predictions: the callers that hand σ
    // ([`fixed_eta_theta_sigma_contractions`]) weight them; the rest contract the predictions
    // alone (FOCE's population prediction at η = 0, whose variance rows are not in the score).
    if !recorder_in_scope(model) {
        return None;
    }
    let sigma = sigma.filter(|_| model.is_sde());
    let n_sig = sigma.map_or(0, <[f64]>::len);
    // The recordings' basis, as every sibling entry point resolves it: the model the
    // predictor evaluates (a transit/IG twin), and under nested levels `eta` taken from per
    // cell to the compact axes `record` expands from.
    let (rec_model, _, axes, lay) = resolve(model, subject, theta, eta, None)?;
    if !std::ptr::eq(rec_model, model) && !recorder_in_scope(rec_model) {
        return None;
    }
    let n_obs = subject.observations.len();
    if n_obs == 0 {
        // No prediction rows (an endpoint-only subject): every contraction is zero.
        let rows = weights(&[])?;
        let zero = |n: usize| vec![vec![0.0; theta.len() + n_sig]; n];
        return Some((zero(rows.len()), want_jac.then(|| zero(0))));
    }
    // A FREM covariate pseudo-observation predicts `θ_i + η_e` (the recorders return the
    // PK prediction there, as every caller of theirs patches): its derivative is the unit
    // vector on `θ_i`, added after the reverse rather than seeded.
    let frem: Vec<Option<usize>> = (0..n_obs)
        .map(|j| {
            let fc = model.frem_config.as_ref()?;
            let ft = subject.fremtype.get(j).filter(|&&ft| ft != 0)?;
            fc.fremtype_to_indices.get(ft).map(|&(ti, _)| ti)
        })
        .collect();
    let patch = |vals: &[f64]| -> Vec<f64> {
        (0..n_obs)
            .map(|j| match (frem[j], model.frem_config.as_ref()) {
                (Some(ti), Some(fc)) => {
                    let ei = fc.fremtype_to_indices[&subject.fremtype[j]].1;
                    theta.get(ti).copied().unwrap_or(0.0) + eta.get(ei).copied().unwrap_or(0.0)
                }
                _ => vals[j],
            })
            .collect()
    };
    // The Jacobian by forward tangents where that is the cheaper exact route: one pass gives
    // the predictions and every `∂f_j/∂θ_m` of the wanted coordinates, the gradient is the
    // weights' contraction of its rows, and no reverse sweep is made at all.
    let tangents = match jac_cols {
        Some(cols) if sigma.is_none() && tangent_jac_wins(cols.len(), n_obs) => {
            tangent_forward(rec_model, subject, lay.as_deref(), theta, &axes, 0, cols)
        }
        _ => None,
    };
    if let (Some((vals, jac_c)), Some(cols)) = (tangents, jac_cols) {
        let rows = weights(&patch(&vals))?;
        if rows.iter().any(|w| w.len() != n_obs) {
            return None;
        }
        let (n_th, d) = (theta.len(), cols.len());
        let dense: Vec<Vec<f64>> = rows
            .iter()
            .map(|w| {
                let mut g = vec![0.0; n_th];
                for (c, &m) in cols.iter().enumerate() {
                    g[m] = (0..n_obs)
                        .filter(|&j| frem[j].is_none())
                        .map(|j| w[j] * jac_c[j * d + c])
                        .sum();
                }
                for (j, ti) in frem.iter().enumerate() {
                    if let Some(gm) = ti.and_then(|ti| g.get_mut(ti)) {
                        *gm += w[j];
                    }
                }
                g
            })
            .collect();
        let jac: Vec<Vec<f64>> = (0..n_obs)
            .map(|j| {
                let mut row = vec![0.0; n_th];
                match frem[j] {
                    Some(ti) => {
                        if let Some(r) = row.get_mut(ti) {
                            *r = 1.0;
                        }
                    }
                    None => {
                        for (c, &m) in cols.iter().enumerate() {
                            row[m] = jac_c[j * d + c];
                        }
                    }
                }
                row
            })
            .collect();
        let finite = |x: &Vec<Vec<f64>>| x.iter().flatten().all(|v| v.is_finite());
        #[cfg(any(test, feature = "test-support"))]
        TANGENT_JACS.with(|c| c.set(c.get() + 1));
        return (finite(&dense) && finite(&jac)).then_some((dense, Some(jac)));
    }
    // The rows and the one plan they come from: the predictions' (θ slots), or an SDE
    // subject's filter (θ then σ slots), whose predictions are followed by its variances
    // (`record_sde_rows`, #1285).
    let (n_eta, plan, f_all, fwd) = match sigma {
        None => {
            with_plan_width(rec_model, subject, lay.as_deref(), theta, &axes, &mut |pn, plan| {
                let mut u = axes.clone();
                u.resize(pn, 0.0);
                let mut du = vec![0.0; n_obs + 1];
                let fwd = plan.forward_layout(Layout::F64, &u, theta, &mut du)?;
                (du[n_obs] == 1.0).then(|| (pn, plan.clone(), patch(&du[..n_obs]), fwd))
            })?
        }
        Some(s) => {
            let (plan, vals, fwd) = plan_forward_in(
                rec_model,
                subject,
                lay.as_deref(),
                theta,
                Some(s),
                &axes,
                Layout::F64,
            )?;
            let mut f = patch(&vals[..n_obs]);
            f.extend_from_slice(&vals[n_obs..]);
            (axes.len(), plan, f, fwd)
        }
    };
    let n_out = f_all.len();
    let rows = weights(&f_all)?;
    if rows.iter().any(|w| w.len() != n_out) {
        return None;
    }
    let n_th = theta.len();
    let n_cols = n_th + n_sig;
    // Every row a seed of one value reverse, to θ (then σ); a FREM row's weight goes to its θ
    // directly.
    let contract = |rows: &dyn Fn(usize, usize) -> f64, n_rows: usize| -> Option<Vec<Vec<f64>>> {
        let mut du_bar = vec![0.0; n_rows * n_out];
        for r in 0..n_rows {
            for j in (0..n_out).filter(|&j| j >= n_obs || frem[j].is_none()) {
                du_bar[r * n_out + j] = rows(r, j);
            }
        }
        let (mut ub, mut pb) = (vec![0.0; n_rows * n_eta], vec![0.0; n_rows * n_cols]);
        if !plan.reverse_from(&fwd, Layout::F64, n_rows, &mut ub, &mut pb, &du_bar) {
            return None;
        }
        Some(
            (0..n_rows)
                .map(|r| {
                    let mut g = pb[r * n_cols..(r + 1) * n_cols].to_vec();
                    for (j, ti) in frem.iter().enumerate() {
                        if let Some(gm) = ti.and_then(|ti| g.get_mut(ti)) {
                            *gm += rows(r, j);
                        }
                    }
                    g
                })
                .collect(),
        )
    };
    let dense =
        if rows.is_empty() { Vec::new() } else { contract(&|r, j| rows[r][j], rows.len())? };
    let jac = if want_jac {
        Some(contract(&|r, j| if r == j { 1.0 } else { 0.0 }, n_obs)?)
    } else {
        None
    };
    let finite = |x: &Vec<Vec<f64>>| x.iter().flatten().all(|v| v.is_finite());
    (finite(&dense) && jac.as_ref().is_none_or(finite)).then_some((dense, jac))
}

/// Whether the dual hazard walk ([`ode_states_at_g`], [`cumhaz_hazard_from_states`]) serves
/// `subject`: a compiled RHS and parameter program, absorption forcings the dual walk lifts,
/// and either walk's scope — the static walk's, or the event-driven walk's for what the
/// static one has no run-in or snapshot for (a `TIME`-reading `$PK`, a lag, a steady state,
/// a modeled dose, resets). The routing predicates ask this, so a subject the walks decline
/// is reported on FD rather than labelled analytic.
#[cfg(feature = "survival")]
pub fn ode_hazard_walk_in_scope(model: &CompiledModel, subject: &Subject) -> bool {
    let Some(ode) = model.ode_spec.as_ref() else {
        return false;
    };
    // The compiled RHS program is required by both walk scopes below (a second copy of that
    // gate here could never change the answer).
    ode.indiv_param_program.is_some()
        && ode.input_rate.iter().all(|f| f.kind.supported_over_dual())
        && (static_hazard_walk(model, subject)
            || event_walk_subject_supported(model, subject)
            // A gap clock needs the walk's segments whatever the subject's records are.
            || (model.n_kappa == 0
                && !ode.gap_clocks().is_empty()
                && crate::sens::ode_provider::ode_walk_model_scope(model)))
}

/// Whether the hazard solve takes the static walk: no steady state, one `$PK` snapshot for
/// every record (the static walk has no per-record disposition, #1920) and the static walk's
/// scope. Anything else takes the event-driven walk. Not the predictions' condition
/// (`static_walk_subject_supported`): the hazard's own value solve goes on through a reset.
#[cfg(feature = "survival")]
pub fn static_hazard_walk(model: &CompiledModel, subject: &Subject) -> bool {
    !subject.has_ss_doses()
        && !subject.has_cmt_toggles()
        && model.n_kappa == 0
        && !subject.has_tv_covariates()
        && !crate::pk::subject_needs_per_event_pk(model, subject)
        && model.ode_spec.as_ref().is_none_or(|ode| ode.gap_clocks().is_empty())
        && crate::sens::ode_provider::plain_walk_subject_supported(model, subject)
}

/// `H(t) = u[chz_state]` and `h(t) = u̇[chz_state]` at `times` from a solve saved there
/// ([`ode_states_at_g`]): `h` is the RHS at the saved state, read at the value path's clock
/// anchors (`TAFD` from the first dose record, `TAD` from the last arrival by `t`, each
/// arrival carrying its dose's lag — [`tad_anchor_g`]) and its written `TIME` (#1978).
#[cfg(feature = "survival")]
pub fn cumhaz_hazard_from_states<T: VmNum>(
    model: &CompiledModel, subject: &Subject, chz_state: usize, times: &[f64],
    solved: &DualStates<T>,
) -> Option<(Vec<T>, Vec<T>)> {
    let ode = model.ode_spec.as_ref()?;
    let program = ode.rhs_program.as_ref()?;
    if solved.states.len() != times.len() {
        return None;
    }
    let mut du = vec![T::from_f64(0.0); ode.n_states];
    let (mut vars, mut stack) = (Vec::new(), Vec::new());
    let mut cum = Vec::with_capacity(times.len());
    let mut haz = Vec::with_capacity(times.len());
    let mut ps = Vec::new();
    for (st, &t) in solved.states.iter().zip(times) {
        cum.push(st[chz_state]);
        ps.clear();
        ps.extend_from_slice(solved.params_at(t));
        // A point read is on the clock of the gap ending at `t`, as `rhs_ext_params_at`.
        for gc in ode.gap_clocks() {
            ps[gc.slot] =
                T::from_f64(crate::ode::predictions::gap_clock_anchor(subject, gc.cmt, t, false));
        }
        super::eval_rhs_anchored::<T>(
            program,
            st,
            &ps,
            T::from_f64(t),
            subject.segment_tafd_anchor(t),
            subject.segment_time_offset(t),
            {
                // The restart period's doses only (#3611), as the value path's `tad_anchor`.
                let (doses, lags) = subject.period_doses(t, &solved.dose_lags, T::from_f64(0.0));
                tad_anchor_g(&doses, &lags, t)
            },
            &mut du,
            &mut vars,
            &mut stack,
        );
        haz.push(du[chz_state]);
    }
    Some((cum, haz))
}

/// [`crate::ode::predictions::tad_anchor_for`] with each dose's lag a number of type `T`:
/// the referent [`crate::dosing::tad_referent`] picks — an arrival, or a seeded steady state's
/// pre-record pulse — as an expression in
/// its dose's lag, and every choice between doses through the branch API, so a recording
/// follows the lags. `lags` may be shorter than `doses` (a missing entry is no lag).
#[cfg(feature = "survival")]
pub fn tad_anchor_g<T: VmNum>(doses: &[crate::types::DoseEvent], lags: &[T], t: f64) -> T {
    use crate::sens::num::BranchCmp::{Gt, Lt};
    let tf = T::from_f64;
    let lag = |i: usize| lags.get(i).copied().unwrap_or(tf(0.0));
    let mut best: Option<T> = None;
    for (i, d) in doses.iter().enumerate() {
        if let Some(r) = crate::dosing::tad_referent_g(d, lag(i), tf(t)) {
            best = Some(match best {
                Some(b) if !r.br_cmp(Gt, b) => b,
                _ => r,
            });
        }
    }
    // No dose has arrived: the earliest arrival (`NaN` for a dose-free subject).
    best.unwrap_or_else(|| {
        doses
            .iter()
            .enumerate()
            .map(|(i, d)| tf(d.time) + lag(i))
            .reduce(|a, b| if b.br_cmp(Lt, a) { b } else { a })
            .unwrap_or(tf(f64::NAN))
    })
}

/// [`ode_states_at_g`]'s result: the ODE state at each requested time, with the disposition
/// and first-dose time the solve ran under, and each dose's lag (empty without one).
#[cfg(feature = "survival")]
pub struct DualStates<T> {
    pub(crate) states: Vec<Vec<T>>,
    /// The one disposition, or, with `records`, the `TIME = 0` snapshot nothing reads.
    params: Vec<T>,
    /// The per-record dispositions (#1920), when the subject's records differ.
    records: Option<crate::dosing::GoverningRecords<Vec<T>>>,
    pub(crate) dose_lags: Vec<T>,
}

#[cfg(feature = "survival")]
impl<T> DualStates<T> {
    /// The disposition the interval ending at `t` ran under.
    fn params_at(&self, t: f64) -> &[T] {
        self.records.as_ref().map_or(&self.params[..], |r| &r.at(t)[..])
    }
}

/// The subject's ODE state at `times` (sorted, non-decreasing) on any VM number type — what a
/// state-driven endpoint (an ODE-accumulated hazard, a drug-driven CTMM intensity) reads —
/// solved as production's state pass (`survival::EndpointStatePk`) solves it: every dose
/// quantity (kernel, lag, `F`, modeled `D`/`R`, the steady-state run-in) read at its own dose
/// record (#1575), and the disposition and `init()` per record (#1920), or at the one
/// `TIME = 0` snapshot for a subject whose records share it.
///
/// The static dual walk (`integrate_g`) serves the one-snapshot subjects in its scope; the
/// event-driven walk (`integrate_tvcov_g`) every other. A per-record subject's save times are
/// merged with its record times, each taking the snapshot of the record governing it
/// (`dosing::GoverningRecords`): the walk reads every save time as a record, so a save time
/// that is not one then subdivides its record's interval, as a non-record break does. `None`
/// outside both walks, or on a non-finite state.
#[cfg(feature = "survival")]
pub fn ode_states_at_g<T: VmNum>(
    model: &CompiledModel, subject: &Subject, theta: &[T], eta: &[T], times: &[f64],
) -> Option<DualStates<T>> {
    let ode = model.ode_spec.as_ref()?;
    let program = ode.rhs_program.as_ref()?;
    let prog = ode.indiv_param_program.as_ref()?;
    if !ode_hazard_walk_in_scope(model, subject) || times.is_empty() {
        return None;
    }
    // The values serve only the slots the tape shows constant in θ and η; a live slot takes its
    // tape value below.
    // value-read-ok: the f64 evaluation's results are used only for slots constant in θ and η
    let eta_v: Vec<f64> = eta.iter().map(|e| e.probe_value()).collect();
    // value-read-ok: same: only constant slots take a value from this evaluation
    let theta_v: Vec<f64> = theta.iter().map(|t| t.probe_value()).collect();
    let snapshot = |cov: &std::collections::HashMap<String, f64>, time: f64| -> Vec<T> {
        let pk = (model.pk_param_fn)(&theta_v, &eta_v, cov, time);
        let by_slot =
            taped_params(model, prog, pk.values.len(), &ThetaLeaves::theta(theta), eta, cov);
        by_slot.iter().zip(&pk.values).map(|(d, &v)| d.unwrap_or(T::from_f64(v))).collect()
    };
    let params = {
        let uses_time = crate::parser::model_parser::compiled_model_uses_time_builtin(model);
        let _time_guard = crate::parser::model_parser::ModelTimeGuard::enter_if(uses_time, 0.0);
        snapshot(&subject.covariates, 0.0)
    };
    let init =
        super::init_seed::<T>(ode, &params).unwrap_or_else(|| vec![T::from_f64(0.0); ode.n_states]);
    // A subject without a dose or concentration record has no snapshot but the `TIME = 0` one.
    let per_record = crate::pk::subject_needs_per_event_pk(model, subject)
        && crate::dosing::first_record(subject, subject.doses.len()).is_some();
    let mut records = None;
    let (states, dose_lags) = if static_hazard_walk(model, subject) {
        if params[crate::types::PK_IDX_LAGTIME]
            .abs()
            .br_cmp_c(crate::sens::num::BranchCmp::Gt, 1e-12)
        {
            return None;
        }
        let dose_f_bio: Vec<T> =
            subject.doses.iter().map(|d| super::dose_f_bio(ode, &params, d.cmt_raw())).collect();
        let forcings =
            super::PreparedForcings::shared(ode, &params, super::prepare_dual_forcing::<T>);
        // The walks save at the requested times rather than the subject's observations.
        let states = super::integrate_g::<T>(
            program,
            ode.n_states,
            subject,
            times,
            ode,
            &forcings,
            &params,
            &dose_f_bio,
            &init,
            &ode.effective_solver_opts(),
        )?;
        (states, Vec::new())
    } else {
        let uses_time = crate::parser::model_parser::compiled_model_uses_time_builtin(model);
        let (pk_at_dose, pk_at_obs, pk_at_pk_only, pk_at_reset) =
            seed_tvcov_snapshots::<T>(model, subject, uses_time, |cov, time| {
                let _time_guard =
                    crate::parser::model_parser::ModelTimeGuard::enter_if(uses_time, time);
                Some(snapshot(cov, time))
            })?;
        let attr_map = model.active_dose_attr_map();
        // An `SS=1` zero-order dose is walked as the infusion it is lowered to (#2786).
        let lowered = crate::dosing::lower_zero_order_ss(subject, attr_map);
        let subject: &Subject = &lowered;
        let lag_slot: Vec<Option<usize>> = if model.has_dose_lag() {
            subject.doses.iter().map(|d| attr_map.lag_slot_for_dose(d)).collect()
        } else {
            Vec::new()
        };
        let modeled_slot: Vec<_> = if subject.all_doses_fixed() {
            Vec::new()
        } else {
            subject.doses.iter().map(|d| modeled_slot_for(attr_map, d)).collect()
        };
        let f_bio: Vec<T> = subject
            .doses
            .iter()
            .zip(&pk_at_dose)
            .map(|(d, p)| super::dose_f_bio(ode, p, d.cmt_raw()))
            .collect();
        let walk = |obs_times: &[f64],
                    pk_at_obs: &[Vec<T>],
                    pk_at_pk_only: &[Vec<T>],
                    pk_at_reset: &[Vec<T>],
                    init: &[T],
                    disposition: Option<&[T]>| {
            integrate_tvcov_g::<T>(
                program,
                ode,
                ode.n_states,
                subject,
                obs_times,
                &pk_at_dose,
                pk_at_obs,
                pk_at_pk_only,
                pk_at_reset,
                &f_bio,
                init,
                &lag_slot,
                &modeled_slot,
                &ode.effective_solver_opts(),
                disposition,
                &[],
            )
        };
        let states = if per_record {
            use crate::dosing::FirstRecord;
            let at = |r: FirstRecord| match r {
                FirstRecord::Dose(k) => &pk_at_dose[k],
                FirstRecord::PkOnly(m) => &pk_at_pk_only[m],
                FirstRecord::Obs(j) => &pk_at_obs[j],
            };
            let first =
                crate::dosing::first_record(subject, subject.doses.len()).map_or(&params, at);
            let init = super::init_seed::<T>(ode, first)
                .unwrap_or_else(|| vec![T::from_f64(0.0); ode.n_states]);
            let recs = crate::dosing::GoverningRecords::new(subject, |r| at(r).clone())?;
            let mut merged: Vec<f64> = times.iter().chain(recs.times()).copied().collect();
            crate::survival::sort_dedup(&mut merged);
            let merged_pk: Vec<Vec<T>> = merged.iter().map(|&t| recs.at(t).clone()).collect();
            let all = walk(&merged, &merged_pk, &pk_at_pk_only, &pk_at_reset, &init, None);
            records = Some(recs);
            let at = |t: f64| merged.binary_search_by(|x| x.total_cmp(&t)).ok();
            times.iter().map(|&t| at(t).and_then(|i| all.get(i).cloned())).collect::<Option<_>>()?
        } else {
            let same = |n: usize| vec![params.clone(); n];
            walk(
                times,
                &same(times.len()),
                &same(subject.pk_only_times.len()),
                &same(subject.reset_times.len()),
                &init,
                Some(&params),
            )
        };
        let lags = lag_slot
            .iter()
            .zip(&pk_at_dose)
            .map(|(&s, p)| s.map_or(T::from_f64(0.0), |s| p[s]))
            .collect();
        (states, lags)
    };
    // A non-finite state declines: the static walk anchors `TAD` by a fold over the doses
    // at or before each segment, so a hazard reading it before the first dose integrates a
    // `NaN` the value path (anchored at the first arrival) does not.
    (states.len() == times.len() && states.iter().flatten().all(|v| v.br_abs_lt(f64::INFINITY)))
        .then_some(DualStates { states, params, records, dose_lags })
}

/// The fixed-η data objective `½·data_l` — `−log p(y | f(θ, η))` up to its constant, the
/// conditional NLL SAEM's M-step and VI score at a draw `η` — with its exact gradient in
/// raw θ and raw σ. The analytic kernel's data term on the scalar tape (σ as leaves, the
/// serial ρ as a leaf on its θ, θ itself where the likelihood reads it directly: FREM rows
/// and a residual magnitude), one sweep for its adjoints in the predictions and the
/// parameters, and the predictions' θ-derivatives contracted with them by one recording and
/// one reverse sweep ([`fixed_eta_theta_contractions`]). M3 censoring, a dense or serial
/// residual and FREM rows are scored by construction; a subject's TTE, binary and CTMM records
/// add their own term's exact θ-gradient ([`non_gaussian_theta_score`]). `eta` is the
/// recordings' vector (the stacked `[η, κ…]` under IOV). `None` outside the recorders' or the
/// kernel's scope, or on a non-finite result.
pub fn fixed_eta_data_score(
    model: &CompiledModel, subject: &Subject, theta: &[f64], sigma: &[f64], eta: &[f64],
) -> Option<(f64, Vec<f64>, Vec<f64>)> {
    if subject.obs_records.is_empty() {
        return gaussian_fixed_eta_data_score(model, subject, theta, sigma, eta);
    }
    // A subject with non-Gaussian records: its Gaussian rows by the kernel, plus the
    // records' own term over the BSV η, each exact.
    let (q, dq) = non_gaussian_theta_score(model, subject, theta, eta.get(..model.n_eta)?)?;
    let (v, mut d_theta, d_sigma) = if subject.observations.is_empty() {
        (0.0, vec![0.0; theta.len()], vec![0.0; sigma.len()])
    } else {
        gaussian_fixed_eta_data_score(model, subject, theta, sigma, eta)?
    };
    for (d, e) in d_theta.iter_mut().zip(&dq) {
        *d += e;
    }
    Some((v + q, d_theta, d_sigma))
}

/// [`fixed_eta_data_score`]'s Gaussian (and M3) rows: the kernel's data term only.
pub fn gaussian_fixed_eta_data_score(
    model: &CompiledModel, subject: &Subject, theta: &[f64], sigma: &[f64], eta: &[f64],
) -> Option<(f64, Vec<f64>, Vec<f64>)> {
    let mut params = model.default_params.clone();
    params.theta = theta.to_vec();
    params.sigma.values = sigma.to_vec();
    params.residual_correlations = model.residual_correlations.clone();
    let n_obs = subject.observations.len();
    let ctx = LikCtx::new(model, subject, &params);
    let pv = ParT::of(model, subject, &params);
    // The data term on the scalar tape, scored inside the recording's weights callback on
    // its own prediction values (an SDE subject's `2n` rows: the predictions, then the EKF
    // variances): one recording gives the value and the θ-derivatives, σ's through the
    // variance rows' plan after θ's.
    let scored: std::cell::RefCell<Option<(f64, Vec<f64>, Vec<f64>)>> = Default::default();
    let filter = filter_sigma(sigma, &params.residual_correlations);
    let d_theta_f = fixed_eta_theta_sigma_contractions(model, subject, theta, &filter, eta, |f| {
        let mut inp = kernel::Inputs::default();
        let (pr, _) = param_leaves(&pv, &StackedOmega::empty(), &mut inp);
        let fr: Vec<kernel::Leaf> = f.iter().map(|&v| inp.leaf(v)).collect();
        let er: Vec<kernel::Leaf> = eta.iter().map(|&v| inp.leaf(v)).collect();
        let kr = kernel::kernel_run(
            model,
            subject,
            kernel::variant_of(&(3u8, n_obs, eta.len())),
            crate::sens::num::vm::Layout::F64,
            &inp.vals,
            1,
            &|lv| {
                let t = |l: kernel::Leaf| l.tr(lv);
                let f: Vec<kj_tr::Tr> = fr.iter().map(|&l| t(l)).collect();
                let e: Vec<kj_tr::Tr> = er.iter().map(|&l| t(l)).collect();
                let p = param_tr(model, subject, &pr, lv)?;
                let half = <kj_tr::Tr as crate::sens::num::PkNum>::from_f64(0.5);
                Some(vec![half * data_l(&ctx, &f, &e, &p, None)?])
            },
        )?;
        let sadj = kr.reverse_one(&[1.0])?;
        let adj = |x: kernel::Leaf| -> f64 { x.adj(&sadj) };
        // θ read directly (FREM rows, a residual magnitude), and the serial ρ's θ.
        let mut d_direct: Vec<f64> = pr.theta.iter().map(|&t| adj(t)).collect();
        if let (Some(sr), Some(rs)) = (pr.serial_rho, model.residual_serial.as_ref()) {
            if let Some(d) = d_direct.get_mut(rs.rho_theta) {
                *d += adj(sr);
            }
        }
        let d_sigma: Vec<f64> = pr.sigma.iter().map(|&x| adj(x)).collect();
        let wf: Vec<f64> = fr.iter().map(|&x| adj(x)).collect();
        *scored.borrow_mut() = Some((kr.value(0), d_direct, d_sigma));
        Some(vec![wf])
    })?
    .pop()?;
    let (v, d_direct, mut d_sigma) = scored.into_inner()?;
    let mut d_theta = d_theta_f;
    for (d, e) in d_theta.iter_mut().zip(&d_direct) {
        *d += e;
    }
    // The variance rows' σ-adjoints, after θ's.
    for (d, e) in d_sigma.iter_mut().zip(d_theta.split_off(theta.len())) {
        *d += e;
    }
    (v.is_finite() && d_theta.iter().chain(&d_sigma).all(|g| g.is_finite()))
        .then_some((v, d_theta, d_sigma))
}

/// `∂(½·data_l)/∂η` at fixed θ and σ — the gradient of the conditional data NLL
/// `−log p(y | f(θ, η))` in the random effects (the stacked `[η, κ…]` under IOV), which VI
/// differences its ELBO's data term by. The predictions' η-Jacobian is the inner search's
/// own recording ([`exact_eta_jacobian`]); the kernel's data term on the scalar tape gives
/// its adjoints in the predictions and in η itself (a residual-error η's scale, FREM rows),
/// so M3 censoring and a dense or serial residual are scored by construction. `None`
/// outside the recorders' or the kernel's scope, or on a non-finite result.
pub fn fixed_theta_data_eta_grad(
    model: &CompiledModel, subject: &Subject, theta: &[f64], sigma: &[f64], eta: &[f64],
) -> Option<Vec<f64>> {
    if !likelihood_supported(model, subject, &model.default_params) {
        return None;
    }
    let mut params = model.default_params.clone();
    params.theta = theta.to_vec();
    params.sigma.values = sigma.to_vec();
    params.residual_correlations = model.residual_correlations.clone();
    let n_obs = subject.observations.len();
    // One recording: the predictions' values and their η-Jacobian — for an SDE subject also
    // its EKF variance rows' (the kernel's rows `n..2n`).
    let (f, jac) = if model.is_sde() {
        let (rec, w, eta_p, lay) = resolve(model, subject, theta, eta, None)?;
        let filter = filter_sigma(sigma, &params.residual_correlations);
        let p = canonical_jets1(rec, subject, lay.as_deref(), theta, Some(&filter), &eta_p)?;
        (
            (0..p.rows()).map(|j| p.v(j)).collect::<Vec<f64>>(),
            DMatrix::from_fn(p.rows(), w, |j, k| p.g(j, k)),
        )
    } else {
        eta_values_and_jacobian(model, subject, theta, sigma, eta)?
    };
    let n_rows = if model.is_sde() { 2 * n_obs } else { n_obs };
    if f.len() != n_rows || jac.nrows() != n_rows || jac.ncols() != eta.len() {
        return None;
    }
    let ctx = LikCtx::new(model, subject, &params);
    let pv = ParT::of(model, subject, &params);
    let mut inp = kernel::Inputs::default();
    let (pr, _) = param_leaves(&pv, &StackedOmega::empty(), &mut inp);
    let fr: Vec<kernel::Leaf> = f.iter().map(|&v| inp.leaf(v)).collect();
    let er: Vec<kernel::Leaf> = eta.iter().map(|&v| inp.leaf(v)).collect();
    let kr = kernel::kernel_run(
        model,
        subject,
        kernel::variant_of(&(3u8, n_obs, eta.len())),
        crate::sens::num::vm::Layout::F64,
        &inp.vals,
        1,
        &|lv| {
            let t = |l: kernel::Leaf| l.tr(lv);
            let f: Vec<kj_tr::Tr> = fr.iter().map(|&l| t(l)).collect();
            let e: Vec<kj_tr::Tr> = er.iter().map(|&l| t(l)).collect();
            let p = param_tr(model, subject, &pr, lv)?;
            let half = <kj_tr::Tr as crate::sens::num::PkNum>::from_f64(0.5);
            Some(vec![half * data_l(&ctx, &f, &e, &p, None)?])
        },
    )?;
    let sadj = kr.reverse_one(&[1.0])?;
    let adj = |x: kernel::Leaf| -> f64 { x.adj(&sadj) };
    let g: Vec<f64> = (0..eta.len())
        .map(|k| adj(er[k]) + (0..n_rows).map(|j| adj(fr[j]) * jac[(j, k)]).sum::<f64>())
        .collect();
    g.iter().all(|v| v.is_finite()).then_some(g)
}

/// [`exact_obs_grads`] into `rows`, reusing its allocations (the inner loop calls this
/// once per BFGS iteration). With `sigma`, an SDE subject's `n` prediction rows are followed
/// by its `n` EKF variance rows `p_obs` and their η-jets (the kernel's rows `n..2n`, from the
/// same canonical recording). `false` outside the recorders' scope or on a non-finite row,
/// leaving `rows` unspecified.
pub fn exact_obs_grads_into(
    model: &CompiledModel, subject: &Subject,
    layout: Option<&crate::stats::stacked_layout::StackedLayout>, theta: &[f64],
    sigma: Option<&[f64]>, eta: &[f64], rows: &mut Vec<crate::sens::provider::ObsGrad>,
) -> bool {
    let Some((model, _, eta_p, lay)) = resolve(model, subject, theta, eta, layout) else {
        return false;
    };
    let p = canonical_jets1(model, subject, lay.as_deref(), theta, sigma, &eta_p);
    crate::scratch::give(eta_p);
    let Some(p) = p else {
        return false;
    };
    rows.resize_with(p.rows(), || crate::sens::provider::ObsGrad { f: 0.0, df_deta: Vec::new() });
    for (j, row) in rows.iter_mut().enumerate() {
        let (f, g) = (p.v(j), p.row_g(j));
        if !(f.is_finite() && g.iter().all(|v| v.is_finite())) {
            crate::scratch::give(p.du);
            return false;
        }
        row.f = f;
        row.df_deta.clear();
        row.df_deta.extend_from_slice(g);
    }
    crate::scratch::give(p.du);
    // A FREM covariate pseudo-observation predicts `θ_i + η_e`, with `∂f/∂η = e_e`.
    if let Some(fc) = model.frem_config.as_ref() {
        for (j, row) in rows.iter_mut().enumerate() {
            let Some(&(ti, ei)) = subject
                .fremtype
                .get(j)
                .filter(|&&ft| ft != 0)
                .and_then(|ft| fc.fremtype_to_indices.get(ft))
            else {
                continue;
            };
            row.f = theta.get(ti).copied().unwrap_or(0.0) + eta.get(ei).copied().unwrap_or(0.0);
            row.df_deta
                .iter_mut()
                .enumerate()
                .for_each(|(k, v)| *v = if k == ei { 1.0 } else { 0.0 });
        }
    }
    true
}

/// A subject's predictions with the forward that made them, whose reverse takes weights on them
/// back to the effects and to θ at once: the gradient of a function of the predictions at the
/// cost of one reverse, whatever the number of either ([`exact_obs_values_kept`]).
pub struct ObsPull {
    plan: PlanArc,
    fwd: kj_fwd::Fwd,
    /// Per row the `(θ, effect)` whose sum a FREM covariate pseudo-observation predicts.
    frem: Vec<Option<(usize, usize)>>,
}

impl ObsPull {
    /// Add `Σ_j w_j ∂f_j/∂η` to `g` and give `Σ_j w_j ∂f_j/∂θ`; `None` on a non-finite adjoint.
    /// `w` has one weight per row [`exact_obs_values_kept`] filled.
    pub fn pull(&self, w: &[f64], g: &mut [f64]) -> Option<Vec<f64>> {
        let mut du_bar = w.to_vec();
        for (d, _) in du_bar.iter_mut().zip(&self.frem).filter(|(_, e)| e.is_some()) {
            *d = 0.0;
        }
        let (mut u, mut p) = (vec![0.0; self.plan.n_eta()], vec![0.0; self.plan.n_theta()]);
        let l = crate::sens::num::vm::Layout::F64;
        if u.len() != g.len()
            || !self.plan.reverse_from(&self.fwd, l, 1, &mut u, &mut p, &du_bar)
            || !u.iter().chain(&p).all(|v| v.is_finite())
        {
            return None;
        }
        for (g, u) in g.iter_mut().zip(&u) {
            *g += u;
        }
        for (at, w) in self.frem.iter().zip(w) {
            let Some((t, e)) = *at else { continue };
            *g.get_mut(e)? += w;
            *p.get_mut(t)? += w;
        }
        Some(p)
    }
}

/// [`exact_obs_grads_into`]'s values alone (`df_deta` left empty) and what pulls weights on
/// them back ([`ObsPull`]). `None` where that has no gradient.
pub fn exact_obs_values_kept(
    model: &CompiledModel, subject: &Subject,
    layout: Option<&crate::stats::stacked_layout::StackedLayout>, theta: &[f64], eta: &[f64],
    rows: &mut Vec<crate::sens::provider::ObsGrad>,
) -> Option<ObsPull> {
    let (eff, _, eta_p, lay) = resolve(model, subject, theta, eta, layout)?;
    let l = crate::sens::num::vm::Layout::F64;
    let (plan, vals, fwd) = plan_forward_in(eff, subject, lay.as_deref(), theta, None, &eta_p, l)?;
    crate::scratch::give(eta_p);
    rows.resize_with(vals.len(), || crate::sens::provider::ObsGrad { f: 0.0, df_deta: Vec::new() });
    let fc = eff.frem_config.as_ref();
    let mut frem = Vec::new();
    for (j, (row, &f)) in rows.iter_mut().zip(&vals).enumerate() {
        row.df_deta.clear();
        row.f = f;
        if let Some(fc) = fc {
            let at = subject.fremtype.get(j).filter(|&&ft| ft != 0);
            let at = at.and_then(|ft| fc.fremtype_to_indices.get(ft)).copied();
            if let Some((t, e)) = at {
                row.f = theta.get(t).copied().unwrap_or(0.0) + eta.get(e).copied().unwrap_or(0.0);
            }
            frem.push(at);
        }
        if !row.f.is_finite() {
            return None;
        }
    }
    Some(ObsPull { plan, fwd, frem })
}

/// Why [`exact_inner_hessian_or_decline`] has no Hessian at a point. Each is a *value*
/// condition at that `(θ, η)` or a shape the caller never builds, none a scope exclusion of a
/// parsed model: the objective the Hessian belongs to is itself repelled (or never asked) there,
/// so a consumer repels too. Where a parameter is itself infinite (`exp(800)`) the objective may
/// still score, at predictions of 0, while the Hessian's reverse has `0·∞`: that point, and a plan
/// defect, take the consumers' finite-difference safety net (`agq::anchor_hessian`,
/// `stats::likelihood`'s non-Gaussian curvature).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum HessianDecline {
    /// `eta` is not the subject's stacked width, or an IOV subject has no layout.
    Width,
    /// A non-Gaussian record without an exact channel (`non_gaussian_terms_supported`).
    NonGaussianUnserved,
    /// The non-Gaussian term repels (sentinel objective) or has a non-finite derivative at
    /// `eta` ([`crate::survival::non_gaussian_eta_jets2`]).
    NonGaussianTerm,
    /// The prediction plan does not serve `eta`: no plan, or a point failure.
    Predictions,
    /// Ω is not positive definite (a non-positive Cholesky diagonal).
    Omega,
    /// The kernel's row is undefined at `eta` (no valid variance), or the Hessian is not finite.
    Kernel,
}

/// The exact conditional Hessian `∇²_η l` at `eta`: the kernel's `l` over a second-order
/// η-dual whose predictions carry `(f, G, Q)` from one canonical recording. The analytic
/// replacement for a finite-difference posterior Hessian. `None` is one of
/// [`HessianDecline`] (see [`exact_inner_hessian_or_decline`]).
pub fn exact_inner_hessian(
    model: &CompiledModel, subject: &Subject, params: &ModelParameters, eta: &[f64],
) -> Option<DMatrix<f64>> {
    exact_inner_hessian_or_decline(model, subject, params, eta).ok()
}

/// [`exact_inner_hessian`] with the reason it has none.
pub fn exact_inner_hessian_or_decline(
    model: &CompiledModel, subject: &Subject, params: &ModelParameters, eta: &[f64],
) -> Result<DMatrix<f64>, HessianDecline> {
    use HessianDecline as D;
    let (model, w, eta, lay) = resolve(model, subject, &params.theta, eta, None).ok_or(D::Width)?;
    // A subject's non-Gaussian records add their term's exact η-Hessian.
    let ng = if subject.obs_records.is_empty() {
        None
    } else {
        if !non_gaussian_terms_supported(model, subject) {
            return Err(D::NonGaussianUnserved);
        }
        Some(
            non_gaussian_eta_hessian(model, subject, &params.theta, &eta[..model.n_eta])
                .ok_or(D::NonGaussianTerm)?,
        )
    };
    // An endpoint-only subject has no Gaussian rows to record.
    let fwd = if subject.observations.is_empty() && !subject.obs_records.is_empty() {
        None
    } else {
        let filter = filter_sigma(&params.sigma.values, &params.residual_correlations);
        let sigma = sde_sigma(model, Some(&filter)).ok_or(D::Predictions)?;
        let lay = lay.as_deref();
        let at = terms::layout1(w);
        Some(
            plan_forward_as(model, subject, lay, &params.theta, sigma, &eta, at, w > 0)
                .ok_or(D::Predictions)?,
        )
    };
    let p = PredLanes::new(fwd.as_ref().map_or(&[][..], |f| f.1.as_slice()), w, false);
    let ctx = LikCtx::new(model, subject, params);
    let so = StackedOmega::by_entry(stacked_chol(model, subject, params, w));
    let omega =
        crate::sens::focei_kernel::OmegaT::from_chol_cached(so.chol.clone()).ok_or(D::Omega)?;
    let pv = ParT::of_with_omega(model, subject, params, omega);
    let (seeds, mut h) =
        agq::hessian_seeds(model, subject, &ctx, &so, &pv, &p, &eta).ok_or(D::Kernel)?;
    let rows = p.rows();
    for a in 0..w {
        for b in 0..w {
            h[(a, b)] += (0..rows).map(|j| seeds[a * rows + j].0 * p.g(j, b)).sum::<f64>();
        }
    }
    let mut h = (&h + h.transpose()) * 0.5;
    if let Some((plan, _, fwd)) = fwd.as_ref().filter(|_| w > 0) {
        let weights: Vec<f64> = seeds[..rows].iter().map(|s| s.1).collect();
        let c = plan.curvature_of(fwd, &weights).ok_or(D::Predictions)?;
        h.iter_mut().zip(&c).for_each(|(h, c)| *h += c);
    }
    if !h.iter().all(|v| v.is_finite()) {
        return Err(D::Kernel);
    }
    if let Some(q) = ng {
        let n = q.nrows();
        let mut blk = h.view_mut((0, 0), (n, n));
        blk += q;
    }
    Ok(h)
}

/// Whether the adjoint's kernels serve a subject's non-Gaussian records: every one has an
/// exact channel (`inner_optimizer::non_gaussian_eta_grad_served`) and the model has no SDE.
/// The terms read BSV η only, so under IOV they occupy the leading block of the stacked
/// `[η, κ]`.
pub fn non_gaussian_terms_supported(model: &CompiledModel, subject: &Subject) -> bool {
    crate::estimation::inner_settings::non_gaussian_eta_grad_served(model, subject)
}

/// `crate::survival::non_gaussian_eta_hessian`, `None` without the `survival` feature.
pub fn non_gaussian_eta_hessian(
    model: &CompiledModel, subject: &Subject, theta: &[f64], eta: &[f64],
) -> Option<DMatrix<f64>> {
    non_gaussian_eta_jets2(model, subject, theta, eta).map(|(_, _, h)| h)
}

/// [`crate::survival::non_gaussian_eta_jets2`], `None` without the `survival` feature.
pub fn non_gaussian_eta_jets2(
    model: &CompiledModel, subject: &Subject, theta: &[f64], eta: &[f64],
) -> Option<(f64, Vec<f64>, DMatrix<f64>)> {
    #[cfg(feature = "survival")]
    return crate::survival::non_gaussian_eta_jets2(model, subject, theta, eta);
    #[cfg(not(feature = "survival"))]
    {
        let _ = (model, subject, theta, eta);
        None
    }
}

/// FOCEI's Gauss–Newton `H̃` at `eta` (the stacked `[η, κ]` under IOV), the kernel's on
/// one tape-free first-order recording, plus a subject's non-Gaussian term's exact
/// η-Hessian over the BSV block: the AGQ grid's `H̃` anchor.
pub fn exact_htilde(
    model: &CompiledModel, subject: &Subject, params: &ModelParameters, eta: &[f64],
) -> Option<DMatrix<f64>> {
    let (model, w, eta, lay) = resolve(model, subject, &params.theta, eta, None)?;
    // A subject's non-Gaussian records add their term's exact η-Hessian, as FOCEI's own
    // objective adds it to `H̃` (`foce_subject_nll_cov_split`).
    let ng = if subject.obs_records.is_empty() {
        if !likelihood_supported(model, subject, params) {
            return None;
        }
        None
    } else {
        if !non_gaussian_terms_supported(model, subject) {
            return None;
        }
        Some(non_gaussian_eta_hessian(model, subject, &params.theta, &eta[..model.n_eta])?)
    };
    // An endpoint-only subject has no Gaussian rows to record.
    let p = if subject.observations.is_empty() && !subject.obs_records.is_empty() {
        PredLanes::new(Vec::new(), w, false)
    } else {
        canonical_jets1(
            model,
            subject,
            lay.as_deref(),
            &params.theta,
            Some(&filter_sigma(&params.sigma.values, &params.residual_correlations)),
            &eta,
        )?
    };
    let ctx = LikCtx::new(model, subject, params);
    let pv = ParT::of_with_omega(
        model,
        subject,
        params,
        crate::sens::focei_kernel::OmegaT::from_chol_cached(stacked_chol(
            model, subject, params, w,
        ))?,
    );
    let (f, g) = p.f_g();
    let ht = crate::sens::focei_kernel::focei_htilde(&ctx, &f, &g, &eta, &pv)?;
    let mut h = DMatrix::from_fn(w, w, |a, b| ht[a][b]);
    if !h.iter().all(|v| v.is_finite()) {
        return None;
    }
    if let Some(q) = ng {
        let n = q.nrows();
        let mut blk = h.view_mut((0, 0), (n, n));
        blk += q;
    }
    Some(h)
}

/// The exact inner gradient `∇_η l` at `eta` (the stacked `[η, κ]` under IOV): the
/// kernel's `inner_grad` on one canonical recording, under the conditional or FOCE's
/// frozen-variance convention (`frozen`, `EbeVariance::Population`). The analytic
/// replacement for an inner finite-difference gradient wherever the recorders serve the
/// subject.
pub fn exact_inner_gradient(
    model: &CompiledModel, subject: &Subject, params: &ModelParameters, eta: &[f64],
    frozen: Option<&[f64]>,
) -> Option<Vec<f64>> {
    exact_inner_gradient_in(model, subject, None, params, eta, frozen)
}

/// [`exact_inner_gradient`] over a caller-built `layout`, as [`exact_obs_grads_in`].
pub fn exact_inner_gradient_in(
    model: &CompiledModel, subject: &Subject,
    layout: Option<&crate::stats::stacked_layout::StackedLayout>, params: &ModelParameters,
    eta: &[f64], frozen: Option<&[f64]>,
) -> Option<Vec<f64>> {
    let (model, w, eta, lay) = resolve(model, subject, &params.theta, eta, layout)?;
    if !likelihood_supported(model, subject, params) {
        return None;
    }
    let p = canonical_jets1(
        model,
        subject,
        lay.as_deref(),
        &params.theta,
        Some(&filter_sigma(&params.sigma.values, &params.residual_correlations)),
        &eta,
    )?;
    let ctx = LikCtx::new(model, subject, params);
    let pv = ParT::of_with_omega(
        model,
        subject,
        params,
        crate::sens::focei_kernel::OmegaT::from_chol_cached(stacked_chol(
            model, subject, params, w,
        ))?,
    );
    let (f, g) = p.f_g();
    let gr = inner_grad(&ctx, &f, &g, &eta, &pv, frozen)?;
    gr.iter().all(|v| v.is_finite()).then_some(gr)
}

/// Ω as the stacked prior's Cholesky factor (`L ⊕ (I_K ⊗ L_IOV)` under IOV), and per
/// packed Ω / Ω_IOV entry its packed index, the stacked positions it fills (one per
/// occasion block for Ω_IOV) and its packing chain (`L_kk` for the log-diagonal).
pub struct StackedOmega {
    pub chol: Vec<Vec<f64>>,
    placed: Vec<(usize, Vec<(usize, usize)>, f64)>,
}

impl StackedOmega {
    /// No prior: for a kernel that scores the data term alone.
    fn empty() -> Self {
        StackedOmega { chol: Vec::new(), placed: Vec::new() }
    }
    /// The factor `chol` alone, each entry a number of its own: a kernel, which is kept while Ω
    /// moves, reads it. (An entry that is not placed is a constant of the kernel.)
    fn by_entry(chol: Vec<Vec<f64>>) -> Self {
        let entries = (0..chol.len()).flat_map(|r| (0..=r).map(move |c| (r, c)));
        let placed = entries.filter(|&(r, c)| chol[r][c] != 0.0);
        let placed = placed.map(|at| (usize::MAX, vec![at], 1.0)).collect();
        StackedOmega { chol, placed }
    }
}

pub fn stacked_omega(
    model: &CompiledModel, subject: &Subject, template: &ModelParameters, params: &ModelParameters,
    active: usize,
) -> StackedOmega {
    stacked_parts(model, subject, Some(template), params, active)
}

/// The stacked prior's Cholesky factor alone ([`stacked_omega`]'s `chol`, without the packed
/// placement the gradient's chain rule reads): for the entries that only score the prior.
pub fn stacked_chol(
    model: &CompiledModel, subject: &Subject, params: &ModelParameters, active: usize,
) -> Vec<Vec<f64>> {
    stacked_parts(model, subject, None, params, active).chol
}

/// [`stacked_omega`], its `placed` entries only when a `template` gives the packed layout.
pub fn stacked_parts(
    model: &CompiledModel, subject: &Subject, template: Option<&ModelParameters>,
    params: &ModelParameters, active: usize,
) -> StackedOmega {
    let (n_eta, omega) = (model.n_eta, &params.omega);
    let seg = template.map(crate::estimation::parameterization::packed_segments);
    let mut chol = vec![vec![0.0; active]; active];
    let mut placed = Vec::new();
    for (e, &(r, c)) in lower_tri_entries(n_eta, omega.diagonal).iter().enumerate() {
        chol[r][c] = omega.chol[(r, c)];
        if let Some(seg) = &seg {
            placed.push((
                seg.omega_start() + e,
                vec![(r, c)],
                if r == c { omega.chol[(r, r)] } else { 1.0 },
            ));
        }
    }
    if let Some(oi) = params.omega_iov.as_ref().filter(|_| model.n_kappa > 0) {
        let nk = model.n_kappa;
        // Under nested levels (#1082) each entry sits once per group of its κs' level, on
        // the compact axes; a pair across two levels is a structural zero, with no leaf.
        let nested = model
            .has_nested_levels()
            .then(|| crate::stats::stacked_layout::StackedLayout::sens_of_cached(model, subject))
            .flatten();
        for (e, &(r, c)) in lower_tri_entries(nk, oi.diagonal).iter().enumerate() {
            let at: Vec<(usize, usize)> = match &nested {
                Some(l) => l.iov_entry_axes(r, c),
                None => (0..(active - n_eta) / nk)
                    .map(|g| {
                        let off = crate::stats::stacked_layout::kappa_offset(n_eta, nk, g);
                        (off + r, off + c)
                    })
                    .collect(),
            };
            if at.is_empty() {
                continue;
            }
            for &(i, j) in &at {
                chol[i][j] = oi.chol[(r, c)];
            }
            if let Some(seg) = &seg {
                placed.push((seg.iov_start() + e, at, if r == c { oi.chol[(r, r)] } else { 1.0 }));
            }
        }
    }
    StackedOmega { chol, placed }
}

/// `tape_params` as a kernel plan's inputs: Ω by its packed Cholesky entries (one leaf per
/// entry, shared across occasion blocks), σ, ρ, the serial ρ
/// and every θ — a plan replays at new values, so nothing parameter-dependent may enter as a
/// constant (a θ the kernel does not read costs nothing: the plan drops it). Ω's inverse and
/// log-determinant are formed from the factor inside the recording ([`param_tr`]).
pub fn param_leaves(
    pv: &ParT<f64>, so: &StackedOmega, inp: &mut kernel::Inputs,
) -> (ParT<kernel::Leaf>, Vec<kernel::Leaf>) {
    use kernel::Leaf;
    let mut lr: Vec<Vec<Leaf>> =
        so.chol.iter().map(|row| row.iter().map(|&x| Leaf::c(x)).collect()).collect();
    let om: Vec<Leaf> = so
        .placed
        .iter()
        .map(|(_, at, _)| {
            let leaf = inp.leaf(so.chol[at[0].0][at[0].1]);
            for &(i, j) in at {
                lr[i][j] = leaf;
            }
            leaf
        })
        .collect();
    let pr = ParT {
        omega: crate::sens::focei_kernel::OmegaT {
            chol: lr,
            inv: Vec::new(),
            log_det: Leaf::c(0.0),
        },
        sigma: pv.sigma.iter().map(|&x| inp.leaf(x)).collect(),
        rho: pv.rho.iter().map(|&x| inp.leaf(x)).collect(),
        serial_rho: pv.serial_rho.map(|x| inp.leaf(x)),
        theta: pv.theta.iter().map(|&x| inp.leaf(x)).collect(),
        ruv_mult: None,
    };
    (pr, om)
}

/// [`param_leaves`]' parameters on the recording: Ω from its factor, and a custom residual
/// magnitude from its compiled programs over the θ leaves.
pub fn param_tr(
    model: &CompiledModel, subject: &Subject, pr: &ParT<kernel::Leaf>, lv: &[kj_tr::Tr],
) -> Option<ParT<kj_tr::Tr>> {
    let t = |l: kernel::Leaf| l.tr(lv);
    let chol: Vec<Vec<kj_tr::Tr>> =
        pr.omega.chol.iter().map(|row| row.iter().map(|&l| t(l)).collect()).collect();
    let theta: Vec<kj_tr::Tr> = pr.theta.iter().map(|&l| t(l)).collect();
    let ruv_mult = match model.ruv_magnitude.as_ref().filter(|rm| rm.is_active()) {
        Some(rm) => Some(
            (0..subject.observations.len())
                .map(|j| rm.eval_subject_obs_g(&model.error_spec, subject, j, &theta))
                .collect::<Option<Vec<_>>>()?,
        ),
        None => None,
    };
    Some(ParT {
        omega: crate::sens::focei_kernel::OmegaT::from_chol(chol)?,
        sigma: pr.sigma.iter().map(|&l| t(l)).collect(),
        rho: pr.rho.iter().map(|&l| t(l)).collect(),
        serial_rho: pr.serial_rho.map(t),
        theta,
        ruv_mult,
    })
}

/// `ng_tape_inputs` as a kernel plan's inputs, padded with constants to the stacked `width`
/// (the term reads the leading BSV block).
pub fn ng_leaves(
    width: usize, j: &NgJets, inp: &mut kernel::Inputs,
) -> crate::sens::focei_kernel::NonGauss<kernel::Leaf> {
    use kernel::Leaf;
    let n = j.g.len();
    let q = inp.leaf(j.q);
    let g: Vec<Leaf> =
        (0..width).map(|k| if k < n { inp.leaf(j.g[k]) } else { Leaf::c(0.0) }).collect();
    let mut h = vec![vec![Leaf::c(0.0); width]; width];
    for k in 0..n {
        for l in 0..=k {
            let x = inp.leaf(j.h[k][l]);
            h[k][l] = x;
            h[l][k] = x;
        }
    }
    crate::sens::focei_kernel::NonGauss { q, g, h }
}

/// [`ng_leaves`] on the recording.
pub fn ng_tr(
    n: &crate::sens::focei_kernel::NonGauss<kernel::Leaf>, lv: &[kj_tr::Tr],
) -> crate::sens::focei_kernel::NonGauss<kj_tr::Tr> {
    crate::sens::focei_kernel::NonGauss {
        q: n.q.tr(lv),
        g: n.g.iter().map(|l| l.tr(lv)).collect(),
        h: n.h.iter().map(|r| r.iter().map(|l| l.tr(lv)).collect()).collect(),
    }
}

/// The packed gradient `[θ, Ω, σ, Ω_IOV, ρ]` from `∂Ψ/∂θ` through the predictions
/// (`theta_adj`, per θ, then per σ for an SDE subject's variance rows) and the kernel inputs' adjoints (`psi_of`), through each block's
/// packing chain.
#[allow(clippy::too_many_arguments)]
pub fn packed_gradient(
    model: &CompiledModel, template: &ModelParameters, params: &ModelParameters, len: usize,
    theta_adj: &[f64], psi_of: &dyn Fn(kernel::Leaf) -> f64, pr: &ParT<kernel::Leaf>,
    om: &[kernel::Leaf], so: &StackedOmega, pv: &ParT<f64>,
) -> Vec<f64> {
    let theta = &params.theta;
    let seg = crate::estimation::parameterization::packed_segments(template);
    let chain =
        |m: usize| crate::estimation::sens_outer_gradient::theta_dx_chain(template, theta, m);
    let mut out = vec![0.0; len];
    // θ through the predictions, and directly (FREM rows, serial ρ); then, for an SDE subject,
    // σ through the EKF's variance rows (the adjoints after θ's).
    for (m, &a) in theta_adj.iter().take(theta.len()).enumerate() {
        out[m] += a * chain(m);
    }
    add_sigma_rho_adjoint(
        template,
        params,
        &theta_adj[theta.len().min(theta_adj.len())..],
        &mut out,
    );
    for (m, &leaf) in pr.theta.iter().enumerate() {
        if leaf.i.is_some() {
            out[m] += psi_of(leaf) * chain(m);
        }
    }
    if let (Some(serial), Some(leaf)) = (model.residual_serial.as_ref(), pr.serial_rho) {
        out[serial.rho_theta] += psi_of(leaf) * chain(serial.rho_theta);
    }
    // Ω and Ω_IOV: packed diagonal `ln L_kk`, off-diagonal `L_rc`.
    for ((idx, _, ch), &leaf) in so.placed.iter().zip(om) {
        out[*idx] = psi_of(leaf) * ch;
    }
    // σ (log), ρ (Fisher z).
    for (k, &leaf) in pr.sigma.iter().enumerate() {
        out[seg.sigma_start() + k] += psi_of(leaf) * params.sigma.values[k];
    }
    let rho_start = crate::estimation::parameterization::rho_packed_start(template);
    for (k, &leaf) in pr.rho.iter().enumerate() {
        out[rho_start + k] +=
            psi_of(leaf) * crate::estimation::parameterization::rho_chain(pv.rho[k]);
    }
    out
}

/// A subject's non-Gaussian term at `η` (θ fixed) with its η-derivatives to third order —
/// what the FOCE/FOCEI adjoint needs of it: `q`, `∇q` and `∇²q` enter the objective, and
/// their η-derivatives (`∇²q`, `∇³q`) the mode system `H w = ∇_η F`. From one evaluation on
/// its compiled plan.
pub(super) struct NgJets {
    q: f64,
    g: Vec<f64>,
    h: Vec<Vec<f64>>,
    t: NgThird,
}

/// The third order of [`NgJets`], which every consumer only contracts
/// ([`NgJets::contract_t`]): the full tensor, or the term's plan with its kept second-order
/// forward, whose reverse seeded on the `∇²q` lanes is the contraction (#2786).
pub(super) enum NgThird {
    Full(Vec<Vec<Vec<f64>>>),
    #[cfg(feature = "survival")]
    Planned(
        std::sync::Arc<crate::parser::model_parser::rhs_regcode::kernel_jit::Plan>,
        crate::parser::model_parser::rhs_regcode::kernel_jit::Fwd,
    ),
}

impl NgJets {
    /// The term to second order, its third never read (`η̂` held).
    fn to_second(q: f64, g: &[f64], h: &DMatrix<f64>) -> Self {
        let n = g.len();
        NgJets {
            q,
            g: g.to_vec(),
            h: (0..n).map(|k| (0..n).map(|l| h[(k, l)]).collect()).collect(),
            t: NgThird::Full(Vec::new()),
        }
    }

    /// `Σ_{k≥l} a_h[k][l]·∂³q/∂η_k∂η_l∂η_m` for every `m`.
    fn contract_t(&self, a_h: &[Vec<f64>]) -> Option<Vec<f64>> {
        let n = self.g.len();
        match &self.t {
            NgThird::Full(t) => Some(
                (0..n)
                    .map(|m| {
                        let mut acc = 0.0;
                        for k in 0..n {
                            for l in 0..=k {
                                acc += a_h[k][l] * t[k][l][m];
                            }
                        }
                        acc
                    })
                    .collect(),
            ),
            #[cfg(feature = "survival")]
            NgThird::Planned(plan, fwd) => terms::contract_hessian_lanes(plan, fwd, n, a_h),
        }
    }
}

#[cfg(not(feature = "survival"))]
pub fn ng_jets3(_: &CompiledModel, _: &Subject, _: &[f64], _: &[f64]) -> Option<NgJets> {
    None
}

#[cfg(feature = "survival")]
pub fn ng_jets3(
    model: &CompiledModel, subject: &Subject, theta: &[f64], eta: &[f64],
) -> Option<NgJets> {
    // The subject's compiled term (#2786): a forward and one multi-seed reverse.
    terms::non_gaussian_jets3_planned(model, subject, theta, eta)
}

/// The adjoints `(a_q, a_g, a_h)` of `ng_tape_inputs`' inputs, `a_h[k][l]` for `k ≥ l`.
pub fn ng_adjoints<H: Copy>(
    ngr: &crate::sens::focei_kernel::NonGauss<H>, n: usize, adj: impl Fn(H) -> f64,
) -> (f64, Vec<f64>, Vec<Vec<f64>>) {
    let a_g = (0..n).map(|k| adj(ngr.g[k])).collect();
    let a_h = (0..n)
        .map(|k| (0..n).map(|l| if l <= k { adj(ngr.h[k][l]) } else { 0.0 }).collect())
        .collect();
    (adj(ngr.q), a_g, a_h)
}

/// `∂/∂η_m` of the term's tape inputs contracted with their adjoints:
/// `a_q·∂_m q + Σ_k a_g,k·∂²_km q + Σ_{k≥l} a_h,kl·∂³_klm q`, from the third-order jets.
pub fn ng_eta_contraction<H: Copy>(
    j: &NgJets, ngr: &crate::sens::focei_kernel::NonGauss<H>, adj: impl Fn(H) -> f64,
) -> Option<Vec<f64>> {
    let n = j.g.len();
    let (a_q, a_g, a_h) = ng_adjoints(ngr, n, adj);
    let third =
        if a_h.iter().flatten().any(|&a| a != 0.0) { j.contract_t(&a_h)? } else { vec![0.0; n] };
    Some(
        (0..n)
            .map(|m| {
                let mut acc = a_q * j.g[m];
                for k in 0..n {
                    acc += a_g[k] * j.h[k][m];
                }
                acc + third[m]
            })
            .collect(),
    )
}

/// One contribution to [`ng_theta_adjoint`]: the term at `eta` (the BSV η), weighted by the
/// adjoints of its value (`a_q`), η-gradient (`a_g`) and symmetric η-Hessian (`a_h[k][l]`,
/// read for `k ≥ l`). Empty `a_g`/`a_h` weight the value alone.
// Without `survival` the stub ignores its parts: the seeds are built, never read.
#[cfg_attr(not(feature = "survival"), allow(dead_code))]
pub struct NgSeed<'a> {
    eta: &'a [f64],
    a_q: f64,
    a_g: &'a [f64],
    a_h: &'a [Vec<f64>],
}

/// `Σ_parts ∂/∂θ [a_q·q + Σ_k a_g,k·∂_k q + Σ_{k≥l} a_h,kl·∂²_kl q]` at each part's `eta`: the
/// non-Gaussian term's share of an adjoint's θ block, from the term's plan's reverses (#2786).
/// `None` where the term does not record, or on a non-finite result.
#[cfg(feature = "survival")]
pub fn ng_theta_adjoint(
    model: &CompiledModel, subject: &Subject, theta: &[f64], parts: &[NgSeed<'_>],
) -> Option<Vec<f64>> {
    terms::non_gaussian_theta_adjoint_planned(model, subject, theta, parts)
}

/// [`ng_theta_adjoint`] for several seeds at one `eta`: the term's θ-block contraction for
/// each `(a_q, a_g, a_h)`, one forward and one multi-seed reverse of the term's plan.
#[cfg(feature = "survival")]
#[allow(clippy::type_complexity)]
pub fn ng_theta_adjoint_seeds(
    model: &CompiledModel, subject: &Subject, theta: &[f64], eta: &[f64],
    seeds: &[(f64, Vec<f64>, Vec<Vec<f64>>)],
) -> Option<Vec<Vec<f64>>> {
    let by_ref: Vec<(f64, &[f64], &[Vec<f64>])> =
        seeds.iter().map(|(a_q, a_g, a_h)| (*a_q, a_g.as_slice(), a_h.as_slice())).collect();
    terms::non_gaussian_theta_seeds_planned(model, subject, theta, eta, &by_ref)
}

#[cfg(not(feature = "survival"))]
#[allow(clippy::type_complexity)]
pub fn ng_theta_adjoint_seeds(
    _: &CompiledModel, _: &Subject, _: &[f64], _: &[f64], _: &[(f64, Vec<f64>, Vec<Vec<f64>>)],
) -> Option<Vec<Vec<f64>>> {
    None
}

#[cfg(not(feature = "survival"))]
pub fn ng_theta_adjoint(
    _: &CompiledModel, _: &Subject, _: &[f64], _: &[NgSeed<'_>],
) -> Option<Vec<f64>> {
    None
}

/// A subject's non-Gaussian data term `q(θ, η)` (TTE, binary and CTMM summed, 1×) and its exact
/// gradients in the BSV η and in θ: one forward of the term's plan and one reverse. Zeros for a
/// subject with no non-Gaussian records; `None` when a record has no exact channel or on a
/// non-finite result.
#[cfg_attr(not(feature = "survival"), allow(unused_variables))]
pub fn non_gaussian_score(
    model: &CompiledModel, subject: &Subject, theta: &[f64], eta: &[f64],
) -> Option<(f64, Vec<f64>, Vec<f64>)> {
    if subject.obs_records.is_empty() {
        return Some((0.0, vec![0.0; eta.len()], vec![0.0; theta.len()]));
    }
    #[cfg(feature = "survival")]
    {
        terms::non_gaussian_score_planned(model, subject, theta, eta).filter(|(q, u, p)| {
            q.is_finite()
                && *q < crate::survival::REPEL_SENTINEL_FLOOR
                && u.iter().chain(p).all(|v| v.is_finite())
        })
    }
    #[cfg(not(feature = "survival"))]
    None
}

/// [`non_gaussian_score`]'s value and θ-gradient.
pub fn non_gaussian_theta_score(
    model: &CompiledModel, subject: &Subject, theta: &[f64], eta: &[f64],
) -> Option<(f64, Vec<f64>)> {
    non_gaussian_score(model, subject, theta, eta).map(|(q, _, p)| (q, p))
}

#[allow(clippy::too_many_arguments)]
pub fn run(
    model: &CompiledModel, pop_model: &CompiledModel, subject: &Subject,
    lay: Option<&crate::stats::stacked_layout::StackedLayout>, template: &ModelParameters,
    params: &ModelParameters, x: &[f64], eta: &[f64], interaction: bool,
    mut eta_dx: Option<&mut ModeOut>,
) -> Option<Vec<f64>> {
    let theta = &params.theta;
    let n = eta.len();

    // ---- 1. forward: the subject's plan at the first-order layout ---------------------
    // Its forward gives the predictions with their η-tangents; its reverse (step 2) gives
    // every η- and θ-derivative through them, the η-Hessian of `f` only ever contracted
    // with an adjoint of `G`, never formed. An endpoint-only subject has no prediction rows.
    let n_obs = subject.observations.len();
    let fl = terms::layout1(n);
    let planned = if n_obs == 0 || model.is_sde() {
        None
    } else {
        Some(plan_forward(model, subject, lay, theta, eta, fl)?)
    };
    // An SDE subject's rows are its filter's, a plan of their own (θ then σ): the predictions
    // then the variances (the kernel's rows `0..2·n_obs`, #1285), whose adjoints step 4
    // reverses to θ and σ.
    let planned_p = if n_obs > 0 && model.is_sde() {
        Some(plan_forward_in(
            model,
            subject,
            lay,
            theta,
            Some(&filter_sigma(&params.sigma.values, &params.residual_correlations)),
            eta,
            fl,
        )?)
    } else {
        None
    };
    let preds = PredLanes::new(
        planned.iter().chain(&planned_p).flat_map(|p| p.1.iter().copied()).collect::<Vec<f64>>(),
        n,
        false,
    );
    let n_rows = preds.rows();
    // A subject's non-Gaussian records (TTE, binary, CTMM): the term and its η-derivatives
    // to third order, for every step below. It reads BSV η only, so under IOV it lives on the
    // stacked system's leading block (the jets pad past it).
    let n_bsv = model.n_eta;
    let ng = if subject.obs_records.is_empty() {
        None
    } else {
        Some(ng_jets3(model, subject, theta, &eta[..n_bsv])?)
    };
    // FOCE scores R⁰ at the population prediction f(η = 0): the population model's plan
    // there, values only, its forward kept for step 4's reverse. Beside a non-Gaussian term
    // production's objective takes the conditional variance, but the EBE is still the
    // frozen-variance inner objective's stationary point (#1722), so `∇_η l` reads this
    // point either way.
    let planned_pop = if n_obs > 0 && !interaction && model.has_f_dependent_variance() {
        let zeros = vec![0.0; n];
        let f64l = crate::sens::num::vm::Layout::F64;
        Some(plan_forward(pop_model, subject, lay, theta, &zeros, f64l)?)
    } else {
        None
    };

    // ---- 2. F and ∇_η l from the kernel plan, one (1 + N)-lane reverse ---------------------
    // Every derivative below is a combination of this sweep's input adjoints: `∇_η F` and
    // `H = ∂(∇_η l)/∂η` through the predictions (one walk back through their plans, which runs
    // `F`'s reverse and the curvature sweep of every `(∇_η l)_o`; f_pop does not depend on η), and
    // Ψ = F − wᵀ∇_η l and the mode-response rows as fixed linear combinations of the lanes.
    let ctx = LikCtx::new(model, subject, params);
    let so = stacked_omega(model, subject, template, params, n);
    let pv = ParT::of_with_omega(
        model,
        subject,
        params,
        crate::sens::focei_kernel::OmegaT::from_chol_cached(so.chol.clone())?,
    );
    let f: Vec<f64> = (0..n_rows).map(|j| preds.v(j)).collect();
    let g = |j: usize, k: usize| preds.g(j, k);
    let at = ObjectiveAt {
        ctx: &ctx,
        so: &so,
        pv: &pv,
        interaction,
        f: &f,
        g: &g,
        eta,
        fpop: planned_pop.as_ref().map(|(_, v, _)| v.as_slice()),
        ng: ng.as_ref(),
    };
    let kr = objective_plan::objective_run(0, model, subject, &at, true)?;
    let ObjectiveRun { f: fr, fpop: pr0, eta: er, pr, om, ng: ng_r, base, .. } = &kr;
    // `(∇_η l)_k`.
    let grad_val = |k: usize| kr.grad_l[k];
    let ba = |o: usize, x: kernel::Leaf| x.adj(&base[o]);
    // Every lane's adjoints of the predictions through their plans
    // (`gradient_and_curvature_rows`): per lane its η-derivative (value lanes of η's slots) and its θ
    // (then an SDE's σ) derivative, which step 4 combines per output.
    let n_sigma = match planned_p {
        Some(_) => params.sigma.values.len() + params.residual_correlations.len(),
        None => 0,
    };
    let n_lanes = 1 + n;
    let mut pred_eta = vec![vec![0.0; n]; n_lanes];
    let mut pred_theta = vec![vec![0.0; theta.len() + n_sigma]; n_lanes];
    let mut row0 = 0;
    for (plan, _, fwd) in [planned.as_ref(), planned_p.as_ref()].into_iter().flatten() {
        let rows = plan.n_out();
        let l = fl.lanes();
        let w = rows * l;
        let mut du_bar = vec![0.0; w];
        for j in 0..rows {
            du_bar[j * l] = ba(0, fr[row0 + j]);
            for k in 0..n {
                du_bar[j * l + 1 + k] = kr.g_bar[(row0 + j) * n + k];
            }
        }
        let np = plan.n_theta();
        let (u_bar, p_bar, rev) = gradient_and_curvature_rows(plan, fwd, n, du_bar, |o, j| {
            (ba(1 + o, fr[row0 + j]), kr.s[row0 + j])
        })?;
        for (k, d) in pred_eta[0].iter_mut().enumerate() {
            *d += u_bar[k * l];
        }
        for (j, t) in pred_theta[0].iter_mut().take(np).enumerate() {
            *t += p_bar[j * l];
        }
        for o in 0..n {
            for (k, d) in pred_eta[1 + o].iter_mut().enumerate() {
                *d += rev.eta(o, k);
            }
            for (j, t) in pred_theta[1 + o].iter_mut().take(np).enumerate() {
                *t += rev.theta(o, j);
            }
        }
        row0 += rows;
    }
    // Lane `o`'s total η-gradient (0: F, 1 + k: (∇_η l)_k).
    let d_eta = |o: usize| -> Option<Vec<f64>> {
        let mut d: Vec<f64> = er.iter().map(|&l| ba(o, l)).collect();
        for (dm, p) in d.iter_mut().zip(&pred_eta[o]) {
            *dm += p;
        }
        if let (Some(j), Some(ngr)) = (ng.as_ref(), ng_r.as_ref()) {
            for (dm, c) in d.iter_mut().zip(ng_eta_contraction(j, ngr, |x| ba(o, x))?) {
                *dm += c;
            }
        }
        Some(d)
    };
    let grad_f = DVector::from_column_slice(&d_eta(0)?);
    let rows: Vec<Vec<f64>> = (0..n).map(|k| d_eta(1 + k)).collect::<Option<_>>()?;
    let h = DMatrix::from_fn(n, n, |k, m| 0.5 * (rows[k][m] + rows[m][k]));
    let grad_l: Vec<f64> = (0..n).map(grad_val).collect();
    let fz = if interaction { None } else { planned_pop.as_ref().map(|(_, v, _)| v.clone()) };
    let Some(w) = mode_solve(&h, &grad_f, &grad_l, || {
        let mut g =
            inner_search_gradient(model, subject, lay, theta, eta, &ctx, &pv, fz.as_deref())?;
        if let Some(j) = ng.as_ref() {
            for (gk, qk) in g.iter_mut().zip(&j.g) {
                *gk += qk;
            }
        }
        Some(g)
    }) else {
        if let Some(o) = eta_dx {
            o.mode_system_declined = true;
            o.polish = polish_proposal(&h, &grad_l);
        }
        return None;
    };
    if let Some(o) = eta_dx.as_deref_mut().filter(|o| o.polishing) {
        o.polish = polish_proposal(&h, &grad_l).filter(|p| !(p.gn <= POLISH_TARGET_TOL));
        o.objective = Some(kr.value);
    }

    // ---- 3. Ψ = F − wᵀ∇_η l and (with the mode response) its rows, from the lanes -----
    // Row `r` is `y_r = Σ_k Z_rk (∇_η l)_k`, `Z = H⁻¹`, so `dη̂_r/dx = −∂y_r/∂x` (`Z` held
    // constant: `H` is the derivative of `∇_η l` at the mode): one lane per random effect of
    // the stacked `[η, κ]` system. Ψ in lane 0.
    let mut coefs: Vec<Vec<f64>> = vec![std::iter::once(1.0).chain(w.iter().map(|x| -x)).collect()];
    if eta_dx.as_ref().is_some_and(|o| o.want_dx) {
        coefs.extend(eta_dx_coefs(&h));
    }
    let n_outs = coefs.len();
    // Each output's adjoint row: its combination of the kernel outputs' rows.
    // Combined per leaf, at the leaves that are read: most of a recording's inputs are not.
    let row_at =
        |o: usize, i: usize| -> f64 { coefs[o].iter().zip(base).map(|(a, r)| a * r[i]).sum() };
    #[cfg(any(test, feature = "test-support"))]
    if n_outs > 1 && FAIL_RESPONSE_LANES.with(|f| f.get()) {
        return None;
    }
    let out_adj = |o: usize, x: kernel::Leaf| -> f64 { x.adj_with(|i| row_at(o, i)) };
    let psi_of = |x: kernel::Leaf| out_adj(0, x);

    // ---- 4. the outputs' θ-derivatives: through the predictions, step 2's per-lane ------
    // derivatives combined; FOCE's population prediction and the non-Gaussian term below.
    let mut lane_theta: Vec<Vec<f64>> = coefs
        .iter()
        .map(|c| {
            (0..theta.len() + n_sigma)
                .map(|i| c.iter().zip(&pred_theta).map(|(a, t)| a * t[i]).sum())
                .collect()
        })
        .collect();
    // FOCE's population prediction: its adjoints through its plan at η = 0, values only.
    if let (Some((pp, _, pf)), Some(p0)) = (planned_pop.as_ref(), pr0.as_ref()) {
        let f64l = crate::sens::num::vm::Layout::F64;
        let no = n_outs;
        let mut du_bar = vec![0.0; no * n_obs];
        for o in 0..no {
            for (j, &x) in p0.iter().enumerate() {
                du_bar[o * n_obs + j] = out_adj(o, x);
            }
        }
        let nt = theta.len();
        let mut u_bar = vec![0.0; no * n];
        let mut p_bar = vec![0.0; no * nt];
        if !pp.reverse_from(pf, f64l, no, &mut u_bar, &mut p_bar, &du_bar) {
            return None;
        }
        for (o, ta) in lane_theta.iter_mut().enumerate() {
            for (t, &d) in ta.iter_mut().zip(&p_bar[o * nt..(o + 1) * nt]) {
                *t += d;
            }
        }
    }
    // The non-Gaussian term's θ block for every output: one recording of the term at η̂,
    // swept per seed.
    if let Some(ngr) = ng_r.as_ref() {
        let n = n_bsv;
        let seeds: Vec<_> =
            (0..n_outs).map(|o| ng_adjoints(ngr, n, |x: kernel::Leaf| out_adj(o, x))).collect();
        let d = if seeds.len() == 1 {
            let (a_q, a_g, a_h) = &seeds[0];
            let part = NgSeed { eta: &eta[..n], a_q: *a_q, a_g, a_h };
            vec![ng_theta_adjoint(model, subject, theta, &[part])?]
        } else {
            ng_theta_adjoint_seeds(model, subject, theta, &eta[..n], &seeds)?
        };
        for (ta, d) in lane_theta.iter_mut().zip(d) {
            for (t, dv) in ta.iter_mut().zip(d) {
                *t += dv;
            }
        }
    }
    let out = packed_gradient(
        model,
        template,
        params,
        x.len(),
        &lane_theta[0],
        &psi_of,
        pr,
        om,
        &so,
        &pv,
    );
    if n_outs > 1 {
        // ---- 5. the mode response from the same sweeps ------------------------------------
        let n_rows = n_outs - 1;
        let mut cols = vec![DVector::<f64>::zeros(n_rows); x.len()];
        for r in 0..n_rows {
            let of = |x: kernel::Leaf| out_adj(r + 1, x);
            let row = packed_gradient(
                model,
                template,
                params,
                x.len(),
                &lane_theta[r + 1],
                &of,
                pr,
                om,
                &so,
                &pv,
            );
            for (c, v) in cols.iter_mut().zip(row) {
                c[r] = -v;
            }
        }
        let ok = cols.iter().all(|c| c.iter().all(|v| v.is_finite()));
        if let Some(o) = eta_dx {
            o.eta_dx = ok.then_some(cols);
        }
    }
    Some(out)
}

#[cfg(any(test, feature = "test-support"))]
thread_local! {
    /// Test switch: sweep the quadrature's Ψ on its own, as before the fused read.
    pub static PSI_SWEEP_UNFUSED: std::cell::Cell<bool> =
        const { std::cell::Cell::new(false) };
    /// Quadrature gradients that read Ψ's θ adjoint off A's and the response rows'.
    pub static PSI_FUSED_HITS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

/// What a gradient pass can also hand back about the subject's mode, from its own recording
/// (#2549): the exact mode response `dη̂/dx` (the EBE warm-start predictor's Jacobian) and,
/// under the quadrature, the exact inner Hessian `∇²_η l` at the mode, which the quadrature
/// objective's anchor and the next warm inner solve's seed would otherwise each recompute.
#[derive(Debug, Default)]
pub struct ModeOut {
    /// Form the mode response.
    pub want_dx: bool,
    /// Hand back the exact inner Hessian (quadrature objectives only).
    pub want_hessian: bool,
    pub eta_dx: Option<Vec<DVector<f64>>>,
    pub hessian: Option<DMatrix<f64>>,
    /// The FOCE/FOCEI pass declined at its mode system `H w = ∇_η F` ([`mode_solve`]): `H`
    /// singular at `η̂`, or indefinite at an `η̂` that is not stationary. Any other decline
    /// (scope, a failed or non-finite recording) leaves it `false` (#2713). Reset at the
    /// start of every pass; [`Self::clear`] keeps it.
    pub mode_system_declined: bool,
    /// What a mode-system decline hands the polish loop in [`adjoint_gradient`]: the damped
    /// Newton step from the `η̂` the pass declined at, and that `η̂`'s `‖∇_η l‖∞`. Cleared
    /// at the start of every pass, like `mode_system_declined`.
    pub polish: Option<PolishStep>,
    /// Set by [`polish_mode`] while it walks to the mode: a pass that is served at an `η̂`
    /// still above [`POLISH_TARGET_TOL`] (a definite `H` takes no stationarity gate) also
    /// hands back its step, so the walk goes on to the mode.
    pub polishing: bool,
    /// After a polish ([`polish_mode`]): the `η̂` (in the pass's stacked layout) the returned
    /// gradient is taken at, and the pass's objective `F` there. The objective the optimizer
    /// sees must be evaluated at this `η̂`, not at the one the pass was handed, or the
    /// gradient differentiates a different function.
    pub eta_polished: Option<Vec<f64>>,
    pub objective: Option<f64>,
}

impl ModeOut {
    /// Drop the products, keeping what is wanted.
    pub fn clear(&mut self) {
        self.eta_dx = None;
        self.hessian = None;
        self.eta_polished = None;
    }
}

#[cfg(any(test, feature = "test-support"))]
thread_local! {
    /// Test hook: fail [`run`] whenever it carries mode-response lanes, as a non-finite row
    /// adjoint would, to pin that the gradient survives a failed response.
    pub static FAIL_RESPONSE_LANES: std::cell::Cell<bool> =
        const { std::cell::Cell::new(false) };
}

/// The mode response's rows (step 3 of [`run`]): `y_r = Σ_k Z_rk g_k`, `Z = H⁻¹`, one per
/// random effect, as coefficients over the lanes `[F, g_0, …, g_{n−1}]`. Empty when `H` is
/// singular.
pub fn eta_dx_coefs(h: &DMatrix<f64>) -> Vec<Vec<f64>> {
    let n_act = h.nrows();
    let rhs = DMatrix::<f64>::identity(n_act, n_act);
    let z = match h.clone().cholesky() {
        Some(c) => Some(c.solve(&rhs)),
        None => h.clone().lu().solve(&rhs),
    };
    // `H` symmetric: column `r` of `H⁻¹E` is row `r` of `H⁻¹`.
    let Some(z) = z.filter(|z| z.iter().all(|v| v.is_finite())) else {
        return Vec::new();
    };
    // Over [`run`]'s base lanes `[F, (∇_η l)_0, …]`.
    (0..n_act)
        .map(|r| {
            let mut c = vec![0.0; 1 + n_act];
            for k in 0..n_act {
                c[1 + k] = z[(k, r)];
            }
            c
        })
        .collect()
}

/// The anchor's Cholesky factor, by production's rule (`agq::agq_proposal`, #2538): `H_a`
/// itself when it is positive-definite, so one node is the Laplace approximation
/// `l(η̂) + ½log|H_a|` exactly; else `H_a` with the jitter `H_ii += max(10⁻⁶|H_ii|, 10⁻¹⁰)`
/// (`build_proposal`); else the prior precision `Ω⁻¹`. Branches on values only, so the
/// tape differentiates whichever objective production evaluated.
pub fn factor_anchor<T: crate::sens::num::PkNum>(
    h: &mut [Vec<T>], omega_inv: &[Vec<T>],
) -> Option<Vec<Vec<T>>> {
    if let Some(l) = crate::sens::focei_kernel::chol(h) {
        return Some(l);
    }
    for (i, row) in h.iter_mut().enumerate() {
        let d = row[i];
        row[i] = if (T::from_f64(1e-6) * d.abs()).br_cmp_c(crate::sens::num::BranchCmp::Gt, 1e-10) {
            d + T::from_f64(1e-6) * d.abs()
        } else {
            d + T::from_f64(1e-10)
        };
    }
    crate::sens::focei_kernel::chol(h).or_else(|| crate::sens::focei_kernel::chol(omega_inv))
}

/// Exact AGQ subject gradient by the adjoint method — `n_agq` Gauss–Hermite nodes per
/// dimension around the conditional mode `η̂`, scaled by the exact Hessian (`exact`; one
/// node is Laplace) or FOCEI's Gauss–Newton `H̃`.
///
/// Production's objective (`agq_subject_evaluate`) is
///
/// ```text
///   A = (d/2)·ln π + ½·log|H_reg| − LSE_j[c_j − l(b_j)],   b_j = η̂ + √2·L⁻ᵀz_j,
/// ```
///
/// with `H_reg = H_a + jitter` the regularised anchor and `L = chol(H_reg)`; one node is
/// `l(η̂) + ½log|H_reg|`. The node predictions enter as `f_j + G_j·(b − b_j)`, so the grid's
/// movement with `x` and `η̂` (through `H_a`) is differentiated through the kernel plan, the
/// hand-written grid response is not needed. `Ψ = A − wᵀ∇_η l(η̂)`, `w = H⁻¹∇_η̂A` with
/// `H` the exact inner Hessian, and `dA/dx = ∂ₓΨ`.
///
/// Under the exact anchor the second-order sensitivities `Q = ∂²f/∂η²` at `η̂` enter only
/// through `H_a = Σ_j (∂l/∂f_j)·Q_j + …`; the plan's forward is kept at the second-order
/// layout there and its reverse is seeded with the adjoints of `Q` (see `ode_adjoint_agq.rs`),
/// so `Q` itself is never formed. The Gauss–Newton anchor reads no `Q`, so its forward is
/// first order.
#[allow(clippy::too_many_arguments)]
pub fn run_agq(
    model: &CompiledModel, subject: &Subject,
    lay: Option<&crate::stats::stacked_layout::StackedLayout>, template: &ModelParameters,
    params: &ModelParameters, x: &[f64], eta: &[f64], n_agq: usize, exact: bool, held: bool,
    mut eta_dx: Option<&mut ModeOut>,
) -> Option<Vec<f64>> {
    let not_served = std::cell::Cell::new(false);
    let r = run_agq_via(
        model,
        subject,
        lay,
        template,
        params,
        x,
        eta,
        n_agq,
        exact,
        held,
        eta_dx.as_deref_mut(),
        contracted_route(),
        &not_served,
    );
    // A contracted kernel (the Hessian's reverse, the row weights, the contracted forward or
    // reverse) did not serve, where the full second-order layout may: take it once, rather than
    // lose the exact gradient. Not a cost gate: the contracted route is the route.
    #[cfg(any(test, feature = "test-support"))]
    if r.is_some() && exact && contracted_route() && !subject.observations.is_empty() {
        CONTRACTED_RUNS.with(|c| c.set(c.get() + 1));
    }
    if r.is_none() && not_served.get() {
        #[cfg(any(test, feature = "test-support"))]
        CONTRACTED_RETRIES.with(|c| c.set(c.get() + 1));
        return run_agq_via(
            model,
            subject,
            lay,
            template,
            params,
            x,
            eta,
            n_agq,
            exact,
            held,
            eta_dx,
            false,
            &not_served,
        );
    }
    r
}

/// [`run_agq`] over one second-order route: with `contracted_ok` the exact anchor takes the
/// contracted route, else the full layout. `not_served` records that a contracted kernel did not
/// serve, the one failure the full layout may not share (any other — no mode, an undefined
/// objective — is the subject's own).
#[allow(clippy::too_many_arguments)]
fn run_agq_via(
    model: &CompiledModel, subject: &Subject,
    lay: Option<&crate::stats::stacked_layout::StackedLayout>, template: &ModelParameters,
    params: &ModelParameters, x: &[f64], eta: &[f64], n_agq: usize, exact: bool, held: bool,
    eta_dx: Option<&mut ModeOut>, contracted_ok: bool, not_served: &std::cell::Cell<bool>,
) -> Option<Vec<f64>> {
    let theta = &params.theta;
    let ctx = LikCtx::new(model, subject, params);
    let so = stacked_omega(model, subject, template, params, eta.len());
    let pv = ParT::of_with_omega(
        model,
        subject,
        params,
        crate::sens::focei_kernel::OmegaT::from_chol_cached(so.chol.clone())?,
    );
    let n = eta.len();

    // ---- 1. values at η̂ (the plan's second-order forward): f, G, Q; the exact H and the
    // anchor. An endpoint-only subject has no Gaussian rows to record.
    let n_obs = subject.observations.len();
    // The exact anchor differentiates through `H`, whose second-order content `Σⱼ ½ℓⱼ′·Qⱼ`
    // the contracted route never forms as `Q` (design: `ode_adjoint_agq.rs`): it runs first
    // order, takes `H` from one curvature sweep and contracts `Q` with `W` in one
    // contracted forward. The full second-order layout, which forms `Q`, is the test oracle
    // (`ExactRoute::Layout2`) and the fallback of a kernel that did not serve; a subject with no
    // prediction rows has no `Q`. The Gauss-Newton anchor never reads
    // `Q`: it runs first order and `agq_planned` contracts the exact inner Hessian by reverse.
    let contracted = exact && contracted_ok && n_obs > 0;
    #[cfg(any(test, feature = "test-support"))]
    if contracted && EXACT_ROUTE.with(std::cell::Cell::get) == ExactRoute::Declines {
        not_served.set(true);
        return None;
    }
    let lay_mode = if exact && !contracted { terms::layout2(n) } else { terms::layout1(n) };
    let p1 = if n_obs == 0 || model.is_sde() {
        None
    } else {
        Some(plan_forward(model, subject, lay, theta, eta, lay_mode)?)
    };
    // An SDE subject's rows are its filter's — predictions then variances (the kernel's rows
    // `0..2n`, #1285) — from a plan of their own, in place of the predictions'.
    let p_var = if n_obs > 0 && model.is_sde() {
        Some(plan_forward_in(
            model,
            subject,
            lay,
            theta,
            Some(&filter_sigma(&params.sigma.values, &params.residual_correlations)),
            eta,
            lay_mode,
        )?)
    } else {
        None
    };
    let lanes_all: Vec<f64> = p1.iter().chain(&p_var).flat_map(|p| p.1.iter().copied()).collect();
    let pl = PredLanes::new(lanes_all.as_slice(), n, exact && !contracted);
    let n_rows = pl.rows();
    let f1: Vec<f64> = (0..n_rows).map(|j| pl.v(j)).collect();
    let g1: Vec<Vec<f64>> = (0..n_rows).map(|j| pl.row_g(j).to_vec()).collect();
    // A subject's non-Gaussian records (TTE, binary, CTMM): the term's η-jets to third order
    // at η̂, over the BSV block (the leading one of the stacked `[η, κ]` under IOV). Both
    // anchors carry its `∇²q`, as production's do (`exact_inner_hessian`, `exact_htilde`).
    let n_bsv = model.n_eta;
    let ng = if subject.obs_records.is_empty() {
        None
    } else {
        Some(ng_jets3(model, subject, theta, &eta[..n_bsv])?)
    };
    let mut rev = None;
    let h_exact = if exact {
        let mut h = if contracted {
            let r = agq::exact_hessian_by_reverse(
                model,
                subject,
                &ctx,
                &so,
                &pv,
                p1.as_ref().or(p_var.as_ref())?,
                &pl,
                eta,
                not_served,
            )?;
            let h = r.h.clone();
            rev = Some(r);
            h
        } else {
            let q1: Vec<Vec<f64>> = (0..n_rows).map(|j| pl.row_q(j).to_vec()).collect();
            let h = crate::sens::focei_kernel::exact_inner_hessian_kernel(
                &ctx, &f1, &g1, &q1, eta, &pv,
            )?;
            DMatrix::from_fn(n, n, |a, b| h[a][b])
        };
        if let Some(j) = ng.as_ref() {
            for a in 0..n_bsv {
                for b in 0..n_bsv {
                    h[(a, b)] += j.h[a][b];
                }
            }
        }
        Some(h)
    } else {
        None
    };
    // Each node's `z` and `c = Σ log w + ‖z‖²`; its location follows from the kernel's own anchor
    // factor (`agq_planned`), production's fallbacks where `H_a` is not positive-definite included.
    let grid = if n_agq == 1 { Vec::new() } else { agq_grid(n_agq, n) };
    agq::agq_planned(
        model,
        subject,
        lay,
        template,
        params,
        x,
        eta,
        &ctx,
        &so,
        &pv,
        &grid,
        h_exact.as_ref(),
        exact,
        held,
        ng.as_ref(),
        eta_dx,
        p1.as_ref(),
        p_var.as_ref(),
        &pl,
        rev.as_ref(),
        not_served,
    )
}

/// Which second-order route the exact anchor's gradient takes (test seam, [`set_exact_route`]).
#[cfg(any(test, feature = "test-support"))]
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum ExactRoute {
    /// Production: the contracted route ([`contracted_route`]).
    Auto,
    /// Always the full second-order layout, forming `Q`: the oracle.
    Layout2,
    /// The contracted route, named: what `Auto` takes, pinned by the parity tests and the
    /// benchmark so they keep measuring it whatever production does.
    Contracted,
    /// The contracted route is taken and declines (`None`), whatever the subject: pins the
    /// fallback to the full layout.
    Declines,
}

#[cfg(any(test, feature = "test-support"))]
thread_local! {
    static CONTRACTED_RUNS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
    /// Times this thread took the full layout after a contracted kernel did not serve.
    pub static CONTRACTED_RETRIES: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

/// Exact-anchor gradients this thread completed through the contracted route (test seam): a
/// comparison with the full layout says nothing if the contracted route silently fell back.
#[cfg(any(test, feature = "test-support"))]
pub fn contracted_runs() -> usize {
    CONTRACTED_RUNS.with(std::cell::Cell::get)
}

#[cfg(any(test, feature = "test-support"))]
thread_local! {
    static EXACT_ROUTE: std::cell::Cell<ExactRoute> = const { std::cell::Cell::new(ExactRoute::Auto) };
}

/// Pin this thread's exact-anchor gradients (Laplace, exact AGQ) to one route.
#[cfg(any(test, feature = "test-support"))]
pub fn set_exact_route(r: ExactRoute) {
    EXACT_ROUTE.with(|c| c.set(r));
}

/// Whether the exact anchor takes the contracted route (the full second-order layout, forming
/// `Q`, is the test oracle `ExactRoute::Layout2`). It always does: `Σ_ab W_ab Q_ab` along the
/// columns of `W = L·D·Lᵀ` (`agq::ldl`) costs no more than on the dense `Q` lanes at any `q`, so there is no lane
/// threshold. Dense runs a second-order forward and reverse over `1 + q + q(q+1)/2` lanes and a
/// first-order reverse 2; contracted ran the Hessian's `q`-seed first-order reverse, now one curvature sweep (whose θ
/// lanes stand in for reverse 2), the contracted forward and reverse (over `1 + 2q` lanes then, `2 + q` now), and
/// the row-weight kernel, adopting the inner solve's first-order forward. Measured
/// (`bench_contracted_routes`: interleaved, min of 600, Laplace, `ci-fast`, the fixture
/// registered and the inner solve's forward kept as in a fit; µs dense → directional, two runs):
/// closed form `q = 2` 21.5 → 21.6 and 21.6 → 21.4 (AGQ3 52.8 → 52.6, 53.4 → 52.0), `q = 3`
/// 32.2 → 29.5, `q = 4` 43.0 → 36.6 (AGQ3 432.7 → 432.0, 452.9 → 455.9); ODE `q = 3` 39.2 → 37.6,
/// `q = 4` 86.6 → 73.8, `q = 6` 4.6 → 3.5 ms, `q = 8` 16–18 → 10–11 ms (peak RSS 90 → 70 MB);
/// IOV `q = 12` 308–322 → 296–302, `q = 14` 766–970 → 678–815.
fn contracted_route() -> bool {
    #[cfg(any(test, feature = "test-support"))]
    if EXACT_ROUTE.with(std::cell::Cell::get) == ExactRoute::Layout2 {
        return false;
    }
    true
}

/// The tensor Gauss–Hermite grid over `n` dimensions: per node its `z` and
/// `c = Σ log w + ‖z‖²`.
pub fn agq_grid(n_agq: usize, n: usize) -> Vec<(Vec<f64>, f64)> {
    let (nodes, _, logw) = crate::estimation::gauss_hermite::cached_gauss_hermite(n_agq);
    let mut out = Vec::new();
    let mut idx = vec![0usize; n];
    loop {
        let z: Vec<f64> = idx.iter().map(|&i| nodes[i]).collect();
        out.push((z.clone(), (0..n).map(|k| logw[idx[k]] + z[k] * z[k]).sum()));
        let mut k = 0;
        while k < n {
            idx[k] += 1;
            if idx[k] < n_agq {
                break;
            }
            idx[k] = 0;
            k += 1;
        }
        if k == n {
            return out;
        }
    }
}

/// The non-Gaussian term's value and η-gradient at `eta` (θ fixed).
pub fn ng_value_grad(
    model: &CompiledModel, subject: &Subject, theta: &[f64], eta: &[f64],
) -> Option<(f64, Vec<f64>)> {
    #[cfg(feature = "survival")]
    {
        terms::non_gaussian_gradient_planned(model, subject, theta, eta)
    }
    #[cfg(not(feature = "survival"))]
    {
        let _ = (model, subject, theta, eta);
        None
    }
}

#[path = "ode_adjoint_hessian.rs"]
pub mod hessian;
pub use hessian::{
    cov_non_gaussian_served, subject_adjoint_cov_block_at,
    subject_adjoint_cov_block_with_gradient_at, subject_adjoint_cov_diag_at,
    subject_adjoint_cov_diag_with_gradient_at, subject_adjoint_cov_hessian_at,
    subject_adjoint_cov_hessian_with_gradient_at,
};
#[cfg(any(test, feature = "test-support"))]
pub use hessian::{subject_adjoint_cov_hessian, subject_adjoint_eta_dx};
