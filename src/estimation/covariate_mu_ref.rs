//! Covariate-aware (multi-theta) mu-referencing M-step for SAEM and IMP/IMPMAP
//! (#619).
//!
//! A typical value that reads several thetas — `CL = (TVCL + (CRCL-90)*TH_CRCL)
//! * exp(ETA_CL)`, `CL = TVCL * (WT/70)^TH_WT * exp(ETA_CL)` — has no single
//! anchor theta, so the closed-form shift `log θ += γ·mean(η)` does not apply and
//! every theta in it used to fall to the **eta-frozen** numerical M-step. That
//! channel maximises the observation likelihood with each subject's sampled `η_i`
//! held fixed, and it is exactly the wrong coordinate system for a covariate
//! slope: once the MH sampler has let `η_i` absorb the covariate-correlated part
//! of the between-subject variation, the slope sees almost no gradient, and the
//! two drift together until the slope reaches a bound (the fluconazole renal
//! gradient of #619 landed on `0`, 480 OFV units above NONMEM).
//!
//! The fix is the mu-referencing augmentation: treat `φ_i = g(A_i(θ)) + η_i` —
//! the individual parameter on the mu scale — as the latent variable instead of
//! `η_i`. Given the E-step's `φ_i`, the complete-data likelihood in the group's
//! thetas is
//!
//! ```text
//!   Σ_i ½ (φ_i − g(A_i(θ)))ᵀ Ω⁻¹ (φ_i − g(A_i(θ)))   +   Σ_i −log p(y_i | φ_i, θ)
//! ```
//!
//! and the θ that minimises it is the M-step. Two engines, chosen per group:
//!
//! - **Exact** ([`CovariateMuGroup::solve_exact`]) when the data term really is
//!   a constant in the group's thetas, which takes *all three* of: every
//!   covariate the typical value reads is constant within each subject, no free
//!   theta of the group is read anywhere else in the model
//!   ([`CovariateMuRef::read_outside_groups`]), **and** no other typical value
//!   reads the group's eta (`CovariateMuRef::eta_shared`). Then `P_i = g⁻¹(φ_i)` does not depend
//!   on θ at all and the M-step is a small nonlinear least-squares fit of
//!   `g(A_i(θ))` to the `φ_i` — solved by Gauss–Newton with Levenberg–Marquardt
//!   damping. For `g(A_i) = log θ + c_i` this reduces to the classical
//!   `log θ += mean(η)`.
//! - **Numerical** ([`CovariateMuGroup::solve_numerical`]) otherwise. A covariate
//!   varying within a subject leaves a θ-dependence through the within-subject
//!   ratio `P_i(t) = g⁻¹(φ_i + g(A_i(t;θ)) − g(A_i(t₀;θ)))`; a theta shared with
//!   another parameter (`CL = (TVCL + TH_X*WT)*exp(ETA_CL)` next to
//!   `V = TVV + TH_X`) leaves one through that other parameter; an eta shared
//!   with another parameter (next to `V = TVV*exp(0.5*ETA_CL)`) leaves one
//!   through the re-centring, which moves that parameter. Any of them and the
//!   data term is kept and the sum above is minimised by a few BOBYQA iterations
//!   over the group's thetas — still in the φ-frozen coordinates, which is what
//!   removes the drift. Dropping a live data term would not be an M-step of
//!   anything, and the group has already pinned those thetas out of the
//!   estimator's general numerical M-step, so nothing else would maximise it.
//!
//! In both cases the caller re-centres each subject's eta by the realised change
//! in its mu, `η_i −= g(A_i(θ_new)) − g(A_i(θ_old))`
//! ([`CovariateMuGroup::recentre_deltas`]), so `φ_i` is unchanged by the M-step
//! (the same bookkeeping the single-anchor shift does with the population mean).
//!
//! **Typical values that share a free theta are one group** (#1620). With
//! `CL = TVCL*(WT/70)^TH_WT*exp(ETA_CL)` and `V1 = TVV1*(WT/70)^TH_WT*exp(ETA_V1)`
//! a step over CL's thetas alone moves `TH_WT` with `η_CL` re-centred and `η_V1`
//! left as drawn, so `φ_V1` absorbs V1's half of the exponent and the step
//! drives `TH_WT` to its bound — the #619 trap again, one parameter over. The
//! group's members are every typical value linked by a shared free theta; its
//! step fits the union of their thetas to all of their `φ_i` under the full
//! `Ω⁻¹` form and re-centres every member's eta. A theta read only by the
//! members is therefore not "elsewhere in the model": once every `φ_i` is held
//! the data no longer depend on it, and the joint group takes the exact engine. With a block Ω the residuals of the *other* eta components
//! enter the quadratic form through the off-diagonal of Ω⁻¹; the exact engine
//! folds them into the target (`φ_i + Σ_{l≠k} (W_kl / W_kk) η_il`), the numerical
//! one evaluates the full form.
//!
//! **A single anchor on a group's theta joins the group** (#1630). With
//! `V2 = TVV2*exp(ETA_V2)` next to `V1 = TVV2*TH_R*(WT/70)^TH_WT*exp(ETA_V1)`,
//! `ETA_V2`'s closed-form shift and `V1`'s group would both move `TVV2` in one
//! iteration. Declining the group (as before #1630) left `TH_WT` on the
//! η-frozen numerical M-step, the trap above. Instead `V2`'s typical value
//! becomes a one-theta member, recorded by the parser with the same
//! reachability fields as a group, so the joint step takes the exact engine
//! when nothing else reads `TVV2`. The resolver decides which anchors join
//! (`resolve_covariate_mu_groups`).
//!
//! What this is **not**: a change to `mu_refs`. An eta whose typical value also
//! matches a single-anchor pattern (the power form) keeps that `MuRef` for the
//! inner-loop centring, `suggest_start` and reporting; only the SAEM / IMP
//! M-steps prefer the group. FOCE / FOCEI / Laplace fits are byte-identical with
//! and without a group.
#[allow(unused_imports)]
use ferx_model::internal::*;

use crate::parser::model_parser::CompiledTypical;
use crate::types::{CompiledModel, CovariateMuRef, MuTransform, Population, Subject};
use nalgebra::{DMatrix, DVector};

/// An IIV variance below this carries no between-subject information about the
/// group's thetas: the prior term pins `φ_i ≈ g(A_i(θ_old))` and the exact
/// engine would return `θ_old` forever (the #411 freeze). Same threshold as the
/// single-anchor guard in `run_mcem`.
pub(crate) const WEAK_GROUP_IIV_VAR: f64 = 1e-3;

/// Levenberg–Marquardt iteration cap for [`CovariateMuGroup::solve_exact`].
const EXACT_MAX_ITER: usize = 40;

/// One covariate mu-reference inside a [`CovariateMuGroup`]: the eta it
/// carries and the typical value that eta is centred on.
pub(crate) struct GroupMember<'m> {
    /// Index into `model.eta_names`.
    pub eta_idx: usize,
    pub transform: MuTransform,
    spec: &'m CovariateMuRef,
    /// The covariates the typical value reads, in the order of [`Self::compiled`]'s slots.
    names: Vec<String>,
    /// The typical value compiled once (#2986): bit for bit the interpreter's value, and the
    /// generic VM the M-step's exact ∂A/∂θ runs on.
    compiled: CompiledTypical,
    /// [`Self::distinct_slots`] of the last population asked for, keyed by its address and
    /// size: a fit asks for the same one every iteration, and its covariates do not change.
    slots_cache: std::sync::Mutex<Option<(usize, usize, std::sync::Arc<DistinctSlots>)>>,
    /// [`Self::linear_form`] for the last population and free set asked for (`None` inside:
    /// the mu is not linear in the mixed coordinates, so the solve iterates).
    #[allow(clippy::type_complexity)]
    linear_cache:
        std::sync::Mutex<Option<(usize, usize, Vec<usize>, Option<std::sync::Arc<LinearForm>>)>>,
}

/// How a free θ enters a mu that is affine in the mixed coordinates `z` (#2986): `z = log θ`
/// for a multiplicative scale (`TVCL` in `log(TVCL·(WT/70)^B)`), `z = θ` for an exponent or
/// slope (`B`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum LinRole {
    Lin,
    Log,
}

/// A member's mu over its distinct covariate vectors as `μ_u(θ) = c_u + X_u·z(θ)` with `X`
/// constant: the closed-form M-step solves one least-squares problem in `z` instead of
/// iterating Levenberg–Marquardt in θ.
struct LinearForm {
    roles: Vec<LinRole>,
    /// `∂μ_u/∂z_j`, one row per distinct covariate vector.
    x: DMatrix<f64>,
}

impl<'m> GroupMember<'m> {
    /// `g(A_i(θ))` for one subject: `log A_i` under the lognormal link, `A_i`
    /// itself under the logit link (the typical value is already on the logit
    /// scale). `NaN` when the lognormal typical value is not positive — the
    /// caller treats a `NaN` mu as "this θ is not admissible".
    pub fn mu(&self, theta: &[f64], subject: &Subject) -> f64 {
        self.mu_at(theta, &self.covariate_slots(subject))
    }

    fn new(eta_idx: usize, spec: &'m CovariateMuRef) -> Self {
        let names = spec.typical().covariate_names();
        let compiled = spec.typical().compile(&names);
        GroupMember {
            eta_idx,
            transform: spec.transform,
            spec,
            names,
            compiled,
            slots_cache: std::sync::Mutex::new(None),
            linear_cache: std::sync::Mutex::new(None),
        }
    }

    /// Whether this member's mu is affine in the mixed coordinates `z` over the free thetas
    /// (see [`LinRole`]), and its constant design if so — decided once per population and
    /// free set from the exact gradient at θ, at θ with each free θ moved alone, and at θ with
    /// all of them moved by different factors: a column `∂μ/∂θ_j` that does not move is linear
    /// in `θ_j`, one whose `θ_j·∂μ/∂θ_j` does not move is linear in `log θ_j`. The points are
    /// evidence, not proof; the solve also checks every value it returns against the mu itself
    /// ([`solve_linear`]).
    fn linear_form(
        &self, theta: &[f64], d: &DistinctSlots, free: &[usize],
    ) -> Option<std::sync::Arc<LinearForm>> {
        let key = (d as *const DistinctSlots as usize, d.uniq.len());
        let mut cache = self.linear_cache.lock().unwrap_or_else(|e| e.into_inner());
        if let Some((a, n, f, lf)) = cache.as_ref() {
            if (*a, *n) == key && f.as_slice() == free {
                return lf.clone();
            }
        }
        let lf = self.detect_linear_form(theta, d, free).map(std::sync::Arc::new);
        *cache = Some((key.0, key.1, free.to_vec(), lf.clone()));
        lf
    }

    fn detect_linear_form(
        &self, theta: &[f64], d: &DistinctSlots, free: &[usize],
    ) -> Option<LinearForm> {
        let nf = free.len();
        if nf == 0 || d.uniq.is_empty() {
            return None;
        }
        // θ itself, each free θ moved alone, and all of them moved by different factors: a
        // common factor would let a homogeneous mu (`log(TVCL + c·TH)` is invariant to scaling
        // both) pass for log-affine.
        let moved = |t: &mut [f64], j: usize, factor: f64| {
            t[j] = if t[j] > 0.0 {
                t[j] * factor
            } else {
                t[j] + (factor - 1.0) * t[j].abs().max(1.0)
            };
        };
        let mut points = vec![theta.to_vec()];
        for &j in free {
            let mut t = theta.to_vec();
            moved(&mut t, j, 1.37);
            points.push(t);
        }
        let mut all = theta.to_vec();
        for (k, &j) in free.iter().enumerate() {
            moved(&mut all, j, 0.71 + 0.13 * k as f64);
        }
        points.push(all);
        let grads: Vec<Vec<Vec<f64>>> = points
            .iter()
            .map(|t| d.uniq.iter().map(|c| self.mu_grad(t, c, free)).collect::<Option<Vec<_>>>())
            .collect::<Option<_>>()?;
        let close = |a: f64, b: f64| (a - b).abs() <= 1e-9 * a.abs().max(b.abs()).max(1e-12);
        let mut roles = Vec::with_capacity(nf);
        for (j, &t) in free.iter().enumerate() {
            let np = points.len();
            let lin =
                (0..d.uniq.len()).all(|u| (1..np).all(|k| close(grads[0][u][j], grads[k][u][j])));
            let log = points.iter().all(|p| p[t] > 0.0)
                && (0..d.uniq.len()).all(|u| {
                    let s = |k: usize| points[k][t] * grads[k][u][j];
                    (1..np).all(|k| close(s(0), s(k)))
                });
            roles.push(if lin {
                LinRole::Lin
            } else if log {
                LinRole::Log
            } else {
                return None;
            });
        }
        let mut x = DMatrix::<f64>::zeros(d.uniq.len(), nf);
        for u in 0..d.uniq.len() {
            for (j, &t) in free.iter().enumerate() {
                x[(u, j)] = match roles[j] {
                    LinRole::Lin => grads[0][u][j],
                    LinRole::Log => theta[t] * grads[0][u][j],
                };
            }
        }
        Some(LinearForm { roles, x })
    }

    /// The covariates this member's typical value reads, from one subject, in slot order
    /// (absent reads `0.0`).
    fn covariate_slots(&self, subject: &Subject) -> Vec<f64> {
        self.names.iter().map(|n| subject.covariates.get(n).copied().unwrap_or(0.0)).collect()
    }

    /// The distinct [`Self::covariate_slots`] of the population, and each subject's index
    /// into them, read once for a solve that evaluates [`Self::mu_at`] at many θ. A typical
    /// value depends on θ and these slots alone, so a solve evaluates it once per distinct
    /// vector: SAEM's chain copies share their subject's covariates (#2986), and a covariate
    /// with few levels collapses further. Bit for bit the per-subject values.
    fn distinct_slots(&self, population: &Population) -> std::sync::Arc<DistinctSlots> {
        let key = (population as *const Population as usize, population.subjects.len());
        let mut cache = self.slots_cache.lock().unwrap_or_else(|e| e.into_inner());
        if let Some((a, n, d)) = cache.as_ref() {
            if (*a, *n) == key {
                return d.clone();
            }
        }
        let d = std::sync::Arc::new(self.build_distinct_slots(population));
        *cache = Some((key.0, key.1, d.clone()));
        d
    }

    fn build_distinct_slots(&self, population: &Population) -> DistinctSlots {
        let mut index: std::collections::HashMap<Vec<u64>, usize> =
            std::collections::HashMap::new();
        let mut uniq: Vec<Vec<f64>> = Vec::new();
        let of = population
            .subjects
            .iter()
            .map(|s| {
                let slots = self.covariate_slots(s);
                let key: Vec<u64> = slots.iter().map(|v| v.to_bits()).collect();
                *index.entry(key).or_insert_with(|| {
                    uniq.push(slots);
                    uniq.len() - 1
                })
            })
            .collect();
        DistinctSlots { uniq, of }
    }

    /// [`Self::mu_at`] at every distinct slot vector, or `None` at the first non-finite one —
    /// the same verdict as a walk over the subjects, which reach exactly these vectors.
    fn mus_distinct(&self, theta: &[f64], d: &DistinctSlots) -> Option<Vec<f64>> {
        d.uniq.iter().map(|c| Some(self.mu_at(theta, c)).filter(|m| m.is_finite())).collect()
    }

    /// [`Self::mu`] at one subject's [`Self::covariate_slots`].
    fn mu_at(&self, theta: &[f64], covariates: &[f64]) -> f64 {
        self.link(self.compiled.eval(theta, covariates))
    }

    /// `∂μ/∂θ` over the thetas `free`, exactly: one pass of the typical value's VM on a forward
    /// dual seeded on them (`sens::jet::DualT`, the type FOCEI/Laplace differentiate their
    /// parameter programs with), then the link's derivative. `None` when the mu is not
    /// admissible there, a derivative is not finite, or `free` is wider than the dispatch
    /// below; the caller then takes finite differences.
    fn mu_grad(&self, theta: &[f64], covariates: &[f64], free: &[usize]) -> Option<Vec<f64>> {
        fn at<const N: usize>(
            c: &CompiledTypical, theta: &[f64], covariates: &[f64], free: &[usize],
        ) -> (f64, Vec<f64>) {
            use crate::sens::jet::DualT;
            use crate::sens::num::PkNum;
            let seeded: Vec<DualT<N, f64>> = theta
                .iter()
                .enumerate()
                .map(|(t, &v)| match free.iter().position(|&f| f == t) {
                    Some(j) => <DualT<N, f64> as PkNum>::var(v, j),
                    None => DualT::constant(v),
                })
                .collect();
            let a = c.eval_g(&seeded, covariates);
            (a.v, a.g.to_vec())
        }
        let c = &self.compiled;
        let (a, da) = match free.len() {
            1 => at::<1>(c, theta, covariates, free),
            2 => at::<2>(c, theta, covariates, free),
            3 => at::<3>(c, theta, covariates, free),
            4 => at::<4>(c, theta, covariates, free),
            5 => at::<5>(c, theta, covariates, free),
            6 => at::<6>(c, theta, covariates, free),
            7 => at::<7>(c, theta, covariates, free),
            8 => at::<8>(c, theta, covariates, free),
            _ => return None,
        };
        let g: Vec<f64> = match self.transform {
            MuTransform::Log => {
                if !(a.is_finite() && a > 0.0) {
                    return None;
                }
                da.iter().map(|d| d / a).collect()
            }
            MuTransform::Logit | MuTransform::Identity | MuTransform::LogitProbability => da,
        };
        g.iter().all(|v| v.is_finite()).then_some(g)
    }

    fn link(&self, a: f64) -> f64 {
        match self.transform {
            MuTransform::Log => {
                if a.is_finite() && a > 0.0 {
                    a.ln()
                } else {
                    f64::NAN
                }
            }
            MuTransform::Logit | MuTransform::Identity | MuTransform::LogitProbability => a,
        }
    }

    /// The eta-free typical value `A(θ, covariates)`, locals resolved.
    pub(crate) fn typical(&self) -> &crate::parser::model_parser::TypicalProgram {
        self.spec.typical()
    }

    /// The thetas this member's typical value reads, by name.
    pub fn theta_names(&self) -> &[String] {
        &self.spec.theta_names
    }

    /// [`Self::mu`] over the population, evaluated once per distinct covariate vector.
    pub fn mus(&self, theta: &[f64], population: &Population) -> Vec<f64> {
        let d = self.distinct_slots(population);
        let mu: Vec<f64> = d.uniq.iter().map(|c| self.mu_at(theta, c)).collect();
        d.of.iter().map(|&u| mu[u]).collect()
    }
}

/// A member's distinct covariate vectors over a population and each subject's index into
/// them ([`GroupMember::distinct_slots`]).
struct DistinctSlots {
    uniq: Vec<Vec<f64>>,
    of: Vec<usize>,
}

/// The covariate mu-references one M-step moves together, resolved against the
/// model and the data.
///
/// Usually one member. Mu-references that share a **free** theta are one group
/// (#1620): `CL = TVCL*(WT/70)^TH_WT*exp(ETA_CL)` next to
/// `V1 = TVV1*(WT/70)^TH_WT*exp(ETA_V1)` cannot be stepped one at a time,
/// because the step that moves `TH_WT` while re-centring only `η_CL` leaves
/// `φ_V1` free to absorb the change, and `TH_WT` drifts to a bound (the #619
/// trap on V1's half of the exponent). One step over the union of the thetas,
/// with every member's `φ_i` held fixed, has no such escape.
pub(crate) struct CovariateMuGroup<'m> {
    /// In model declaration order; never empty.
    pub members: Vec<GroupMember<'m>>,
    /// Indices into `model.theta_names`: the union over the members, ascending.
    pub theta_idx: Vec<usize>,
    /// Whether the observation term must be kept in the M-step — i.e. whether
    /// the data still depend on the group's thetas once every member's `φ_i` is
    /// frozen. Decides the engine: exact NLS when `false`, prior + data when
    /// `true`. Each of these sets it, and any one is enough:
    ///
    /// - a covariate a member's typical value reads changes **within** a
    ///   subject, so `P_i(t)` keeps a θ-dependence through the within-subject
    ///   ratio;
    /// - a free theta of the group reaches the likelihood by a route that is
    ///   **not** a recorded mu-reference
    ///   ([`CovariateMuRef::read_outside_groups`]), so no `φ_i` pins it;
    /// - a free theta of the group is read by a recorded mu-reference that is
    ///   **not** a member — one the resolver dropped (weak IIV, a conflicting
    ///   anchor) — so that typical value moves with it unpinned;
    /// - a member's **eta** is read by a second typical value
    ///   (`CovariateMuRef::eta_shared`), so the per-subject re-centring that
    ///   holds this `φ_i` fixed moves that other parameter's prediction.
    pub needs_data_term: bool,
}

/// What the estimator hands a group step: the current point, its bounds, the
/// current Ω, and one eta vector per subject (SAEM's draw, or IMP's posterior
/// mean — the prior term is quadratic, so the mean is sufficient).
pub(crate) struct GroupStepInput<'a> {
    /// Full natural-scale theta at the start of the step.
    pub theta: &'a [f64],
    pub theta_lower: &'a [f64],
    pub theta_upper: &'a [f64],
    pub theta_fixed: &'a [bool],
    /// Per-theta packing, `true` = log (see `theta_packs_log`). Only the
    /// numerical engine optimises in packed coordinates.
    pub theta_packs_log: &'a [bool],
    pub omega: &'a DMatrix<f64>,
    pub etas: &'a [Vec<f64>],
}

/// A covariate mu-reference that passed the per-spec filters of
/// [`resolve_covariate_mu_groups`], before the shared-theta merge.
struct Admitted<'m> {
    eta_idx: usize,
    theta_idx: Vec<usize>,
    spec: &'m CovariateMuRef,
    /// A single-anchor mu-reference taken into the group it collides with
    /// (#1630) — one of a member's [`CovariateMuRef::colliding_anchors`] — not
    /// a covariate mu-reference of its own.
    absorbed_anchor: bool,
}

/// Resolve `model.covariate_mu_refs` into the groups the M-step will run, and
/// say why any was left out or how it was combined.
///
/// A mu-reference is dropped — its thetas are then estimated exactly as before
/// #619 — when:
///
/// - its eta's initial IIV variance is below [`WEAK_GROUP_IIV_VAR`];
/// - every theta of it is `FIX`ed (nothing to move);
/// - a free theta of it is also the anchor of a single-anchor pair on a
///   **different** eta (`plain_pairs`) that runs and cannot join it (below).
///
/// A colliding pair is resolved, not declined, in the two cases that cover
/// nearly every model (#1630). Two channels moving one theta in the same
/// iteration have no joint optimum, so the pair must not run beside the group:
///
/// - when the pair's eta has an admitted group of its own, the pair never
///   runs (the caller drops it for that group), so there is nothing to collide
///   with — the two groups share the theta and merge below;
/// - otherwise the pair joins the group as a one-theta member — one of
///   [`CovariateMuRef::colliding_anchors`] — and the caller drops its
///   closed-form shift like any member's. It cannot join when the parser
///   recorded no anchor for it (its typical value is not log- or logit-scale in
///   that theta alone) or its eta's IIV is below the floor; the group is then
///   declined, which can un-supersede that group's own pair and decline
///   another in turn, so this runs to a fixed point.
///
/// The single-anchor pair on the mu-reference's **own** eta is not a conflict:
/// it is the same eta, and the caller drops that pair in favour of the group.
///
/// The survivors that share a **free** theta — directly or through a chain,
/// `A{t1}`, `B{t2}`, `C{t1, t2}` — become one group (#1620). A shared `FIX`ed
/// theta links nothing: no step moves it, so it cannot drift.
pub(crate) fn resolve_covariate_mu_groups<'m>(
    model: &'m CompiledModel, population: &Population, plain_pairs: &[(usize, usize)],
    theta_fixed: &[bool], omega: &DMatrix<f64>,
) -> (Vec<CovariateMuGroup<'m>>, Vec<String>) {
    let is_free = |t: usize| !theta_fixed.get(t).copied().unwrap_or(false);
    let theta_name = |t: usize| model.theta_names.get(t).map(String::as_str).unwrap_or("?");
    let eta_name = |e: usize| model.eta_names.get(e).map(String::as_str).unwrap_or("?");
    let eta_var = |e: usize| omega.get((e, e)).copied().unwrap_or(f64::INFINITY);
    // The recorded single anchor `(t, e)` a group `spec` collides with, or why
    // it cannot join the group as a one-theta member (#1630). The parser records
    // an anchor only for the shapes and reads a group itself admits, so a
    // missing one is a typical value the joint step could not evaluate; and the
    // anchor's eta must clear the IIV floor a group's own eta must clear.
    let anchor_of =
        |spec: &'m CovariateMuRef, t: usize, e: usize| -> Result<&'m CovariateMuRef, String> {
            let found = spec.colliding_anchors().iter().find(|a| {
                a.eta_name == eta_name(e)
                    && a.theta_names.len() == 1
                    && a.theta_names[0] == theta_name(t)
            });
            let Some(anchor) = found else {
                return Err(format!(
                    "whose typical value is not a log- or logit-scale function of {} alone",
                    theta_name(t)
                ));
            };
            if eta_var(e) < WEAK_GROUP_IIV_VAR {
                return Err(format!(
                    "whose random effect has negligible variance (ω² < {WEAK_GROUP_IIV_VAR:.0e})"
                ));
            }
            Ok(anchor)
        };
    let mut notes: Vec<String> = Vec::new();

    // 1. The filters that need no other mu-reference.
    let mut candidates: Vec<Admitted<'m>> = Vec::new();
    for spec in &model.covariate_mu_refs {
        let Some(eta_idx) = model.eta_names.iter().position(|n| n == &spec.eta_name) else {
            continue;
        };
        let theta_idx: Option<Vec<usize>> = spec
            .theta_names
            .iter()
            .map(|n| model.theta_names.iter().position(|t| t == n))
            .collect();
        let Some(theta_idx) = theta_idx else {
            continue;
        };
        let names = spec.theta_names.join(", ");
        if !theta_idx.iter().any(|&t| is_free(t)) {
            continue;
        }
        if eta_var(eta_idx) < WEAK_GROUP_IIV_VAR {
            notes.push(format!(
                "covariate mu-reference on {} (reads {}) is not used: its random effect has \
                 negligible variance (ω² < {WEAK_GROUP_IIV_VAR:.0e}), so the population of \
                 individual values carries no information about the typical value; {} stay on \
                 the numerical M-step (#619).",
                spec.eta_name, names, names
            ));
            continue;
        }
        candidates.push(Admitted { eta_idx, theta_idx, spec, absorbed_anchor: false });
    }

    // 2. Collisions with a single-anchor pair on another eta (#1630). Only a
    //    free theta can collide — no step moves a FIXed one. A pair whose eta
    //    has a group of its own never runs (the caller drops it for that
    //    group), so it collides with nothing: the two groups share the theta
    //    and step 3 merges them. A pair that does run joins the group as a
    //    one-theta member when it can, and declines the group when it cannot.
    //
    //    Declines cascade, so this iterates to a fixed point: a declined group
    //    un-supersedes its own eta's pair, and that pair's statement is the
    //    group's multi-theta typical value, not a single anchor — so another
    //    group reading the pair's theta now collides with a pair it cannot take
    //    in, and must decline too.
    let mut declined: Vec<Option<String>> = vec![None; candidates.len()];
    loop {
        // Each group's own eta is in here too, so its own pair is skipped.
        let grouped: Vec<usize> = candidates
            .iter()
            .zip(&declined)
            .filter(|(_, d)| d.is_none())
            .map(|(c, _)| c.eta_idx)
            .collect();
        let mut changed = false;
        for (c, slot) in candidates.iter().zip(declined.iter_mut()) {
            if slot.is_some() {
                continue;
            }
            let blocker = plain_pairs.iter().find_map(|&(t, e)| {
                if grouped.contains(&e) || !is_free(t) || !c.theta_idx.contains(&t) {
                    return None;
                }
                anchor_of(c.spec, t, e).err().map(|why| (t, e, why))
            });
            let Some((t, e, why)) = blocker else {
                continue;
            };
            let names = c.spec.theta_names.join(", ");
            *slot = Some(format!(
                "covariate mu-reference on {} (typical value of {} reads {}) is not used: {} is \
                 also the mu-reference anchor of {}, {why}, so the two cannot take one joint \
                 M-step; {} are estimated as if this mu-reference were absent (#619, #1630).",
                c.spec.eta_name,
                c.spec.eta_name.trim_start_matches("ETA_"),
                names,
                theta_name(t),
                eta_name(e),
                names
            ));
            changed = true;
        }
        if !changed {
            break;
        }
    }
    let mut admitted: Vec<Admitted<'m>> = Vec::with_capacity(candidates.len());
    for (c, d) in candidates.into_iter().zip(declined) {
        match d {
            Some(note) => notes.push(note),
            None => admitted.push(c),
        }
    }
    let mut absorbed: Vec<Admitted<'m>> = Vec::new();
    for a in &admitted {
        for &(t, e) in plain_pairs {
            if !is_free(t) || !a.theta_idx.contains(&t) || absorbed.iter().any(|b| b.eta_idx == e) {
                continue;
            }
            // At the fixed point every such pair either joins or belongs to an
            // admitted group — whose eta has no recorded anchor (its statement
            // is the group's), so `anchor_of` declines to take it in twice.
            if let Ok(spec) = anchor_of(a.spec, t, e) {
                absorbed.push(Admitted {
                    eta_idx: e,
                    theta_idx: vec![t],
                    spec,
                    absorbed_anchor: true,
                });
            }
        }
    }
    admitted.extend(absorbed);

    // 3. Union-find over the survivors, linking on a shared free theta. The
    //    root of a component is its earliest member, so groups come out in
    //    declaration order of their first member.
    let mut parent: Vec<usize> = (0..admitted.len()).collect();
    fn root(parent: &mut [usize], mut i: usize) -> usize {
        while parent[i] != i {
            parent[i] = parent[parent[i]];
            i = parent[i];
        }
        i
    }
    for a in 0..admitted.len() {
        for b in (a + 1)..admitted.len() {
            let links = admitted[a]
                .theta_idx
                .iter()
                .any(|&t| is_free(t) && admitted[b].theta_idx.contains(&t));
            if links {
                let (ra, rb) = (root(&mut parent, a), root(&mut parent, b));
                if ra != rb {
                    parent[ra.max(rb)] = ra.min(rb);
                }
            }
        }
    }
    let mut components: Vec<Vec<usize>> = Vec::new();
    let mut component_of_root: Vec<Option<usize>> = vec![None; admitted.len()];
    for a in 0..admitted.len() {
        let r = root(&mut parent, a);
        match component_of_root[r] {
            Some(c) => components[c].push(a),
            None => {
                component_of_root[r] = Some(components.len());
                components.push(vec![a]);
            }
        }
    }

    // 4. One group per component.
    let mut groups: Vec<CovariateMuGroup<'m>> = Vec::with_capacity(components.len());
    for component in components {
        let members: Vec<&Admitted<'m>> = component.iter().map(|&a| &admitted[a]).collect();
        let mut theta_idx: Vec<usize> =
            members.iter().flat_map(|m| m.theta_idx.iter().copied()).collect();
        theta_idx.sort_unstable();
        theta_idx.dedup();
        let free: Vec<usize> = theta_idx.iter().copied().filter(|&t| is_free(t)).collect();
        let joint = members.len() > 1;
        let eta_list = join_names(members.iter().map(|m| m.spec.eta_name.as_str()));
        // An absorbed anchor is not a covariate mu-reference (#1630).
        let anchors: Vec<&&Admitted<'m>> = members.iter().filter(|m| m.absorbed_anchor).collect();
        let kind = if anchors.is_empty() { "covariate mu-references" } else { "mu-references" };
        // How a note names the group: one member keeps the historical wording.
        let (subject, keeps, its) = if joint {
            (format!("{kind} on {eta_list}"), "keep", "their joint")
        } else {
            (
                format!(
                    "covariate mu-reference on {} (reads {})",
                    members[0].spec.eta_name,
                    members[0].spec.theta_names.join(", ")
                ),
                "keeps",
                "its",
            )
        };

        if joint {
            let linking: Vec<&str> = free
                .iter()
                .copied()
                .filter(|t| members.iter().filter(|m| m.theta_idx.contains(t)).count() > 1)
                .map(theta_name)
                .collect();
            let described = join_names(members.iter().map(|m| {
                let reads = if m.absorbed_anchor { "anchored on" } else { "reads" };
                format!("{} ({reads} {})", m.spec.eta_name, m.spec.theta_names.join(", "))
            }));
            let all = if members.len() == 2 {
                "both".to_string()
            } else {
                format!("all {} of them", members.len())
            };
            let issue = if anchors.is_empty() { "#1620" } else { "#1620, #1630" };
            notes.push(format!(
                "{kind} on {described} share {} and take one joint M-step that re-centres {all} \
                 ({issue}).",
                linking.join(", ")
            ));
        }

        let time_varying = members.iter().any(|m| {
            m.spec
                .covariate_names
                .iter()
                .any(|c| population.subjects.iter().any(|s| covariate_varies_within(s, c)))
        });
        // A free theta that reaches the data by a route no member's `φ_i`
        // pins keeps the data term live even with every covariate
        // subject-constant, so the exact engine — which drops that term — is
        // not an M-step for it. A FIXed one never moves, so no term can be
        // mis-maximised in it.
        //
        // The parser's walk stops at every group *and* every single anchor
        // (`read_outside_groups_and_anchors`); a member's anchor that this group
        // did not take in (#1630) is not held by any `φ_i` the step freezes, so
        // its theta is added back. That pair is exactly
        // `read_outside_groups` whenever nothing was absorbed: an anchor reads
        // its one theta, so stopping at it hides no other theta's route.
        let unabsorbed_anchor_thetas: Vec<&str> = members
            .iter()
            .flat_map(|m| m.spec.colliding_anchors().iter())
            .filter(|a| !members.iter().any(|m| m.spec.eta_name == a.eta_name))
            .map(|a| a.theta_names[0].as_str())
            .collect();
        let outside: Vec<&str> = free
            .iter()
            .copied()
            .map(theta_name)
            .filter(|n| {
                unabsorbed_anchor_thetas.contains(n)
                    || members
                        .iter()
                        .any(|m| m.spec.read_outside_groups_and_anchors().iter().any(|r| r == n))
            })
            .collect();
        if !outside.is_empty() {
            notes.push(if joint {
                format!(
                    "{subject} {keeps} the observation term in {its} M-step: {} also reach(es) the \
                     data outside these typical values, so freezing the individual parameters \
                     does not make the data independent of it (#1620).",
                    outside.join(", ")
                )
            } else {
                format!(
                    "{subject} {keeps} the observation term in {its} M-step: {} also appear(s) \
                     elsewhere in the model, so freezing the individual parameter does not make \
                     the data independent of them (#619).",
                    outside.join(", ")
                )
            });
        }
        // `read_outside_groups` stops the taint at *every* recorded
        // mu-reference, including the ones step 1 dropped. Those are not held
        // by any `φ_i` this step freezes, so a free theta they read is as live
        // as one read outside every group.
        let mut dropped_reader = false;
        for other in &model.covariate_mu_refs {
            if members.iter().any(|m| std::ptr::eq(m.spec, other)) {
                continue;
            }
            let read: Vec<&str> = free
                .iter()
                .copied()
                .map(theta_name)
                .filter(|n| other.theta_names.iter().any(|o| o == n))
                .collect();
            if read.is_empty() {
                continue;
            }
            dropped_reader = true;
            let is_are = if read.len() == 1 { "is" } else { "are" };
            notes.push(format!(
                "{subject} {keeps} the observation term in {its} M-step: {} {is_are} also read by \
                 the typical value of {}, whose covariate mu-reference is not used (#1620).",
                read.join(", "),
                other.eta_name
            ));
        }
        // The eta-side twin of the same condition: the step re-centres
        // `η_ik`, so a second typical value reading that eta has its
        // prediction moved while `φ_i` stays put, and the data term is live in
        // the group's thetas after all (#918 review).
        for m in members.iter().filter(|m| m.spec.eta_shared()) {
            let (what, reads) = if m.absorbed_anchor {
                ("mu-reference", "anchored on")
            } else {
                ("covariate mu-reference", "reads")
            };
            notes.push(format!(
                "{what} on {} ({reads} {}) keeps the observation term in its M-step: {} is also \
                 read by another individual parameter, so re-centring it to hold this typical \
                 value's φ fixed changes that parameter's prediction (#619).",
                m.spec.eta_name,
                m.spec.theta_names.join(", "),
                m.spec.eta_name
            ));
        }
        let eta_shared = members.iter().any(|m| m.spec.eta_shared());
        groups.push(CovariateMuGroup {
            members: members.iter().map(|m| GroupMember::new(m.eta_idx, m.spec)).collect(),
            theta_idx,
            needs_data_term: time_varying || !outside.is_empty() || dropped_reader || eta_shared,
        });
    }
    (groups, notes)
}

/// Every eta a resolved group re-centres, over all groups and all members.
///
/// The one list the estimators use to drop the single-anchor pairs a group
/// supersedes (SAEM, IMP/IMPMAP) and to tell the #621 not-mu-referenced
/// advisory which etas are covered (`fit.rs`). Listing only each group's first
/// member would leave a joint group's second eta (#1620) both re-centred by the
/// group **and** shifted by its own closed-form pair in the same iteration.
pub(crate) fn group_etas(groups: &[CovariateMuGroup<'_>]) -> Vec<usize> {
    groups.iter().flat_map(|g| g.eta_indices()).collect()
}

/// `a`, `a and b`, `a, b and c`.
fn join_names<S: AsRef<str>>(names: impl Iterator<Item = S>) -> String {
    let names: Vec<S> = names.collect();
    match names.len() {
        0 => String::new(),
        1 => names[0].as_ref().to_string(),
        n => {
            let head: Vec<&str> = names[..n - 1].iter().map(AsRef::as_ref).collect();
            format!("{} and {}", head.join(", "), names[n - 1].as_ref())
        }
    }
}

/// Whether covariate `name` takes more than one value across a subject's record
/// snapshots. `subject.covariates` is the first non-missing value; the per-event
/// snapshots are empty when the dataset has no time-varying covariates at all.
pub(crate) fn covariate_varies_within(subject: &Subject, name: &str) -> bool {
    let base = subject.covariates.get(name).copied();
    let differs = |v: Option<f64>| match (base, v) {
        (Some(b), Some(x)) => !(b == x || (b.is_nan() && x.is_nan())),
        (None, Some(x)) => !x.is_nan(),
        _ => false,
    };
    subject
        .dose_covariates
        .iter()
        .chain(subject.obs_covariates.iter())
        .chain(subject.pk_only_covariates.iter())
        .chain(subject.reset_covariates.iter())
        .any(|m| differs(m.get(name).copied()))
}

/// Row `k` of Ω⁻¹ divided by its diagonal, or `None` when Ω is not
/// invertible / the eta is uncorrelated. Used to fold the other components'
/// residuals into the single-member exact engine's target.
fn cross_weights(k: usize, omega: &DMatrix<f64>) -> Option<Vec<f64>> {
    let n = omega.nrows();
    if k >= n {
        return None;
    }
    // Diagonal Ω: no cross terms, skip the inverse.
    let has_off_diag = (0..n).any(|l| l != k && omega[(k, l)] != 0.0);
    if !has_off_diag {
        return None;
    }
    let w = omega.clone().try_inverse()?;
    let wkk = w[(k, k)];
    if !(wkk.is_finite() && wkk > 0.0) {
        return None;
    }
    Some((0..n).map(|l| if l == k { 0.0 } else { w[(k, l)] / wkk }).collect())
}

/// `Ω⁻¹`, or its diagonal approximation when Ω is singular — the weight the
/// prior quadratic form is evaluated under.
fn prior_weight(omega: &DMatrix<f64>) -> DMatrix<f64> {
    omega.clone().try_inverse().unwrap_or_else(|| {
        let mut d = DMatrix::zeros(omega.nrows(), omega.ncols());
        for j in 0..omega.nrows() {
            d[(j, j)] = 1.0 / omega[(j, j)].max(1e-12);
        }
        d
    })
}

/// Gauss–Newton with Levenberg–Marquardt damping on `residuals` over the free
/// thetas, started at `input.theta` and kept inside the bounds. `residuals`
/// returns the residual vector and its sum of squares, or `None` at an
/// inadmissible θ. `jacobian` is the residual's exact Jacobian over the free thetas
/// (#2986), or `None` where it cannot be had; that iteration then takes central
/// differences of `residuals`. Returns the full natural theta vector, or `None`
/// when the starting point itself is inadmissible.
fn levenberg_marquardt(
    input: &GroupStepInput<'_>, free: &[usize],
    residuals: impl Fn(&[f64]) -> Option<(Vec<f64>, f64)>,
    jacobian: impl Fn(&[f64]) -> Option<DMatrix<f64>>,
) -> Option<Vec<f64>> {
    let clamp = |t: usize, v: f64| -> f64 {
        let lo = input.theta_lower.get(t).copied().unwrap_or(f64::NEG_INFINITY);
        let hi = input.theta_upper.get(t).copied().unwrap_or(f64::INFINITY);
        v.clamp(lo, hi)
    };

    let mut theta = input.theta.to_vec();
    let (mut r, mut ss) = residuals(&theta)?;
    let n = r.len();
    let d = free.len();
    let mut lambda = 1e-3;
    for _ in 0..EXACT_MAX_ITER {
        // The exact Jacobian; central differences per free theta only where it is
        // unavailable.
        let jac = match jacobian(&theta).filter(|j| j.nrows() == n && j.ncols() == d) {
            Some(j) => j,
            None => {
                let mut jac = DMatrix::<f64>::zeros(n, d);
                for (j, &t) in free.iter().enumerate() {
                    let h = 1e-6 * theta[t].abs().max(1.0);
                    let mut up = theta.clone();
                    up[t] += h;
                    let mut dn = theta.clone();
                    dn[t] -= h;
                    let (Some((ru, _)), Some((rd, _))) = (residuals(&up), residuals(&dn)) else {
                        return Some(theta);
                    };
                    for i in 0..n {
                        jac[(i, j)] = (ru[i] - rd[i]) / (2.0 * h);
                    }
                }
                jac
            }
        };
        let rv = DVector::from_vec(r.clone());
        let jtj = jac.transpose() * &jac;
        let g = jac.transpose() * &rv;
        let mut accepted = false;
        for _ in 0..12 {
            let mut a = jtj.clone();
            for j in 0..d {
                a[(j, j)] += lambda * jtj[(j, j)].max(1e-12);
            }
            let Some(delta) = a.clone().cholesky().map(|c| c.solve(&(-&g))) else {
                lambda *= 10.0;
                continue;
            };
            let mut trial = theta.clone();
            for (j, &t) in free.iter().enumerate() {
                trial[t] = clamp(t, theta[t] + delta[j]);
            }
            match residuals(&trial) {
                Some((rt, sst)) if sst <= ss => {
                    let step: f64 = free
                        .iter()
                        .map(|&t| (trial[t] - theta[t]).abs() / theta[t].abs().max(1.0))
                        .fold(0.0, f64::max);
                    theta = trial;
                    r = rt;
                    ss = sst;
                    lambda = (lambda * 0.3).max(1e-12);
                    accepted = true;
                    if step < 1e-9 {
                        return Some(theta);
                    }
                    break;
                }
                _ => lambda *= 10.0,
            }
        }
        if !accepted {
            break;
        }
    }
    Some(theta)
}

impl CovariateMuGroup<'_> {
    /// Thetas of the group the step may move.
    fn free_thetas(&self, theta_fixed: &[bool]) -> Vec<usize> {
        self.theta_idx
            .iter()
            .copied()
            .filter(|&t| !theta_fixed.get(t).copied().unwrap_or(false))
            .collect()
    }

    /// Every member's eta index, in member order — the etas the step
    /// re-centres, and the ones whose single-anchor pairs the group supersedes.
    pub fn eta_indices(&self) -> Vec<usize> {
        self.members.iter().map(|m| m.eta_idx).collect()
    }

    /// The member etas for a message: `ETA_CL`, or `ETA_CL and ETA_V1`.
    pub fn eta_names(&self) -> String {
        join_names(self.members.iter().map(|m| m.spec.eta_name.as_str()))
    }

    /// How the "no admissible step" warnings of SAEM and IMP/IMPMAP name the
    /// group and its typical values: `("covariate mu-reference on ETA_CL",
    /// "its typical value was")` for one member, the plural for a joint group.
    pub fn skipped_step_phrases(&self) -> (String, &'static str) {
        if self.members.len() == 1 {
            (format!("covariate mu-reference on {}", self.eta_names()), "its typical value was")
        } else {
            (
                format!("covariate mu-references on {} (one joint group)", self.eta_names()),
                "one of their typical values was",
            )
        }
    }

    /// [`GroupMember::mus`] for every member: `mus[m][i]`.
    pub fn mus(&self, theta: &[f64], population: &Population) -> Vec<Vec<f64>> {
        self.members.iter().map(|m| m.mus(theta, population)).collect()
    }

    /// Whether a group step started from `theta` can do anything at all — the
    /// exact predicate under which [`Self::solve_exact`] and
    /// [`Self::solve_numerical`] both return `None`: no free theta, or a
    /// starting point at which some member's mu is not finite for some subject
    /// (an additive typical value gone ≤ 0 for a low-covariate subject, say).
    ///
    /// Callers that **pin** the group's thetas out of their general M-step must
    /// ask this *before* pinning. IMP/IMPMAP set the pin bounds ahead of the
    /// weighted M-step and only discover the `None` afterwards, at which point
    /// the thetas are frozen for that iteration with no channel left to move
    /// them — they then sit at their initial values through a convergent-looking
    /// fit (#918 review).
    pub fn can_step(&self, theta: &[f64], population: &Population, theta_fixed: &[bool]) -> bool {
        !self.free_thetas(theta_fixed).is_empty()
            && self.members.iter().all(|m| m.mus(theta, population).iter().all(|v| v.is_finite()))
    }

    /// Add `shifts[m][i]` to member `m`'s coordinate of `eta`, one of subject
    /// `i`'s eta vectors — the φ-preserving shift [`Self::solve_numerical`]
    /// hands its data term, which the caller must apply to every sample it
    /// scores (SAEM: the chain state; IMP: every importance draw). One
    /// implementation for the solver's prior term and both callers, so no
    /// copy can shift only the first member.
    pub fn shift_eta(&self, eta: &mut [f64], shifts: &[Vec<f64>], i: usize) {
        for (member, shift) in self.members.iter().zip(shifts) {
            if let Some(e) = eta.get_mut(member.eta_idx) {
                *e += shift[i];
            }
        }
    }

    /// The re-centring that keeps every member's `φ_i` fixed across a step from
    /// `theta_old` to `theta_new`: `deltas[m][i] = g(A_i(θ_new)) − g(A_i(θ_old))`
    /// for member `m`, which [`Self::recentre_eta`] subtracts from subject `i`'s
    /// eta `members[m].eta_idx`. A non-finite entry means "leave this subject
    /// alone".
    pub fn recentre_deltas(
        &self, theta_old: &[f64], theta_new: &[f64], population: &Population,
    ) -> Vec<Vec<f64>> {
        self.members
            .iter()
            .map(|m| {
                let old = m.mus(theta_old, population);
                let new = m.mus(theta_new, population);
                new.iter().zip(old.iter()).map(|(n, o)| n - o).collect()
            })
            .collect()
    }

    /// Apply [`Self::recentre_deltas`] to `eta`, one of subject `i`'s eta
    /// vectors (SAEM: the chain state and every extra draw; IMP: the proposal
    /// mean), and say whether any coordinate moved. The one place this
    /// bookkeeping is written, for both estimators and every member: a copy
    /// that re-centred only the first member would leave the others' `φ_i` to
    /// absorb the move of a theta they share.
    pub fn recentre_eta(&self, eta: &mut [f64], deltas: &[Vec<f64>], i: usize) -> bool {
        let mut moved = false;
        for (member, delta) in self.members.iter().zip(deltas) {
            match (delta.get(i), eta.get_mut(member.eta_idx)) {
                (Some(&d), Some(e)) if d.is_finite() => {
                    *e -= d;
                    moved = true;
                }
                _ => {}
            }
        }
        moved
    }

    /// Exact M-step for a group whose data term is constant: the θ minimising
    /// the prior quadratic form `Σ_i ½ η'_iᵀ Ω⁻¹ η'_i`, where `η'_i` is `η_i`
    /// with every member's coordinate moved by `g(A_i(θ_old)) − g(A_i(θ))` (the
    /// shift that holds its `φ_i`), by Gauss–Newton with LM damping, started at
    /// `θ_old` and kept inside the bounds. Returns the **full** natural theta
    /// vector with the group's free entries replaced, or `None` when the group
    /// has no free theta or the starting point already has an inadmissible
    /// typical value.
    ///
    /// One member: the residual is `t_i − g(A_i(θ))` with
    /// `t_i = g(A_i(θ_old)) + η_ik + Σ_{l≠k} (W_kl/W_kk) η_il` — the same
    /// minimiser, with the block-Ω cross terms folded into the target. Several:
    /// the residual is `Lᵀ η'_i` with `Ω⁻¹ = L Lᵀ`, which carries the cross
    /// terms between members and to the non-member etas alike.
    pub fn solve_exact(
        &self, population: &Population, input: &GroupStepInput<'_>,
    ) -> Option<Vec<f64>> {
        let free = self.free_thetas(input.theta_fixed);
        if free.is_empty() {
            return None;
        }
        match self.members.as_slice() {
            [member] => solve_exact_single(member, population, input, &free),
            _ => self.solve_exact_joint(population, input, &free),
        }
    }

    fn solve_exact_joint(
        &self, population: &Population, input: &GroupStepInput<'_>, free: &[usize],
    ) -> Option<Vec<f64>> {
        let mu_old = self.mus(input.theta, population);
        if mu_old.iter().flatten().any(|m| !m.is_finite()) {
            return None;
        }
        let q = input.omega.nrows();
        let w = prior_weight(input.omega);
        let lt = match w.clone().cholesky() {
            Some(c) => c.l().transpose(),
            None => DMatrix::from_diagonal(&w.diagonal().map(|v| v.max(0.0).sqrt())),
        };
        let slots: Vec<std::sync::Arc<DistinctSlots>> =
            self.members.iter().map(|m| m.distinct_slots(population)).collect();
        let residuals = |theta: &[f64]| -> Option<(Vec<f64>, f64)> {
            let mu_new: Vec<Vec<f64>> = self
                .members
                .iter()
                .zip(&slots)
                .map(|(m, d)| m.mus_distinct(theta, d))
                .collect::<Option<_>>()?;
            let mut r = Vec::with_capacity(population.subjects.len() * q);
            let mut ss = 0.0;
            for i in 0..population.subjects.len() {
                let mut e = DVector::<f64>::zeros(q);
                for (l, v) in input.etas[i].iter().take(q).enumerate() {
                    e[l] = *v;
                }
                for (m, member) in self.members.iter().enumerate() {
                    let mu = mu_new[m][slots[m].of[i]];
                    if member.eta_idx < q {
                        e[member.eta_idx] += mu_old[m][i] - mu;
                    }
                }
                for v in (&lt * e).iter() {
                    ss += v * v;
                    r.push(*v);
                }
            }
            Some((r, ss))
        };
        // `∂r_i/∂θ_j = Lᵀ d_ij`, `d_ij` zero but `−∂μ_m/∂θ_j` at each member's eta.
        let jacobian = |theta: &[f64]| -> Option<DMatrix<f64>> {
            let d = free.len();
            // `∂μ/∂θ` once per member and distinct covariate vector.
            let grads: Vec<Vec<Vec<f64>>> = self
                .members
                .iter()
                .zip(&slots)
                .map(|(m, ds)| {
                    ds.uniq.iter().map(|c| m.mu_grad(theta, c, free)).collect::<Option<Vec<_>>>()
                })
                .collect::<Option<_>>()?;
            let mut jac = DMatrix::<f64>::zeros(population.subjects.len() * q, d);
            for i in 0..population.subjects.len() {
                let mut di = DMatrix::<f64>::zeros(q, d);
                for (m, member) in self.members.iter().enumerate() {
                    if member.eta_idx >= q {
                        continue;
                    }
                    let g = &grads[m][slots[m].of[i]];
                    for j in 0..d {
                        di[(member.eta_idx, j)] -= g[j];
                    }
                }
                jac.rows_mut(i * q, q).copy_from(&(&lt * di));
            }
            Some(jac)
        };
        levenberg_marquardt(input, free, residuals, jacobian)
    }

    /// Numerical M-step: minimise the prior quadratic form plus the data term
    /// over the group's free thetas, in packed coordinates, by BOBYQA
    /// warm-started at `θ_old`. `data_nll(theta, shifts)` must return
    /// `−log p(y | φ, θ)` summed over subjects with every sample of subject
    /// `i`'s eta component `members[m].eta_idx` shifted by `shifts[m][i]` — that
    /// is `g(A_i(θ_old)) − g(A_i(θ))` for member `m`, the amount that keeps its
    /// `φ_i` fixed. Every member's shift must be applied: dropping one leaves
    /// that member's individual parameter moving with the shared theta. Returns
    /// the full natural theta vector, or `None` when nothing can move.
    pub fn solve_numerical(
        &self, population: &Population, input: &GroupStepInput<'_>, maxiter: u32,
        data_nll: &dyn Fn(&[f64], &[Vec<f64>]) -> f64,
    ) -> Option<Vec<f64>> {
        let free = self.free_thetas(input.theta_fixed);
        if free.is_empty() {
            return None;
        }
        let n = population.subjects.len();
        let mu_old = self.mus(input.theta, population);
        if mu_old.iter().flatten().any(|m| !m.is_finite()) {
            return None;
        }
        let w = prior_weight(input.omega);
        let packs = |t: usize| input.theta_packs_log.get(t).copied().unwrap_or(true);
        let pack = |t: usize, v: f64| if packs(t) { v.max(1e-10).ln() } else { v };
        let unpack = |t: usize, v: f64| if packs(t) { v.exp() } else { v };
        let d = free.len();
        let x0: Vec<f64> = free.iter().map(|&t| pack(t, input.theta[t])).collect();
        let lower: Vec<f64> = free
            .iter()
            .map(|&t| pack(t, input.theta_lower.get(t).copied().unwrap_or(1e-10)))
            .collect();
        let upper: Vec<f64> = free
            .iter()
            .map(|&t| {
                let hi = input.theta_upper.get(t).copied().unwrap_or(1e9);
                if packs(t) {
                    hi.min(1e9).ln()
                } else {
                    hi
                }
            })
            .collect();

        let base_theta = input.theta.to_vec();
        let theta_at = |xv: &[f64]| -> Vec<f64> {
            let mut theta = base_theta.clone();
            for (j, &t) in free.iter().enumerate() {
                theta[t] = unpack(t, xv[j]);
            }
            theta
        };
        let eval = |xv: &[f64]| -> f64 {
            let theta = theta_at(xv);
            let mu_new = self.mus(&theta, population);
            if mu_new.iter().flatten().any(|m| !m.is_finite()) {
                return 1e20;
            }
            let shifts: Vec<Vec<f64>> = mu_old
                .iter()
                .zip(mu_new.iter())
                .map(|(old, new)| (0..n).map(|i| old[i] - new[i]).collect())
                .collect();
            // Prior term: ½ η'ᵀ W η' with η'_k = η_k + shift for every member k.
            let mut prior = 0.0;
            for (i, eta) in input.etas.iter().enumerate() {
                let mut e = DVector::from_column_slice(eta);
                self.shift_eta(e.as_mut_slice(), &shifts, i);
                prior += 0.5 * (e.transpose() * &w * &e)[(0, 0)];
            }
            let data = data_nll(&theta, &shifts);
            let v = prior + data;
            if v.is_finite() {
                v
            } else {
                1e20
            }
        };
        let start = x0
            .iter()
            .zip(lower.iter().zip(upper.iter()))
            .map(|(&v, (&lo, &hi))| v.clamp(lo, hi))
            .collect::<Vec<f64>>();
        // Best point actually evaluated, recorded as the optimiser goes. What
        // the group step returns is *this*, not whatever `optimize` leaves in
        // `x` — the status is deliberately ignored (a hit maxeval is the normal
        // exit on this budget) and the point must not be trusted on the
        // strength of an exit code either. `eval` reports the `1e20` sentinel
        // for every θ that makes a mu or the NLL non-finite, so on a mostly
        // inadmissible region the search runs over a flat plateau; the group's
        // thetas are pinned out of the estimator's general M-step, so a point
        // worse than θ_old would stand uncorrected for the rest of the fit
        // (#918 review). Tracking the running best costs no extra objective
        // evaluation — the alternative, re-evaluating the start and the result
        // afterwards, costs two full data-term passes per group per iteration.
        let best: std::cell::RefCell<Option<(Vec<f64>, f64)>> = std::cell::RefCell::new(None);
        let obj = |xv: &[f64], _: Option<&mut [f64]>, _: &mut ()| -> f64 {
            let v = eval(xv);
            let mut b = best.borrow_mut();
            // `eval` maps every non-finite value to the sentinel, so `v` is
            // finite here and the comparison is total.
            if b.as_ref().is_none_or(|&(_, bv)| v < bv) {
                *b = Some((xv.to_vec(), v));
            }
            v
        };
        let mut x = start.clone();
        {
            let mut opt =
                nlopt::Nlopt::new(nlopt::Algorithm::Bobyqa, d, obj, nlopt::Target::Minimize, ());
            opt.set_lower_bounds(&lower).ok()?;
            opt.set_upper_bounds(&upper).ok()?;
            opt.set_maxeval(maxiter.max(1) * (d as u32 + 2)).ok()?;
            opt.set_ftol_rel(1e-5).ok()?;
            let _ = opt.optimize(&mut x);
        }
        // BOBYQA's first evaluation is its starting point, so `best` is at
        // least as good as `start` whenever the objective ran at all; `None`
        // means it never ran, and there is then nothing better than where we
        // started.
        let chosen = best.into_inner().map(|(xb, _)| xb).unwrap_or(start);
        Some(theta_at(&chosen))
    }
}

/// [`CovariateMuGroup::solve_exact`] for one member: `Σ_i (t_i − g(A_i(θ)))²`
/// with the block-Ω cross terms folded into the constant target `t_i`.
fn solve_exact_single(
    member: &GroupMember<'_>, population: &Population, input: &GroupStepInput<'_>, free: &[usize],
) -> Option<Vec<f64>> {
    let n = population.subjects.len();
    let mu_old = member.mus(input.theta, population);
    if mu_old.iter().any(|m| !m.is_finite()) {
        return None;
    }
    let cross = cross_weights(member.eta_idx, input.omega);
    let target: Vec<f64> = (0..n)
        .map(|i| {
            let eta_i = &input.etas[i];
            let mut t = mu_old[i] + eta_i.get(member.eta_idx).copied().unwrap_or(0.0);
            if let Some(cw) = &cross {
                for (l, &c) in cw.iter().enumerate() {
                    if c != 0.0 {
                        t += c * eta_i.get(l).copied().unwrap_or(0.0);
                    }
                }
            }
            t
        })
        .collect();
    let slots = member.distinct_slots(population);
    // An affine mu in the mixed coordinates: one least-squares solve (#2986).
    if let Some(lf) = member.linear_form(input.theta, &slots, free) {
        if let Some(t) = solve_linear(member, input, free, &lf, &slots, &target) {
            return Some(t);
        }
    }
    let residuals = |theta: &[f64]| -> Option<(Vec<f64>, f64)> {
        let mu = member.mus_distinct(theta, &slots)?;
        let mut r = Vec::with_capacity(n);
        let mut ss = 0.0;
        for i in 0..n {
            let ri = target[i] - mu[slots.of[i]];
            ss += ri * ri;
            r.push(ri);
        }
        Some((r, ss))
    };
    // `∂r_i/∂θ_j = −∂μ_i/∂θ_j`: the target is constant.
    let jacobian = |theta: &[f64]| -> Option<DMatrix<f64>> {
        let grads: Vec<Vec<f64>> =
            slots.uniq.iter().map(|c| member.mu_grad(theta, c, free)).collect::<Option<_>>()?;
        let mut jac = DMatrix::<f64>::zeros(n, free.len());
        for i in 0..n {
            for (j, g) in grads[slots.of[i]].iter().enumerate() {
                jac[(i, j)] = -g;
            }
        }
        Some(jac)
    };
    levenberg_marquardt(input, free, residuals, jacobian)
}

/// The closed-form step of an affine mu (#2986): `z* = argmin Σ_i (t_i − c_u(i) − X_u(i)·z)²`
/// with `c_u = μ_u(θ) − X_u·z(θ)`, the normal equations over the distinct covariate vectors
/// weighted by their subject counts. `None` — the caller then iterates — when the system is
/// singular, a log-coordinate θ is not positive, the solution leaves a bound, or the mu at
/// the solution is not the affine prediction to 1e-9 (the design was not affine after all).
fn solve_linear(
    member: &GroupMember<'_>, input: &GroupStepInput<'_>, free: &[usize], lf: &LinearForm,
    slots: &DistinctSlots, target: &[f64],
) -> Option<Vec<f64>> {
    let nf = free.len();
    let nu = slots.uniq.len();
    let z0: Vec<f64> = free
        .iter()
        .zip(&lf.roles)
        .map(|(&t, r)| match r {
            LinRole::Lin => Some(input.theta[t]),
            LinRole::Log => (input.theta[t] > 0.0).then(|| input.theta[t].ln()),
        })
        .collect::<Option<_>>()?;
    let mu0 = member.mus_distinct(input.theta, slots)?;
    let c: Vec<f64> =
        (0..nu).map(|u| mu0[u] - (0..nf).map(|j| lf.x[(u, j)] * z0[j]).sum::<f64>()).collect();
    let mut a = DMatrix::<f64>::zeros(nf, nf);
    let mut b = DVector::<f64>::zeros(nf);
    for (i, &u) in slots.of.iter().enumerate() {
        let r = target[i] - c[u];
        for j in 0..nf {
            b[j] += lf.x[(u, j)] * r;
            for k in 0..nf {
                a[(j, k)] += lf.x[(u, j)] * lf.x[(u, k)];
            }
        }
    }
    let z = a.cholesky()?.solve(&b);
    let mut theta = input.theta.to_vec();
    for (j, &t) in free.iter().enumerate() {
        let v = match lf.roles[j] {
            LinRole::Lin => z[j],
            LinRole::Log => z[j].exp(),
        };
        let lo = input.theta_lower.get(t).copied().unwrap_or(f64::NEG_INFINITY);
        let hi = input.theta_upper.get(t).copied().unwrap_or(f64::INFINITY);
        if !(v.is_finite() && v >= lo && v <= hi) {
            return None;
        }
        theta[t] = v;
    }
    let mu1 = member.mus_distinct(&theta, slots)?;
    for u in 0..nu {
        let pred = c[u] + (0..nf).map(|j| lf.x[(u, j)] * z[j]).sum::<f64>();
        if (mu1[u] - pred).abs() > 1e-9 * pred.abs().max(1.0) {
            return None;
        }
    }
    Some(theta)
}

#[cfg(test)]
#[path = "covariate_mu_ref_tests.rs"]
mod tests;
