//! The outer optimizer's resolution rule and the objective-validity test. Below the estimators
//! so `types` and `build_info` can call them (#3041).
use crate::types::*;

/// The outer optimizer a fit actually runs, and the warning owed when an explicit
/// choice could not be honoured. **Single source of truth for `auto`**:
/// `Optimizer::resolve_auto` alone is wrong on a mixture model (#1381).
/// `analytic_outer_gradient` is a parameter so the same rule answers the
/// counterfactual "what would `auto` pick had the gradient not been forced?".
/// `exact_hessian` says whether the exact Hessian serves the fit: `auto` takes the trust
/// region on an exact gradient only where it does (#2976), because without it every model
/// refresh is a finite-difference Hessian of ~2n² reconverged population solves, where
/// L-BFGS needs none.
pub fn resolve_outer_optimizer(
    requested: Optimizer, model: &CompiledModel, has_mixture: bool, analytic_outer_gradient: bool,
    exact_hessian: bool,
) -> (Optimizer, Option<String>) {
    // Mixture models (#977, #3025). An analytic posterior-weighted outer gradient exists
    // for the mixture objective, so `auto` resolves exactly as for a single population
    // (NLopt L-BFGS on the exact gradient where it is available, BOBYQA where it is
    // not), and an explicit NLopt optimizer -- gradient-based or BOBYQA -- is honoured
    // without a warning (#2852): those route through `optimize_nlopt`, whose objective
    // closure branches to `mixture_gradient`. The built-in BFGS / L-BFGS and
    // trust-region paths do not carry the mixture objective and fall back to what
    // `auto` resolves to (L-BFGS on the exact gradient, BOBYQA without one: never a
    // gradient-based optimizer on a gradient the loop does not form), with a warning.
    if has_mixture {
        // Exhaustive, no wildcard: a new variant must say here whether it carries
        // the mixture objective.
        let resolved = match requested {
            Optimizer::Bobyqa | Optimizer::Slsqp | Optimizer::NloptLbfgs | Optimizer::Mma => {
                requested
            }
            // The trust region does not carry the mixture objective either (#2976): a
            // mixture takes L-BFGS on the exact gradient, where `auto` would say trust region.
            Optimizer::Auto | Optimizer::Bfgs | Optimizer::Lbfgs | Optimizer::TrustRegion => {
                match Optimizer::Auto.resolve_auto_given_analytic(model, analytic_outer_gradient) {
                    Optimizer::TrustRegion => Optimizer::NloptLbfgs,
                    other => other,
                }
            }
        };
        // The warning is owed exactly when an *explicit* choice did not run — keyed
        // on the outcome, not on a second list of variants, so "replaced" can never
        // be said of an optimizer that ran as requested (#2852). `Auto` asked for
        // no optimizer in particular and resolves silently by design.
        let replaced = requested != Optimizer::Auto && resolved != requested;
        let warning = replaced.then(|| {
            format!(
                "Mixture models are optimized with an NLopt method (L-BFGS / SLSQP / MMA / \
                 BOBYQA); the requested `{}` optimizer does not carry the mixture \
                 objective and was replaced by {}.",
                requested.label(),
                if resolved == Optimizer::NloptLbfgs {
                    "NLopt L-BFGS"
                } else {
                    "BOBYQA (no analytic outer gradient)"
                }
            )
        });
        return (resolved, warning);
    }
    let resolved = requested.resolve_auto_given_analytic(model, analytic_outer_gradient);
    if requested == Optimizer::Auto && resolved == Optimizer::TrustRegion && !exact_hessian {
        return (Optimizer::NloptLbfgs, None);
    }
    (resolved, None)
}

/// Resolve the derivative-free `bobyqa` outer optimizer's `ftol_rel` stop tolerance.
///
/// `override_ftol` (`[fit_options] outer_ftol`) wins when set. Otherwise auto-select:
/// `1e-8` for a **pure non-Gaussian** model (TTE or the Phase-4 categorical family,
/// #760) — its data objective is evaluated *exactly*, so the looser historical `1e-6`
/// stopped BOBYQA short of the optimum on the near-flat frailty/random-effect-ω² ridge
/// (#469: a Weibull shape-frailty read 0.204 vs the NONMEM/nlmixr2 0.175 consensus;
/// `1e-8` lands 0.176) — and `1e-6` for everything else. The floor is deliberate: on a
/// **noisy** objective (ODE solver error, or an FD-inner FOCE model such as LTBS) `1e-8`
/// is unreachable, so BOBYQA would grind toward its maxeval budget instead of converging
/// (≈3× the evaluations on an ODE fit). A non-Gaussian endpoint carried on an ODE
/// disposition (`is_ode` true) therefore keeps `1e-6`.
/// OFVs at or above this are treated as diverged/invalid.
///
/// The inner objective clamps a blown-up value to a `~1e20` sentinel, which is
/// *finite* — so `is_finite()` alone does not separate a diverged run from a real
/// one. This cutoff sits well below the sentinel and far above any legitimate
/// population OFV, so a real fit never trips it.
pub const DIVERGENCE_OFV: f64 = 1e14;

/// Whether an OFV is a real population objective rather than a clamped sentinel or `NaN`.
/// One rule for multi-start ranking (`api::fit::multistart_prefers`) and the convergence
/// verdict.
pub fn ofv_is_valid(ofv: f64) -> bool {
    ofv.is_finite() && ofv < DIVERGENCE_OFV
}
