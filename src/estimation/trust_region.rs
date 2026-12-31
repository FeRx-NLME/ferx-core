use argmin::core::{
    CostFunction, Error, Executor, Gradient, Hessian, IterState, OptimizationResult, Problem,
    Solver, State, TerminationReason, TerminationStatus, KV,
};
use argmin::solver::trustregion::{Steihaug, TrustRegion};
use nalgebra::{DMatrix, DVector};

use crate::estimation::inner_optimizer::{
    run_inner_loop_warm_map, InnerHessianSeed, InnerSolvePolicy, PrevEtas,
};
use crate::estimation::outer_optimizer::{
    ebe_not_stationary_warning, ebe_screen_moved_warning, final_ebe_check, final_inner_solve,
    gate_converged_on_objective, pop_nll_opts, resolve_outer_ftol, score_final_ebes,
    FinalInnerSolve, OuterResult,
};
use crate::estimation::parameterization::{
    clamp_to_bounds, compute_mu_k, pack_with_bounds, unpack_params, PackedBounds, PackedStart,
};
use crate::types::{CompiledModel, FitOptions, ModelParameters, Population, TrustRegionHessian};

/// Per-call cache for per-subject NLL gradients.
/// Avoids recomputing the inner loop and AD gradients when `gradient()` and
/// `hessian()` are called with the same parameter vector in the same TR iteration.
struct GradCache {
    x: Vec<f64>,
    etas: Vec<DVector<f64>>,
    h_mats: Vec<DMatrix<f64>>,
    /// Per-subject total derivative `dᵢ` (#2974) — the gradient's terms and the BHHH
    /// Hessian's outer-product input alike.
    per_subj_grads: Vec<Vec<f64>>,
}

struct FoceiProblem<'a> {
    model: &'a CompiledModel,
    population: &'a Population,
    options: &'a FitOptions,
    init_params: &'a ModelParameters,
    bounds: PackedBounds,
    cached_etas: std::sync::Mutex<Vec<DVector<f64>>>,
    /// What `cached_etas` are: `ModesHere` while they are converged modes at the start
    /// point, not yet consumed — the next inner pass takes them as warm starts whatever
    /// their values (`InnerSolvePolicy::init_is_mode`, #2076) — and `Solved` once a pass
    /// wrote them, so an exactly-zero EBE is not re-solved as a cold start.
    cached_etas_kind: std::sync::Mutex<PrevEtas>,
    grad_cache: std::sync::Mutex<Option<GradCache>>,
    /// Covariate-NN (DCM) regularizer. No-op when both λ are 0. Added to the
    /// optimizer objective (`cost`/`ofv_fixed`), gradient and Hessian, not to
    /// the final reported OFV, which reuses a clean `pop_nll_opts`.
    nn_reg: crate::estimation::nn_reg::NnRegularizer,
    /// Parameter priors (#254). Same contract as `nn_reg`: in the optimizer
    /// objective, gradient and Hessian; out of the reported OFV.
    priors: crate::estimation::priors::PriorSet,
    /// Telemetry for `trust_region_hessian` (#3638): how often the exact Hessian served a step,
    /// how often it declined to BHHH, and the wall time of the gradient and Hessian calls.
    /// Shared, so the summary can still be printed when argmin returns an error and keeps the
    /// problem.
    hess_stats: std::sync::Arc<HessStats>,
    /// `trust_region_hessian = bfgs` (#3638): the quasi-Newton model at the last point
    /// `hessian()` served, `None` before the first call.
    qn: std::sync::Mutex<Option<QuasiNewton>>,
}

/// Accepted steps between two exact re-seeds of the `bfgs` model (#3638). Measured on warfarin
/// (5 and 10 subjects), a weakly identified two-compartment fit, `mm_oral` and `pk2_big`: with no
/// re-seed the model alone drifts on the weakly identified fit (720 iterations, 0.8 OFV short of
/// the `exact` optimum), at 5 it reaches the `exact` optimum in 81 iterations, at 10 it drifts
/// again (725 iterations).
const BFGS_RESEED_EVERY: usize = 5;

/// The `bfgs` quadratic model at `x` (#3638): `b` approximates `∂²OFV/∂x²` of the penalised
/// objective, `g` is its gradient at `x`, and `age` counts the updates since the last seed.
struct QuasiNewton {
    x: Vec<f64>,
    g: Vec<f64>,
    b: DMatrix<f64>,
    age: usize,
}

/// Powell-damped BFGS update of `b` for the step `s` and gradient change `y` (Nocedal & Wright,
/// Procedure 18.2). Where the curvature `sᵀy` falls below `0.2 sᵀBs` (a non-convex stretch, or
/// gradient noise from the inner solves), `y` is pulled towards `Bs` until it reaches that bound,
/// so a positive definite `b` stays positive definite. A zero step or a non-finite input leaves
/// `b` unchanged.
fn damped_bfgs_update(b: &mut DMatrix<f64>, s: &DVector<f64>, y: &DVector<f64>) {
    let bs = &*b * s;
    let sbs = s.dot(&bs);
    if !(sbs.is_finite() && sbs > 0.0 && y.iter().all(|v| v.is_finite())) {
        return;
    }
    let sy = s.dot(y);
    let theta = if sy >= 0.2 * sbs { 1.0 } else { 0.8 * sbs / (sbs - sy) };
    let r = theta * y + (1.0 - theta) * &bs;
    let sr = s.dot(&r);
    *b -= &bs * bs.transpose() / sbs;
    *b += &r * r.transpose() / sr;
}

/// Counters behind the `trust_region_hessian` verbose summary. Atomics, because argmin hands
/// the problem out by shared reference. `grad_ns` is the whole of `gradient()`, so it holds any
/// inner solve that call had to run itself (normally none: `cost()` at the same point ran it
/// first); `hess_ns` starts after `hessian()` has its per-subject rows, so it holds the BHHH and
/// exact assembly alone. The inner solves `cost()` runs are in neither.
#[derive(Default)]
struct HessStats {
    exact: std::sync::atomic::AtomicUsize,
    declined: std::sync::atomic::AtomicUsize,
    grad_ns: std::sync::atomic::AtomicU64,
    hess_ns: std::sync::atomic::AtomicU64,
}

impl FoceiProblem<'_> {
    fn run_inner(&self, x: &[f64]) -> (Vec<DVector<f64>>, Vec<DMatrix<f64>>) {
        let params = unpack_params(x, self.init_params);
        let warm = self.cached_etas.lock().unwrap().clone();
        let warm_ref = if warm.is_empty() { None } else { Some(warm.as_slice()) };
        let mu_k = compute_mu_k(self.model, &params.theta, self.options.mu_referencing);
        // `run_inner_loop_warm_seeded`'s solve, with the #2076 certificate carried through.
        // Every pass's modes become the cache below.
        let prev = std::mem::replace(&mut *self.cached_etas_kind.lock().unwrap(), PrevEtas::Solved);
        let (etas, h_mats, _, _kappas, _) = run_inner_loop_warm_map(
            self.model,
            self.population,
            &params,
            self.options.inner_maxiter,
            self.options.inner_tol,
            warm_ref,
            Some(&mu_k),
            self.options.min_obs_for_convergence_check as usize,
            self.options.inner_restarts,
            InnerSolvePolicy {
                seed: InnerHessianSeed::for_options(self.options),
                ..InnerSolvePolicy::for_stage(self.options, self.model)
            }
            .with_prev_etas(prev),
            None,
            |_, _| (),
        );
        *self.cached_etas.lock().unwrap() = etas.clone();
        (etas, h_mats)
    }

    fn ofv_fixed(&self, x: &[f64], etas: &[DVector<f64>], h_mats: &[DMatrix<f64>]) -> f64 {
        let params = unpack_params(x, self.init_params);
        let nll = pop_nll_opts(
            self.model,
            self.population,
            &params,
            etas,
            h_mats,
            &[], // trust_region doesn't support IOV yet; kappas empty
            self.options,
        );
        // Penalized objective fed to the optimizer (unregularized fits unchanged).
        let raw = 2.0 * nll + self.nn_reg.penalty_value(&params.theta) + self.priors.penalty(x);
        if raw.is_finite() {
            raw
        } else {
            1e20
        }
    }

    /// Compute the per-subject rows `dᵢ` (`gauss_newton::gn_subject_rows`, each subject's
    /// total derivative), caching the result so that `hessian()` can reuse it without a
    /// second inner-loop solve.
    ///
    /// Returns `(etas, h_mats, dᵢ)`.
    ///
    /// Three cache states (keyed by `x` equality and sentinel field):
    ///   Full hit:    `c.x == x` and `!c.per_subj_grads.is_empty()` → return everything cached.
    ///   Partial hit: `c.x == x` and `c.per_subj_grads.is_empty()`  → EBEs warm (from `cost()`),
    ///                                                                   run AD pass only.
    ///   Miss:        `c.x != x` or cache is `None`                 → full inner solve + AD.
    #[allow(clippy::type_complexity)]
    fn compute_ad_grads(&self, x: &[f64]) -> (Vec<DVector<f64>>, Vec<DMatrix<f64>>, Vec<Vec<f64>>) {
        let maybe_warm: Option<(Vec<DVector<f64>>, Vec<DMatrix<f64>>)> = {
            let cache = self.grad_cache.lock().unwrap();
            if let Some(ref c) = *cache {
                if c.x == x {
                    if !c.per_subj_grads.is_empty() {
                        // Full hit: EBEs and AD gradients both cached.
                        return (c.etas.clone(), c.h_mats.clone(), c.per_subj_grads.clone());
                    }
                    // Partial hit: EBEs ready from cost(), AD not yet done.
                    Some((c.etas.clone(), c.h_mats.clone()))
                } else {
                    None
                }
            } else {
                None
            }
        };

        // Use warm EBEs on partial hit; run inner solve on miss.
        let (etas, h_mats) = maybe_warm.unwrap_or_else(|| self.run_inner(x));
        let n_subj = self.population.subjects.len();

        // #2974: each subject's row is its total derivative `dᵢ`, in the gradient and the BHHH
        // matrix alike (`gauss_newton::gn_subject_rows`).
        let rows = crate::estimation::gauss_newton::gn_subject_rows(
            x,
            self.init_params,
            self.model,
            self.population,
            &etas,
            &vec![Vec::new(); n_subj],
            &self.bounds,
            self.options,
            &[],
        );
        *self.grad_cache.lock().unwrap() = Some(GradCache {
            x: x.to_vec(),
            etas: etas.clone(),
            h_mats: h_mats.clone(),
            per_subj_grads: rows.clone(),
        });
        (etas, h_mats, rows)
    }
}

// Use Vec<f64> / Vec<Vec<f64>> as the argmin param/gradient/hessian types.
// argmin-math provides trait impls for Vec natively, avoiding nalgebra version conflicts.

impl CostFunction for FoceiProblem<'_> {
    type Param = Vec<f64>;
    type Output = f64;

    fn cost(&self, p: &Vec<f64>) -> Result<f64, Error> {
        let (etas, h_mats) = self.run_inner(p);
        let ofv = self.ofv_fixed(p, &etas, &h_mats);
        // Pre-warm the gradient cache with EBEs so that a subsequent
        // gradient() call on the same x skips the redundant run_inner().
        // per_subj_grads: vec![] is the sentinel for "EBEs ready, AD pending".
        *self.grad_cache.lock().unwrap() =
            Some(GradCache { x: p.clone(), etas, h_mats, per_subj_grads: vec![] });
        Ok(ofv)
    }
}

impl Gradient for FoceiProblem<'_> {
    type Param = Vec<f64>;
    type Gradient = Vec<f64>;

    /// `grad(OFV) = 2 · Σᵢ dᵢ`, `dᵢ` each subject's total derivative (the EBE response
    /// included; a fixed-η̂ score drops the FOCEI `log|H̃|` response, and a gradient optimizer
    /// descending on it stalls above the minimum — warfarin FOCEI −276.6 instead of −286.0).
    fn gradient(&self, p: &Vec<f64>) -> Result<Vec<f64>, Error> {
        let t0 = std::time::Instant::now();
        let (_, _, per_subj) = self.compute_ad_grads(p);
        self.hess_stats
            .grad_ns
            .fetch_add(t0.elapsed().as_nanos() as u64, std::sync::atomic::Ordering::Relaxed);
        Ok(self.total_gradient(p, &per_subj))
    }
}

impl FoceiProblem<'_> {
    /// `2 Σᵢ dᵢ` plus the NN-penalty and prior gradients: `gradient()` from the per-subject
    /// rows it has already computed.
    fn total_gradient(&self, p: &[f64], per_subj: &[Vec<f64>]) -> Vec<f64> {
        let n = p.len();
        let mut g = vec![0.0_f64; n];
        for di in per_subj {
            for k in 0..n {
                g[k] += 2.0 * di[k];
            }
        }
        // NN penalty gradient. NN weights are identity-packed, so a natural-space
        // weight coordinate is a packed coordinate and the raw-weight gradient
        // maps 1:1 into `g`. Its curvature goes into `hessian()` below.
        let params = unpack_params(p, self.init_params);
        self.nn_reg.add_packed_gradient(&params.theta, &mut g);
        // Parameter priors (#254) are defined on the packed vector directly, so
        // `p` is already the right space.
        self.priors.add_gradient(p, &mut g);
        g
    }
}

impl Hessian for FoceiProblem<'_> {
    type Param = Vec<f64>;
    type Hessian = Vec<Vec<f64>>;

    fn hessian(&self, p: &Vec<f64>) -> Result<Vec<Vec<f64>>, Error> {
        let (etas, _, per_subj) = self.compute_ad_grads(p);
        let t0 = std::time::Instant::now();
        let n = p.len();
        let mode = self.options.trust_region_hessian;
        if mode == TrustRegionHessian::Bfgs && !self.nn_reg.is_active() {
            let b = self.quasi_newton_model(p, &etas, &per_subj);
            self.hess_stats
                .hess_ns
                .fetch_add(t0.elapsed().as_nanos() as u64, std::sync::atomic::Ordering::Relaxed);
            return Ok((0..n).map(|i| (0..n).map(|j| b[(i, j)]).collect()).collect());
        }
        let mut h = bhhh_matrix(&per_subj, n);
        // #3638: the exact adjoint Hessian in place of the rank-limited outer product, where
        // the option asks for it and the model is in scope. Its own penalty terms are added
        // below with BHHH's, so this swaps only the likelihood part.
        if matches!(mode, TrustRegionHessian::Exact | TrustRegionHessian::Auto) {
            let free = free_mask(&self.bounds);
            let want = mode == TrustRegionHessian::Exact || bhhh_is_rank_deficient(&h, &free);
            if want {
                match self.exact_likelihood_hessian(p, &etas) {
                    Some(exact) => {
                        h = exact;
                        self.hess_stats.exact.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                    }
                    None => {
                        self.hess_stats.declined.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                    }
                }
            }
        }
        // Covariate-NN penalty curvature: exact `2λ` on the L2 weight diagonal
        // and the Gauss–Newton `2λ·Σ ∂C/∂w ∂C/∂wᵀ` for the curvature term. The
        // gradient carries ∇P, so a quadratic model without this would predict
        // zero curvature along every NN-weight direction under a large λ, ρ
        // would read poor on each step and the radius would shrink for no
        // reason. Both pieces are PSD, so the BHHH model stays PSD.
        let params = unpack_params(p, self.init_params);
        self.nn_reg.add_packed_hessian(&params.theta, &mut |i, j, v| h[i][j] += v);
        // Parameter-prior curvature (#254): the exact `2/s²` diagonal, not an
        // approximation. Same reason it has to be here as the NN term — the
        // gradient carries the prior's pull, so a quadratic model without its
        // curvature would read every priored direction as flat and shrink the
        // radius on steps that were fine. PSD, so the BHHH model stays PSD.
        self.priors.add_hessian(&mut |i, j, v| h[i][j] += v);
        self.hess_stats
            .hess_ns
            .fetch_add(t0.elapsed().as_nanos() as u64, std::sync::atomic::Ordering::Relaxed);
        Ok(h)
    }
}

impl FoceiProblem<'_> {
    /// The exact `∂²OFV/∂x²` at `x` (likelihood only), made safe for a trust-region model by
    /// [`positive_definite_surrogate`]. `None` — the caller keeps BHHH — when the exact route is
    /// switched off, the model is a mixture or carries a covariate-NN penalty (whose curvature
    /// is the Gauss–Newton one), a subject is outside the adjoint's scope, or the matrix is not
    /// finite.
    fn exact_likelihood_hessian(&self, x: &[f64], etas: &[DVector<f64>]) -> Option<Vec<Vec<f64>>> {
        let m = self.exact_likelihood_hessian_raw(x, etas)?;
        let n = x.len();
        let m = positive_definite_surrogate(&m, &free_mask(&self.bounds));
        Some((0..n).map(|i| (0..n).map(|j| m[(i, j)]).collect()).collect())
    }

    /// The `bfgs` model at `p` (#3638). argmin 0.11.0 asks for a Hessian only in `init` and after
    /// an accepted step (`trustregion_method.rs`, lines 195 and 280), so consecutive calls are
    /// consecutive accepted points: the model from the previous call is updated by
    /// [`damped_bfgs_update`] with that step and the change in the penalised gradient. Neither
    /// needs a mask for held coordinates: the gradient is zero there and so is the seed's row,
    /// so `B s` and `y` vanish on them and the update leaves the held rows at zero. The first call seeds the model from the exact Hessian made
    /// positive definite, or from BHHH where the exact route declines ([`bhhh_seed`]), plus the
    /// prior curvature. After [`BFGS_RESEED_EVERY`] updates it is re-seeded from the exact
    /// Hessian; where that declines (mixtures, `analytic_cov_hessian = false`, a non-finite
    /// matrix) the updated model is kept, so a declining fit is plain damped BFGS from one BHHH
    /// seed rather than BHHH again every fifth step. The NN penalty never reaches here (its fits
    /// keep BHHH).
    fn quasi_newton_model(
        &self, p: &[f64], etas: &[DVector<f64>], per_subj: &[Vec<f64>],
    ) -> DMatrix<f64> {
        let g = self.total_gradient(p, per_subj);
        let free = free_mask(&self.bounds);
        // A poisoned lock means an earlier call panicked, which ends the fit; the state it left
        // is the previous model or `None`, and `None` only re-seeds.
        let mut qn = self.qn.lock().unwrap_or_else(|e| e.into_inner());
        let (b, age) = match qn.take() {
            None => {
                let seed = self.exact_seed(p, etas, &free);
                (self.with_prior_curvature(seed.unwrap_or_else(|| bhhh_seed(per_subj, &free))), 0)
            }
            Some(prev) => {
                let reseed = prev.age + 1 >= BFGS_RESEED_EVERY;
                match reseed.then(|| self.exact_seed(p, etas, &free)).flatten() {
                    Some(seed) => (self.with_prior_curvature(seed), 0),
                    None => {
                        let n = p.len();
                        let s = DVector::from_fn(n, |i, _| p[i] - prev.x[i]);
                        let y = DVector::from_fn(n, |i, _| g[i] - prev.g[i]);
                        let mut b = prev.b;
                        damped_bfgs_update(&mut b, &s, &y);
                        (b, if reseed { 0 } else { prev.age + 1 })
                    }
                }
            }
        };
        *qn = Some(QuasiNewton { x: p.to_vec(), g, b: b.clone(), age });
        b
    }

    /// The exact likelihood Hessian made positive definite on the free block, counted as an
    /// exact seed; `None`, counted as declined, where the exact route declines.
    fn exact_seed(&self, p: &[f64], etas: &[DVector<f64>], free: &[bool]) -> Option<DMatrix<f64>> {
        use std::sync::atomic::Ordering::Relaxed;
        let Some(m) = self.exact_likelihood_hessian_raw(p, etas) else {
            self.hess_stats.declined.fetch_add(1, Relaxed);
            return None;
        };
        self.hess_stats.exact.fetch_add(1, Relaxed);
        Some(positive_definite_surrogate(&m, free))
    }

    /// `m` plus the parameter-prior curvature, as `hessian()` adds it to every model.
    fn with_prior_curvature(&self, mut m: DMatrix<f64>) -> DMatrix<f64> {
        self.priors.add_hessian(&mut |i, j, v| m[(i, j)] += v);
        m
    }

    /// [`Self::exact_likelihood_hessian`] before the positive-definite surrogate: the
    /// covariance step's assembly, in the packed coordinates `gradient()` differentiates in.
    fn exact_likelihood_hessian_raw(
        &self, x: &[f64], etas: &[DVector<f64>],
    ) -> Option<DMatrix<f64>> {
        use crate::estimation::covariance::{analytic_cov_assembly, AnalyticCovAssembly};
        if !self.options.analytic_cov_hessian
            || self.init_params.mixture.is_some()
            || self.nn_reg.is_active()
        {
            return None;
        }
        let n_subj = self.population.subjects.len();
        let assembly = analytic_cov_assembly(
            self.model,
            self.population,
            self.init_params,
            x,
            etas,
            &vec![Vec::new(); n_subj],
            self.options,
        );
        let AnalyticCovAssembly::Full(m) = assembly else {
            return None;
        };
        let n = x.len();
        if m.nrows() != n || m.ncols() != n || m.iter().any(|v| !v.is_finite()) {
            return None;
        }
        Some(m)
    }
}

/// The `verbose` line for `trust_region_hessian = exact | auto | bfgs` (#3638): how many Hessian
/// calls the exact matrix served and how many declined to BHHH (under `bfgs`, how many model
/// seeds and re-seeds), the iteration count (`None` when argmin stopped on an error), and the
/// time in gradient and Hessian calls ([`HessStats`]).
fn print_hess_summary(options: &FitOptions, st: &HessStats, iters: Option<usize>) {
    if let Some(line) = hess_summary(options, st, iters) {
        eprintln!("{line}");
    }
}

/// The text of [`print_hess_summary`]; `None` where it prints nothing.
fn hess_summary(options: &FitOptions, st: &HessStats, iters: Option<usize>) -> Option<String> {
    use std::sync::atomic::Ordering::Relaxed;
    if !options.verbose || options.trust_region_hessian == TrustRegionHessian::Bhhh {
        return None;
    }
    let iters =
        iters.map_or_else(|| "stopped on an error".to_string(), |n| format!("{n} iterations"));
    let (exact, declined) = if options.trust_region_hessian == TrustRegionHessian::Bfgs {
        ("exact seeds", "seeds declined")
    } else {
        ("exact evaluations", "declined to BHHH")
    };
    Some(format!(
        "Trust-region Hessian ({:?}): {} {exact}, {} {declined}, {}; gradient calls {:.3}s, \
         Hessian assembly {:.3}s (inner solves of objective calls excluded)",
        options.trust_region_hessian,
        st.exact.load(Relaxed),
        st.declined.load(Relaxed),
        iters,
        st.grad_ns.load(Relaxed) as f64 * 1e-9,
        st.hess_ns.load(Relaxed) as f64 * 1e-9,
    ))
}

/// BHHH approximation `H ≈ 4 Σ dᵢdᵢᵀ` (factor 4 because OFV = 2·NLL, so grad(OFV) = 2·dᵢ and
/// the outer product scales by 4), from the gradient's own rows `dᵢ` (#2974).
fn bhhh_matrix(per_subj: &[Vec<f64>], n: usize) -> Vec<Vec<f64>> {
    let mut h = vec![vec![0.0_f64; n]; n];
    for gi in per_subj {
        for i in 0..n {
            for j in 0..n {
                h[i][j] += 4.0 * gi[i] * gi[j];
            }
        }
    }
    h
}

/// The `bfgs` seed where the exact route declines (#3638): BHHH made positive definite on the
/// free block. A non-finite free entry (a subject whose gradient row is `NaN`) returns BHHH
/// unchanged, as `bhhh` would serve it, so the matrix never reaches the eigen-solver (see
/// [`bhhh_is_rank_deficient`]).
fn bhhh_seed(per_subj: &[Vec<f64>], free: &[bool]) -> DMatrix<f64> {
    let n = free.len();
    let h = bhhh_matrix(per_subj, n);
    let m = DMatrix::from_fn(n, n, |i, j| h[i][j]);
    let finite = (0..n).all(|i| (0..n).all(|j| !(free[i] && free[j]) || m[(i, j)].is_finite()));
    if finite {
        positive_definite_surrogate(&m, free)
    } else {
        m
    }
}

/// Coordinates the box leaves free (`lower < upper`); a held coordinate has no curvature.
fn free_mask(bounds: &PackedBounds) -> Vec<bool> {
    bounds.lower.iter().zip(&bounds.upper).map(|(l, u)| u > l).collect()
}

/// `true` when the BHHH matrix restricted to the free coordinates has numerical rank below
/// their count: eigenvalues at most `1e-8` of the largest (a condition number past `1e8`) count
/// as missing. Rank is at most the number of subjects, so a population smaller than the
/// parameter vector always qualifies; an all-zero matrix (a stationary start) does not, since
/// there the exact curvature would not move a zero step either. A non-finite entry (a subject
/// whose gradient row is `NaN`) is not "deficient" either: the step keeps BHHH, and the matrix
/// never reaches the eigen-solver, which runs without an iteration cap and whose answer on
/// `NaN` input is unspecified.
fn bhhh_is_rank_deficient(h: &[Vec<f64>], free: &[bool]) -> bool {
    let idx: Vec<usize> = (0..free.len()).filter(|&i| free[i]).collect();
    let k = idx.len();
    if k == 0 || idx.iter().any(|&i| idx.iter().any(|&j| !h[i][j].is_finite())) {
        return false;
    }
    let m = DMatrix::from_fn(k, k, |i, j| h[idx[i]][idx[j]]);
    let eig = m.symmetric_eigenvalues();
    let top = eig.iter().cloned().fold(0.0_f64, f64::max);
    if top <= 0.0 {
        return false;
    }
    eig.iter().filter(|&&l| l > 1e-8 * top).count() < k
}

/// The exact Hessian made usable as a trust-region model: symmetrised, then each eigenvalue
/// replaced by `max(|λ|, 1e-8·λ_max)` on the free block (the absolute-value modification of
/// Gill–Murray). Where the Hessian is already positive definite and well conditioned this is the
/// identity map, so the Newton step is exact; where it is indefinite (away from a minimum) the
/// model is convex and the step is a descent direction, and where it is near-singular the
/// subproblem's radius bounds the step.
pub(crate) fn positive_definite_surrogate(m: &DMatrix<f64>, free: &[bool]) -> DMatrix<f64> {
    let n = m.nrows();
    let idx: Vec<usize> = (0..n).filter(|&i| free.get(i).copied().unwrap_or(true)).collect();
    let k = idx.len();
    let mut out = DMatrix::zeros(n, n);
    if k == 0 {
        return out;
    }
    let sub = DMatrix::from_fn(k, k, |i, j| 0.5 * (m[(idx[i], idx[j])] + m[(idx[j], idx[i])]));
    let eig = sub.symmetric_eigen();
    let top = eig.eigenvalues.iter().fold(0.0_f64, |a, l| a.max(l.abs()));
    let floor = (1e-8 * top).max(f64::MIN_POSITIVE);
    let lam = eig.eigenvalues.map(|l| l.abs().max(floor));
    let rebuilt = &eig.eigenvectors * DMatrix::from_diagonal(&lam) * eig.eigenvectors.transpose();
    for i in 0..k {
        for j in 0..k {
            out[(idx[i], idx[j])] = rebuilt[(i, j)];
        }
    }
    out
}

/// Steihaug truncated-CG trust-region subproblem solver.
///
/// Finds an approximate minimiser of the quadratic model `½ δᵀ H δ + gᵀ δ`
/// subject to `‖δ‖ ≤ trust_radius` (Nocedal & Wright, Algorithm 7.2).
/// `H` must be symmetric; it works best when `H` is positive semi-definite
/// (e.g. the BHHH approximation), but handles zero and negative curvature by
/// terminating at the trust-region boundary.
///
/// Returns the step `δ` satisfying the trust constraint.
pub(crate) fn solve_trust_region_subproblem(
    g: &DVector<f64>, h: &DMatrix<f64>, trust_radius: f64, max_iters: usize,
) -> DVector<f64> {
    let n = g.len();

    let mut p = DVector::zeros(n);
    let mut r = g.clone();
    let mut d = -g.clone();
    let r0_norm = r.norm();

    if r0_norm < 1e-16 {
        return p; // gradient is zero — no step needed
    }

    // N&W Algorithm 7.2 forcing sequence: ε = min(0.5, √‖r₀‖).
    // At 1e-10 the criterion never fires within the small CG budget; this
    // tighter value lets a raised budget benefit from early termination.
    let eps_rel = r0_norm.sqrt().min(0.5);

    for _ in 0..max_iters {
        let hd = h * &d;
        let d_hd = d.dot(&hd);

        if d_hd <= 0.0 {
            // Zero or negative curvature along d: step to the TR boundary.
            return boundary_step(&p, &d, trust_radius);
        }

        let r_sq = r.dot(&r);
        let alpha = r_sq / d_hd;
        let p_new = &p + alpha * &d;

        if p_new.norm() >= trust_radius {
            // Step would exit the trust region: clip to boundary.
            return boundary_step(&p, &d, trust_radius);
        }

        let r_new = &r + alpha * &hd;

        if r_new.norm() < eps_rel * r0_norm {
            return p_new; // residual converged
        }

        let beta = r_new.dot(&r_new) / r_sq;
        d = -&r_new + beta * &d;
        p = p_new;
        r = r_new;
    }

    p
}

/// Find τ ≥ 0 such that ‖p + τd‖ = delta, i.e. the boundary intersection
/// along d from p (which must lie inside the ball).
///
/// Solves: ‖d‖² τ² + 2(p·d) τ + (‖p‖² − Δ²) = 0, taking the positive root.
fn boundary_step(p: &DVector<f64>, d: &DVector<f64>, delta: f64) -> DVector<f64> {
    let d_sq = d.dot(d);
    let pd = p.dot(d);
    let p_sq = p.dot(p);

    if d_sq < 1e-30 {
        // d is negligible — return p clamped to the boundary (or as-is if inside).
        let p_norm = p_sq.sqrt();
        return if p_norm > 1e-30 { p * (delta / p_norm) } else { p.clone() };
    }

    // disc = (p·d)² − ‖d‖²(‖p‖² − Δ²) ≥ 0 since p is inside the ball.
    let disc = pd * pd - d_sq * (p_sq - delta * delta);
    let disc_clamped = if disc > 0.0 { disc } else { 0.0 };
    let tau = (-pd + disc_clamped.sqrt()) / d_sq;
    p + tau * d
}

/// Size-adaptive Steihaug CG budget: `ceil(sqrt(n_params)).clamp(5, n_params)`.
/// Avoids the fixed-50 default that wastes CG iterations when n_params ≤ 15.
pub(crate) fn adaptive_steihaug_budget(n_params: usize) -> usize {
    let base = (n_params as f64).sqrt().ceil() as usize;
    base.clamp(5, n_params.max(5))
}

/// The concrete argmin state this optimizer drives: packed `Vec<f64>` parameters,
/// a `Vec<f64>` outer gradient and the dense BHHH `Vec<Vec<f64>>` Hessian.
type TrState = IterState<Vec<f64>, Vec<f64>, (), Vec<Vec<f64>>, (), f64>;

/// Consecutive iterations without measurable progress (in both the objective and
/// the parameter vector) before the trust region declares convergence.
///
/// argmin's `TrustRegion` has **no** convergence criterion of its own — its
/// `terminate` returns `NotTerminated` unconditionally, so before #1000 the only
/// reachable stop was `MaxItersReached` and *every* run was reported converged,
/// including one that had simply exhausted `outer_maxiter` thousands of OFV units
/// short of the optimum.
///
/// The criterion is no-progress rather than a stationary-gradient test, because
/// the outer gradient here is evaluated at **fixed** EBEs and is not a reliable
/// stationarity measure on an ODE model: on `one_cpt_iv_ode` the gradient norm at
/// the optimum the default optimizer converges to (OFV −387.0737) is 43.2, while
/// a *worse* point 0.73 OFV units away (−386.3451) carries 4.0 — non-monotone in
/// solution quality, so no threshold can separate the two. Objective and step
/// size are the noise-robust measures, and they are what the NLopt outer
/// optimizers already stop on (`outer_ftol` / `outer_xtol`).
///
/// A run of rejected steps is *not* by itself convergence: a trust region shrinks
/// its radius after each rejection, so a handful of consecutive rejections is
/// ordinary mid-descent behaviour. The count is set well above that transient and
/// far below the thousands of frozen iterations a converged run spends waiting
/// for `outer_maxiter`.
///
/// Because progress is an **or** (`Δf > ftol` *or* `‖Δx‖ > xtol`) and a rejected
/// trust-region step moves neither the parameters nor the objective, 20
/// consecutive no-progress iterations means 20 consecutive *rejections* — the
/// radius has shrunk by ≈`0.25²⁰ ≈ 1e-12` from the last accepted step. That is
/// what the count actually tests, and it is why it does not need re-tuning per
/// model.
///
/// Reaching it costs at least `TRUST_REGION_NO_PROGRESS_ITERS + 1` outer
/// iterations, so a fit given a smaller `maxiter` can never report converged.
/// [`classify_termination`] says so explicitly rather than blaming the fit.
const TRUST_REGION_NO_PROGRESS_ITERS: u32 = 20;

/// L2 norm of a packed vector (the outer gradient, a step, or the parameter
/// vector itself); `f64::INFINITY` if any entry is non-finite, so a blown-up
/// value can never read as small.
fn l2_norm(v: &[f64]) -> f64 {
    let norm = v.iter().map(|x| x * x).sum::<f64>().sqrt();
    if norm.is_finite() {
        norm
    } else {
        f64::INFINITY
    }
}

/// Whether one iteration made measurable progress: either the objective improved
/// by more than `ftol · (1 + |cost|)`, or the parameter vector moved by more than
/// `xtol · (1 + ‖x‖)`. Both are relative, so neither depends on the scale of the
/// dataset or the parameterization.
fn made_progress(
    prev_cost: f64, cost: f64, prev_x: &[f64], x: &[f64], ftol: f64, xtol: f64,
) -> bool {
    let improved = prev_cost - cost;
    if improved.is_nan() || improved > ftol * (1.0 + cost.abs()) {
        // NaN counts as progress: it must never be mistaken for a settled fit.
        return true;
    }
    if prev_x.len() != x.len() {
        return true;
    }
    let step = l2_norm(&prev_x.iter().zip(x).map(|(p, c)| c - p).collect::<Vec<f64>>());
    let x_norm = l2_norm(x);
    step > xtol * (1.0 + x_norm)
}

/// argmin's `TrustRegion` with the convergence stop it lacks.
///
/// Delegates `init` / `next_iter` to the wrapped solver and adds a `terminate`
/// that stops once the optimizer can no longer make progress at the requested
/// precision — see [`TRUST_REGION_NO_PROGRESS_ITERS`]. The executor checks
/// `terminate` *before* the `MaxItersReached` test, so a run that settles on its
/// final permitted iteration is still reported as converged.
struct TrustRegionWithStop {
    inner: TrustRegion<Steihaug<Vec<f64>, f64>, f64>,
    ftol: f64,
    xtol: f64,
    /// Objective and parameters as of the previous `terminate` call.
    prev: Option<(f64, Vec<f64>)>,
    /// Consecutive iterations with no measurable progress.
    stalled_iters: u32,
    /// Whether the run has ever made progress. A trust region that rejects from
    /// the very first iteration has not converged — it never started.
    ever_progressed: bool,
    /// Verbose diagnostics for the iteration trace.
    verbose: bool,
    /// Cooperative cancel (#574): polled at every iteration boundary.
    cancel: Option<crate::cancel::CancelFlag>,
    /// The optimizer's own EBEs at its best accepted point (#2097 review), for the
    /// final #833 comparison. See [`HeldEbes::observe`].
    held: Option<HeldEbes>,
}

/// The EBE state a trust-region objective value was computed from, copied out when
/// argmin accepts that point as its best (#2097 review) — the trust region's
/// counterpart of the NLopt leg's `IncumbentSolve`.
///
/// It cannot be read back from `grad_cache` after the run: every trial point
/// overwrites the cache, a rejected trial included, so by the end it holds the last
/// trial's EBEs, and a gradient pass at the best point would re-solve there warm from
/// those — on a start-dependent surface, possibly into another mode than the one the
/// best objective was scored on.
struct HeldEbes {
    x: Vec<f64>,
    cost: f64,
    etas: Vec<DVector<f64>>,
    h_mats: Vec<DMatrix<f64>>,
}

impl HeldEbes {
    /// Update `held` after an iteration that left the state at `x` with objective
    /// `cost`. Mirrors argmin's best-point rule (`IterState::update` takes a strictly
    /// lower cost), so `held` tracks `get_best_param()`. The cache is read only when it
    /// is keyed by `x`: argmin's trust region scores a trial with `cost()` and accepts or
    /// rejects it without another evaluation, so right after an accepted step the cache
    /// holds exactly the EBEs that step's cost was computed from, and after a rejected
    /// one it holds the trial's, at a different `x`, and is left alone.
    fn observe(held: &mut Option<HeldEbes>, x: &[f64], cost: f64, cache: Option<&GradCache>) {
        // Not strictly lower, `NaN` included: `partial_cmp` is `None` there.
        if held
            .as_ref()
            .is_some_and(|h| cost.partial_cmp(&h.cost) != Some(std::cmp::Ordering::Less))
        {
            return;
        }
        if let Some(c) = cache.filter(|c| c.x == x) {
            *held = Some(HeldEbes {
                x: x.to_vec(),
                cost,
                etas: c.etas.clone(),
                h_mats: c.h_mats.clone(),
            });
        }
    }
}

impl TrustRegionWithStop {
    /// `model` only feeds [`resolve_outer_ftol`], which auto-selects `1e-8` for a
    /// pure non-Gaussian (TTE / categorical) non-ODE objective and `1e-6`
    /// otherwise. Hardcoding `1e-6` here would leave `trust_region` stopping 100×
    /// looser than every other optimizer on exactly the near-flat frailty-ω²
    /// ridge #469 tightened it for.
    fn new(
        inner: TrustRegion<Steihaug<Vec<f64>, f64>, f64>, model: &CompiledModel,
        options: &FitOptions,
    ) -> Self {
        Self {
            inner,
            ftol: resolve_outer_ftol(
                model.has_non_gaussian(),
                model.is_ode_based(),
                options.outer_ftol,
            ),
            xtol: options.outer_xtol,
            prev: None,
            stalled_iters: 0,
            ever_progressed: false,
            verbose: options.verbose,
            cancel: options.cancel.clone(),
            held: None,
        }
    }

    /// [`HeldEbes::observe`] on the state an `init`/`next_iter` just returned.
    fn observe_state(&mut self, problem: &Problem<FoceiProblem<'_>>, state: &TrState) {
        let (Some(x), Some(p)) = (state.get_param(), problem.problem.as_ref()) else {
            return;
        };
        let cache = p.grad_cache.lock().unwrap();
        HeldEbes::observe(&mut self.held, x, state.get_cost(), cache.as_ref());
    }

    /// `true` once the run has stalled for a full window **without ever having
    /// made progress** — a trust region that rejects from its very first step has
    /// not converged, it failed to start. Distinct from the converged stop so the
    /// fit can bail out here instead of paying out the whole `maxiter` budget on
    /// a frozen state, and so the warning can name the real cause (the starting
    /// values) rather than telling the user to raise a budget that is not the
    /// problem.
    fn stalled_without_ever_progressing(&self) -> bool {
        !self.ever_progressed && self.stalled_iters >= TRUST_REGION_NO_PROGRESS_ITERS
    }

    /// Record one optimizer iteration; `true` once the run has settled — no
    /// measurable progress for [`TRUST_REGION_NO_PROGRESS_ITERS`] consecutive
    /// iterations, having made progress at some point first. The second half
    /// matters: a trust region that rejects its very first steps has not
    /// converged, it has failed to start.
    fn note_iteration(&mut self, iter: u64, cost: f64, x: Vec<f64>) -> bool {
        if let Some((prev_cost, prev_x)) = self.prev.take() {
            if made_progress(prev_cost, cost, &prev_x, &x, self.ftol, self.xtol) {
                self.ever_progressed = true;
                self.stalled_iters = 0;
            } else {
                self.stalled_iters += 1;
            }
        }
        if self.verbose {
            eprintln!(
                "  TR iter {:>4}: OFV = {:.6}  (stalled {} / {})",
                iter, cost, self.stalled_iters, TRUST_REGION_NO_PROGRESS_ITERS
            );
        }
        self.prev = Some((cost, x));
        self.ever_progressed && self.stalled_iters >= TRUST_REGION_NO_PROGRESS_ITERS
    }
}

impl<'a> Solver<FoceiProblem<'a>, TrState> for TrustRegionWithStop {
    fn name(&self) -> &str {
        "Trust region"
    }

    fn init(
        &mut self, problem: &mut Problem<FoceiProblem<'a>>, state: TrState,
    ) -> Result<(TrState, Option<KV>), Error> {
        let (state, kv) = self.inner.init(problem, state)?;
        self.observe_state(problem, &state);
        Ok((state, kv))
    }

    fn next_iter(
        &mut self, problem: &mut Problem<FoceiProblem<'a>>, state: TrState,
    ) -> Result<(TrState, Option<KV>), Error> {
        let (state, kv) = self.inner.next_iter(problem, state)?;
        self.observe_state(problem, &state);
        Ok((state, kv))
    }

    fn terminate(&mut self, state: &TrState) -> TerminationStatus {
        if crate::cancel::is_cancelled(&self.cancel) {
            return TerminationStatus::Terminated(TerminationReason::SolverExit(
                TRUST_REGION_CANCELLED.to_string(),
            ));
        }
        let x = match state.get_param() {
            Some(p) => p.clone(),
            None => return TerminationStatus::NotTerminated,
        };
        if self.note_iteration(state.get_iter(), state.get_cost(), x) {
            return TerminationStatus::Terminated(TerminationReason::SolverConverged);
        }
        if self.stalled_without_ever_progressing() {
            return TerminationStatus::Terminated(TerminationReason::SolverExit(
                TRUST_REGION_NO_INITIAL_PROGRESS.to_string(),
            ));
        }
        TerminationStatus::NotTerminated
    }
}

/// `SolverExit` reason for a run stopped by a cooperative cancel (#574).
const TRUST_REGION_CANCELLED: &str = "cancelled by user";

/// `SolverExit` reason for a run that rejected every step from iteration 0.
/// Matched by [`classify_termination`] so the warning names the starting values
/// instead of the iteration budget.
const TRUST_REGION_NO_INITIAL_PROGRESS: &str = "made no progress from the starting values";

/// Map an argmin termination status onto `(converged, warning)`.
///
/// Before #1000 every `Ok(_)` from the executor was reported as converged,
/// including the `MaxItersReached` stop that argmin returns for a run which
/// simply exhausted `outer_maxiter` — so a fit that had moved 8 000–11 000 OFV
/// units short of the optimum was labelled `Converged: YES` and its standard
/// errors were computed at a non-stationary point.
///
/// Only a solver-side stop counts as convergence: `SolverConverged` (the
/// no-progress criterion of [`TRUST_REGION_NO_PROGRESS_ITERS`] — *not* a
/// gradient-stationarity test, see that constant for why) and `TargetCostReached`
/// (a caller-set target cost — unreachable here, since we never set one, but
/// honest if it ever is). Everything else — budget exhaustion, Ctrl-C, timeout, a
/// solver bail-out — is reported as not converged with a warning naming the
/// reason.
///
/// The `maxiter` message names the `[fit_options]` key (`maxiter`), not the
/// internal `FitOptions` field, and calls out the case where the budget was too
/// small for the stopping rule to fire *at all* rather than blaming the fit.
fn classify_termination(status: &TerminationStatus, max_iters: u64) -> (bool, Option<String>) {
    match status {
        TerminationStatus::Terminated(TerminationReason::SolverConverged)
        | TerminationStatus::Terminated(TerminationReason::TargetCostReached) => (true, None),
        TerminationStatus::Terminated(TerminationReason::MaxItersReached) => {
            let min_for_convergence = u64::from(TRUST_REGION_NO_PROGRESS_ITERS) + 1;
            let remedy = if max_iters < min_for_convergence {
                format!(
                    "settling cannot even be demonstrated below maxiter = {min_for_convergence} \
                     (the stopping rule needs {TRUST_REGION_NO_PROGRESS_ITERS} consecutive \
                     rejected steps), so raise maxiter above that before reading anything into \
                     this verdict."
                )
            } else {
                "raise maxiter or improve the starting values.".to_string()
            };
            (
                false,
                Some(format!(
                    "Trust-region did not converge: reached the iteration budget \
                     (maxiter = {max_iters}). The estimates and any standard errors are \
                     reported at a non-stationary point; {remedy}"
                )),
            )
        }
        TerminationStatus::Terminated(TerminationReason::SolverExit(reason))
            if reason == TRUST_REGION_NO_INITIAL_PROGRESS =>
        {
            (
                false,
                Some(format!(
                    "Trust-region did not converge: {reason} — every step was rejected from the \
                     first iteration, so the fit never left them. Check the starting values \
                     (`inits_from_nca` helps) and that the model is identifiable on this data."
                )),
            )
        }
        TerminationStatus::Terminated(reason) => {
            (false, Some(format!("Trust-region did not converge: {reason}")))
        }
        // Unreachable: the executor only returns once the state is terminated.
        TerminationStatus::NotTerminated => (
            false,
            Some(
                "Trust-region did not converge: solver stopped without a termination reason"
                    .to_string(),
            ),
        ),
    }
}

/// The point a trust-region fit reports and the gradient quoted with it (#1034, #1052).
///
/// Clamps `best` to `bounds` *before* evaluating `gradient` at it: the trust region
/// is unconstrained and can walk a theta past its bound, and every downstream
/// consumer (`unpack_params`, the covariance step, `packed_estimate`) sees the
/// clamped vector. Taking the gradient at the raw point would report a ‖∂OFV/∂x‖
/// that belongs to a different parameter vector than the estimates it is printed
/// next to. `gradient` is not called when `skip_gradient` is set (a cancelled run).
fn clamped_point_and_gradient<G>(
    mut best: Vec<f64>, bounds: &PackedBounds, skip_gradient: bool, gradient: G,
) -> (Vec<f64>, Option<Vec<f64>>)
where
    G: FnOnce(&Vec<f64>) -> Option<Vec<f64>>,
{
    clamp_to_bounds(&mut best, bounds);
    let grad = if skip_gradient { None } else { gradient(&best) };
    (best, grad)
}

#[cfg(test)]
pub(crate) fn optimize_trust_region(
    model: &CompiledModel, population: &Population, init_params: &ModelParameters,
    options: &FitOptions,
) -> OuterResult {
    optimize_trust_region_seeded(model, population, init_params, options, None)
}

/// `optimize_trust_region` with the first evaluation's EBEs supplied: `first_eval_etas`
/// are the EBEs already solved at the packed, clamped `init_params` (the flat-theta
/// pre-flight's, #2076), so the first inner solve starts at that mode instead of solving
/// it cold a second time. `None` is the cold start.
pub(crate) fn optimize_trust_region_seeded(
    model: &CompiledModel, population: &Population, init_params: &ModelParameters,
    options: &FitOptions, first_eval_etas: Option<&[DVector<f64>]>,
) -> OuterResult {
    let PackedStart { packed: mut x0, bounds, .. } = pack_with_bounds(init_params);
    clamp_to_bounds(&mut x0, &bounds);

    let mut warnings = Vec::new();

    let n_subj = population.subjects.len();
    let n_eta = model.n_eta;

    let nn_reg = crate::estimation::nn_reg::NnRegularizer::build(model, population, options);
    let nn_reg_active = nn_reg.is_active();
    // The post-run clamp below needs the box after `problem` has taken it and
    // argmin has swallowed `problem`. Two `Vec<f64>` copies, against a second
    // `compute_bounds` walk of the same unchanged template (#1252).
    let post_run_bounds = PackedBounds { lower: bounds.lower.clone(), upper: bounds.upper.clone() };
    let hess_stats = std::sync::Arc::<HessStats>::default();
    let problem = FoceiProblem {
        model,
        population,
        options,
        init_params,
        bounds,
        cached_etas: std::sync::Mutex::new(match first_eval_etas {
            Some(etas) if etas.len() == n_subj => etas.to_vec(),
            _ => vec![DVector::zeros(n_eta); n_subj],
        }),
        cached_etas_kind: std::sync::Mutex::new(
            if first_eval_etas.is_some_and(|e| e.len() == n_subj) {
                PrevEtas::ModesHere
            } else {
                PrevEtas::Placeholder
            },
        ),
        grad_cache: std::sync::Mutex::new(None),
        priors: crate::estimation::outer_optimizer::build_prior_set(model, init_params),
        nn_reg,
        hess_stats: std::sync::Arc::clone(&hess_stats),
        qn: std::sync::Mutex::new(None),
    };

    if options.verbose {
        eprintln!("Starting trust-region optimization ({} parameters)...", x0.len());
    }

    let cg_budget =
        options.steihaug_max_iters.unwrap_or_else(|| adaptive_steihaug_budget(x0.len()));

    let subproblem = Steihaug::new().with_max_iters(cg_budget as u64);
    let solver = TrustRegionWithStop::new(
        TrustRegion::new(subproblem)
            .with_radius(1.0)
            .expect("trust region radius must be positive")
            .with_max_radius(10.0)
            .expect("trust region max radius must be positive"),
        model,
        options,
    );

    let max_iters = options.outer_maxiter as u64;
    let result = Executor::new(problem, solver)
        .configure(|state| state.param(x0.clone()).max_iters(max_iters))
        .run();

    // #2799: argmin's own word that the iteration budget ended the run.
    let mut tr_budget_spent = false;
    let (converged, best_x, n_iterations, final_gradient, incumbent_ebes) = match result {
        Ok(res) => {
            tr_budget_spent = matches!(
                res.state().get_termination_status(),
                TerminationStatus::Terminated(TerminationReason::MaxItersReached)
            );
            let (converged, warning) =
                classify_termination(res.state().get_termination_status(), max_iters);
            let n_iterations = res.state().get_iter() as usize;
            if options.verbose {
                eprintln!(
                    "Trust-region finished: {} iters, {}",
                    n_iterations,
                    res.state().get_termination_status()
                );
            }
            let best = res.state().get_best_param().cloned().unwrap_or_else(|| x0.clone());
            let OptimizationResult { problem: mut prob, solver, .. } = res;
            // The box the run started from, not a second `compute_bounds` of the
            // same template (#1252): the box is a property of `init_params`,
            // which has not moved. `problem` owns the original and argmin does
            // not hand it back, so the two vectors were copied aside before the
            // move — cheaper than rebuilding the box, which allocates these two
            // *and* re-walks the packed vector and the FIX mask to build them.
            //
            // Gradient at the returned point, for `FitResult.final_gradient` and
            // so the non-convergence warning can quote how far from stationary
            // the fit stopped. Reuses the executor's problem, and with it the
            // gradient cache — but note that on the *converged* path the run
            // stopped precisely because its last steps were rejected, so `cost()`
            // has already overwritten the cache with the rejected trial point and
            // this misses. Budget one extra gradient evaluation per fit; it is
            // per-fit, not per-iteration. A cancelled run is discarded by `fit()`,
            // so it skips the extra gradient pass.
            let (vec, grad) = clamped_point_and_gradient(
                best,
                &post_run_bounds,
                crate::cancel::is_cancelled(&options.cancel),
                |x| prob.gradient(x).ok(),
            );
            // The optimizer's own EBEs at its best point, for the #833 comparison below
            // (#2097): held by the solver as each best point was accepted, not read
            // back from the cache, which the last (possibly rejected) trial owns.
            let incumbent_ebes = solver.held;
            print_hess_summary(options, &hess_stats, Some(n_iterations));
            if let Some(mut w) = warning {
                if let Some(g) = grad.as_deref() {
                    // Under covariate-NN regularization this gradient is of the
                    // penalized objective the optimizer minimised, not of the
                    // reported OFV — label it as such.
                    let label =
                        if nn_reg_active { "∂(OFV + NN penalty)/∂x" } else { "∂OFV/∂x" };
                    w.push_str(&format!(" Final ‖{label}‖ = {:.3e}.", l2_norm(g)));
                }
                warnings.push(w);
            }
            (converged, vec, n_iterations, grad, incumbent_ebes)
        }
        Err(e) => {
            if options.verbose {
                eprintln!("Trust-region stopped: {}", e);
            }
            print_hess_summary(options, &hess_stats, None);
            warnings.push(format!("Trust-region did not converge: {}", e));
            (false, x0.clone(), 0, None, None)
        }
    };

    let final_params = unpack_params(&best_x, init_params);
    // The final EBEs, on the rules the NLopt leg uses (#2097). With the optimizer's own
    // EBEs at hand, `final_ebe_check` re-solves cold and reports that solve unless it
    // missed them (#833), then the best of the cold, a re-solve seeded from them, and
    // they themselves — so a fit whose cold solve reproduces its optimizer's EBEs is
    // unchanged — and raises the #833, #1565 and #2013 `W_EBE_START_DEPENDENT` forms.
    // Without them (no best point was ever held) the cold solve is reported, as before,
    // with the subjects its screen moved.
    let mut converged = converged;
    let (final_ehs, final_hms, final_kappas, final_ofv) = match incumbent_ebes {
        Some(held) => {
            // IOV is refused on this path (`validation.rs`), so there are no κ̂.
            let no_kappas = vec![Vec::new(); population.subjects.len()];
            // The held EBEs belong to argmin's best point, which `best_x` is unless the
            // clamp moved it. When it did, they are not this point's — their `H` is
            // another point's curvature — so they only seed a warm re-solve here, the
            // optimizer's EBEs carried to the reported estimates (as the NLopt leg's
            // `IncumbentSolve` seeds without being scored off its own point).
            let (etas, h_mats) = if held.x == best_x {
                (held.etas, held.h_mats)
            } else {
                let mu_k = compute_mu_k(model, &final_params.theta, options.mu_referencing);
                let s = final_inner_solve(
                    model,
                    population,
                    &final_params,
                    &mu_k,
                    Some(&held.etas),
                    options,
                );
                (s.etas, s.h_mats)
            };
            let incumbent = score_final_ebes(
                model,
                population,
                &final_params,
                (etas, h_mats, no_kappas),
                options,
            );
            let (reported, ebe_warnings) = final_ebe_check(
                model,
                population,
                &final_params,
                incumbent,
                true,
                options,
                &mut converged,
            );
            warnings.extend(ebe_warnings);
            reported
        }
        None => {
            let final_mu_k = compute_mu_k(model, &final_params.theta, options.mu_referencing);
            let FinalInnerSolve { etas, h_mats, kappas, screen_moved_ids, kink_stall_ids, .. } =
                final_inner_solve(model, population, &final_params, &final_mu_k, None, options);
            warnings.extend(ebe_screen_moved_warning(&screen_moved_ids));
            warnings.extend(ebe_not_stationary_warning(&kink_stall_ids));
            score_final_ebes(model, population, &final_params, (etas, h_mats, kappas), options)
        }
    };

    if options.verbose {
        eprintln!("Final OFV = {:.6}", final_ofv);
    }

    // A settled run whose objective is not a real population OFV has not
    // converged to anything: `ofv_fixed` clamps a blown-up objective to a ~1e20
    // sentinel, and the no-progress rule can settle on that sentinel or on any
    // other diverged value. `is_finite()` is *not* enough — the sentinel is
    // finite — so this uses the same validity cutoff the multi-start ranking
    // applies (`DIVERGENCE_OFV`).
    //
    // #1303 moved the demotion itself into the shared gate, so this engine, the
    // NLopt and built-in descents, Gauss–Newton, the MCEM family and `fit()`'s
    // own assembly all apply one rule and emit one message. The local
    // `warnings.is_empty()` guard the reason used to sit behind went with it: a
    // trust region that both stalled *and* landed on a `NaN` said only the first,
    // and the second is the one that invalidates every derived quantity.
    if let Some(w) = gate_converged_on_objective(&mut converged, final_ofv) {
        warnings.push(w);
    }

    let out = crate::estimation::covariance::run_covariance_step(
        final_ofv,
        &best_x,
        init_params,
        model,
        population,
        &final_ehs,
        &final_hms,
        &final_kappas,
        options,
        options.verbose.then_some("Computing covariance matrix..."),
    );
    let crate::estimation::covariance::CovStepOutcome {
        matrix: covariance_matrix,
        wall_time_secs: covariance_wall_time_secs,
        warnings: cov_warnings,
        sir_fallback_proposal,
        method: covariance_method,
        newton_decrement,
        non_stationary_optimum,
    } = out;
    warnings.extend(cov_warnings);
    // #2785: a trust region that stopped on a small step is not thereby at a minimum.
    crate::estimation::covariance::demote_non_stationary_optimum(
        non_stationary_optimum,
        &mut converged,
        &mut warnings,
    );

    OuterResult {
        ofv: final_ofv,
        converged,
        // Outer trust-region iterations actually run. This is the number the
        // convergence verdict is about — `io/output.rs` prints it right next to
        // the "reached the iteration budget (maxiter = N)" warning, so a
        // hardcoded 0 contradicted the message beside it.
        n_iterations,
        eta_hats: final_ehs,
        h_matrices: final_hms,
        kappas: final_kappas,
        covariance_matrix,
        covariance_method,
        covariance_wall_time_secs,
        warnings,
        final_gradient_source: final_gradient.as_ref().map(|_| "optimizer".to_string()),
        final_gradient,
        sir_fallback_proposal,
        // The exact packed vector this stage's inline covariance step used
        // (`compute_covariance(&best_x, …)` above). The trust-region optimizer
        // works in packed Cholesky space, so `best_x`'s omega block is the exact
        // factor `L`; carrying it lets `run_covariance` reproduce this covariance
        // step bit-for-bit instead of re-decomposing `omega` (#816 follow-up).
        packed_estimate: Some(best_x.clone()),
        newton_decrement,
        eval_budget_spent: tr_budget_spent,
        ..OuterResult::from_params(final_params)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    // Production code goes through `pack_with_bounds` (#1252); these two are
    // still the clearest way for a test to build a box or a packed vector on
    // its own, so they are imported here rather than at module scope.
    use crate::estimation::parameterization::{compute_bounds, pack_params};

    /// #1052: the reported gradient is taken at the *clamped* point. A stub gradient
    /// records the vector it was called with; a revert to gradient-then-clamp hands it
    /// the raw out-of-box point and fails the first assertion. The fixture straddles
    /// the box on both sides (one coordinate above, one below, one inside) so the
    /// clamp provably moves the point — `assert_ne!` pins that, or the test would pass
    /// vacuously under either ordering.
    #[test]
    fn final_gradient_is_taken_at_the_clamped_point() {
        let bounds = PackedBounds { lower: vec![-1.0, -1.0, -1.0], upper: vec![1.0, 1.0, 1.0] };
        let raw = vec![3.5, -2.0, 0.25];
        let clamped = vec![1.0, -1.0, 0.25];
        assert_ne!(raw, clamped, "fixture must leave the box");

        let mut seen: Option<Vec<f64>> = None;
        let (x, grad) = clamped_point_and_gradient(raw.clone(), &bounds, false, |p| {
            seen = Some(p.clone());
            Some(p.iter().map(|v| 2.0 * v).collect())
        });
        assert_eq!(
            seen.as_deref(),
            Some(clamped.as_slice()),
            "gradient must be evaluated at the clamped point, not the raw best param"
        );
        assert_eq!(x, clamped, "the returned point must be the clamped one");
        assert_eq!(grad, Some(vec![2.0, -2.0, 0.5]));

        // A cancelled run skips the extra gradient pass but still reports the clamped point.
        let mut called = false;
        let (x, grad) = clamped_point_and_gradient(raw, &bounds, true, |_| {
            called = true;
            Some(vec![0.0; 3])
        });
        assert!(!called, "a cancelled run must not pay for the gradient");
        assert!(grad.is_none());
        assert_eq!(x, clamped);
    }

    /// #3638: an indefinite exact Hessian becomes positive definite with the same
    /// eigenvectors, a positive definite well-conditioned one passes through unchanged, and a
    /// held coordinate stays zero.
    #[test]
    fn positive_definite_surrogate_flips_negative_curvature_and_keeps_a_pd_matrix() {
        let pd = DMatrix::from_row_slice(2, 2, &[4.0, 1.0, 1.0, 3.0]);
        let same = positive_definite_surrogate(&pd, &[true, true]);
        assert!((&same - &pd).abs().max() < 1e-12);

        let indef = DMatrix::from_row_slice(2, 2, &[2.0, 0.0, 0.0, -5.0]);
        let s = positive_definite_surrogate(&indef, &[true, true]);
        assert!((s[(0, 0)] - 2.0).abs() < 1e-12 && (s[(1, 1)] - 5.0).abs() < 1e-12);

        // Held middle coordinate: its row and column stay zero, the rest is untouched.
        let m = DMatrix::from_row_slice(3, 3, &[2.0, 9.0, 0.0, 9.0, 9.0, 0.0, 0.0, 0.0, 3.0]);
        let h = positive_definite_surrogate(&m, &[true, false, true]);
        assert_eq!((h[(1, 1)], h[(0, 1)], h[(1, 2)]), (0.0, 0.0, 0.0));
        assert!((h[(0, 0)] - 2.0).abs() < 1e-12 && (h[(2, 2)] - 3.0).abs() < 1e-12);

        // A singular matrix is floored, never left singular.
        let sing = DMatrix::from_row_slice(2, 2, &[1.0, 1.0, 1.0, 1.0]);
        let f = positive_definite_surrogate(&sing, &[true, true]);
        assert!(f.symmetric_eigenvalues().min() > 0.0);
        // Symmetric input asymmetry is averaged out.
        let asym = DMatrix::from_row_slice(2, 2, &[2.0, 1.0, 3.0, 2.0]);
        let a = positive_definite_surrogate(&asym, &[true, true]);
        assert!((a[(0, 1)] - a[(1, 0)]).abs() < 1e-12);
        // Nothing free: all zero.
        assert_eq!(positive_definite_surrogate(&pd, &[false, false]).abs().max(), 0.0);
    }

    /// #3638: the `auto` gate. A single outer product has rank one, so two free coordinates are
    /// rank-deficient; a full-rank sum is not; held coordinates do not count; and a zero matrix
    /// (stationary start) is not "deficient".
    #[test]
    fn bhhh_rank_deficiency_gate() {
        let d = [1.0, 2.0];
        let one: Vec<Vec<f64>> =
            (0..2).map(|i| (0..2).map(|j| 4.0 * d[i] * d[j]).collect()).collect();
        assert!(bhhh_is_rank_deficient(&one, &[true, true]));
        assert!(!bhhh_is_rank_deficient(&one, &[true, false]));
        let full = vec![vec![5.0, 1.0], vec![1.0, 4.0]];
        assert!(!bhhh_is_rank_deficient(&full, &[true, true]));
        assert!(!bhhh_is_rank_deficient(&vec![vec![0.0; 2]; 2], &[true, true]));
        assert!(!bhhh_is_rank_deficient(&full, &[false, false]));
        // Ill-conditioned (condition number 1e10) counts as deficient.
        let ill = vec![vec![1e10, 0.0], vec![0.0, 1.0]];
        assert!(bhhh_is_rank_deficient(&ill, &[true, true]));
        // A NaN gradient row: not served (the step keeps BHHH). Without the guard the
        // eigen-solver returns a NaN eigenvalue here and the gate answers "deficient".
        let nan = vec![vec![f64::NAN, 0.0], vec![0.0, 1.0]];
        assert!(!bhhh_is_rank_deficient(&nan, &[true, true]));
        // A NaN in a held coordinate does not mask a deficient free block.
        let mut held_nan: Vec<Vec<f64>> =
            one.iter().map(|r| [r.clone(), vec![0.0]].concat()).collect();
        held_nan.push(vec![0.0, 0.0, f64::NAN]);
        assert!(bhhh_is_rank_deficient(&held_nan, &[true, true, false]));
    }

    #[test]
    fn test_adaptive_steihaug_budget() {
        // Typical NLME: 7 params → ceil(sqrt(7))=3, clamped to 5.
        assert_eq!(adaptive_steihaug_budget(7), 5);
        // Medium model: 16 params → ceil(sqrt(16))=4, clamped to 5.
        assert_eq!(adaptive_steihaug_budget(16), 5);
        // Larger model: 25 params → ceil(sqrt(25))=5.
        assert_eq!(adaptive_steihaug_budget(25), 5);
        // Growth visible: 50 params → ceil(sqrt(50))=8.
        assert_eq!(adaptive_steihaug_budget(50), 8);
        // Very large: 100 params → ceil(sqrt(100))=10.
        assert_eq!(adaptive_steihaug_budget(100), 10);
        // Budget never exceeds n_params.
        assert!(adaptive_steihaug_budget(4) <= 4.max(5));
    }

    /// #816 follow-up regression: the trust-region optimizer works in packed
    /// Cholesky space, so its covariance step uses the optimizer's exact factor
    /// `L`. It must carry `packed_estimate` so a standalone `run_covariance`
    /// reproduces the inline covariance bit-for-bit. Fails if the return regresses
    /// to `None` (which would silently drop the standalone step back to the
    /// re-decomposition fallback that diverges on ill-conditioned ω).
    #[test]
    fn trust_region_carries_packed_estimate() {
        use crate::estimation::parameterization::packed_len;
        use crate::io::datareader::read_nonmem_csv;
        use crate::parser::model_parser::parse_model_file;
        use std::path::Path;

        let model = parse_model_file(Path::new("examples/warfarin.ferx"))
            .expect("warfarin model must parse");
        let population = read_nonmem_csv(Path::new("data/warfarin.csv"), None, None)
            .expect("warfarin data must load");
        // One outer step, no covariance step: only assert propagation, stay fast.
        let opts = FitOptions {
            outer_maxiter: 1,
            run_covariance_step: false,
            verbose: false,
            ..FitOptions::default()
        };
        let res = optimize_trust_region(&model, &population, &model.default_params, &opts);
        let packed = res.packed_estimate.expect("trust_region must carry packed_estimate");
        assert_eq!(packed.len(), packed_len(&model.default_params));
    }

    /// Verify the dynamic cache-state contract between `cost()` and `compute_ad_grads()`:
    ///
    /// 1. `cost(x)` writes a partial sentinel (`per_subj_grads.is_empty()`).
    /// 2. `compute_ad_grads(x)` on the same x upgrades to a full entry
    ///    (`!per_subj_grads.is_empty()`).
    /// 3. `compute_ad_grads(x)` on a *different* x (miss path) also produces a
    ///    full entry — the fallback still works without a preceding `cost()`.
    /// #2097 review: the EBEs the final #833 comparison treats as the optimizer's own are
    /// the ones its best objective was scored on, not whatever the cache holds at the
    /// end. A rejected trial overwrites the cache at another `x`; the held state must
    /// keep the accepted point's EBEs through it, and move only to a strictly lower cost
    /// whose cache is keyed by that point.
    ///
    /// Mutations: dropping the `x` key on the cache (taking a rejected trial's EBEs),
    /// or the strictly-lower rule, each fail an assertion below.
    #[test]
    fn held_ebes_follow_the_best_accepted_point_through_a_rejected_trial() {
        let cache = |x: f64, eta: f64| GradCache {
            x: vec![x],
            etas: vec![DVector::from_element(1, eta)],
            h_mats: vec![DMatrix::from_element(1, 1, eta)],
            per_subj_grads: vec![],
        };
        let eta_of = |h: &Option<HeldEbes>| h.as_ref().map(|h| (h.x[0], h.cost, h.etas[0][0]));
        let mut held = None;

        // init: the start point, scored with EBEs η = 1.
        HeldEbes::observe(&mut held, &[0.0], 10.0, Some(&cache(0.0, 1.0)));
        assert_eq!(eta_of(&held), Some((0.0, 10.0, 1.0)));
        // A rejected trial at x = 1 scored with η = 7: the state stays at x = 0.
        HeldEbes::observe(&mut held, &[0.0], 10.0, Some(&cache(1.0, 7.0)));
        assert_eq!(eta_of(&held), Some((0.0, 10.0, 1.0)), "the trial's EBEs taken");
        // An accepted step to x = 2 with η = 2.
        HeldEbes::observe(&mut held, &[2.0], 8.0, Some(&cache(2.0, 2.0)));
        assert_eq!(eta_of(&held), Some((2.0, 8.0, 2.0)), "the accepted step not taken");
        // A lower cost the cache is not keyed by, a tie, a higher cost and a `NaN` all
        // leave it.
        HeldEbes::observe(&mut held, &[3.0], 5.0, Some(&cache(4.0, 9.0)));
        HeldEbes::observe(&mut held, &[3.0], 8.0, Some(&cache(3.0, 9.0)));
        HeldEbes::observe(&mut held, &[3.0], 9.0, Some(&cache(3.0, 9.0)));
        HeldEbes::observe(&mut held, &[3.0], f64::NAN, Some(&cache(3.0, 9.0)));
        HeldEbes::observe(&mut held, &[3.0], 1.0, None);
        assert_eq!(eta_of(&held), Some((2.0, 8.0, 2.0)));
    }

    /// #2097 review: through argmin itself, the solver holds EBEs for exactly the point
    /// and objective `get_best_param()` / `get_best_cost()` report — the `init` and
    /// `next_iter` hooks are what keep it there. Warfarin at `outer_maxiter = 3`, the
    /// budget `trust_region_maxiter_exhaustion_is_not_converged` runs at 2.
    ///
    /// Mutation: removing either `observe_state` call leaves `held` unset or stale, and
    /// the held point then is not the best one.
    #[test]
    fn the_solver_holds_the_ebes_of_its_best_point() {
        use crate::estimation::parameterization::{clamp_to_bounds, compute_bounds, pack_params};
        use crate::io::datareader::read_nonmem_csv;
        use crate::parser::model_parser::parse_model_file;
        use std::path::Path;

        let model = parse_model_file(Path::new("examples/warfarin.ferx"))
            .expect("warfarin model must parse");
        let population = read_nonmem_csv(Path::new("data/warfarin.csv"), None, None)
            .expect("warfarin data must load");
        let options = FitOptions { verbose: false, ..FitOptions::default() };
        let bounds = compute_bounds(&model.default_params);
        let mut x0 = pack_params(&model.default_params);
        clamp_to_bounds(&mut x0, &bounds);
        let n_subj = population.subjects.len();
        let problem = FoceiProblem {
            model: &model,
            population: &population,
            options: &options,
            init_params: &model.default_params,
            bounds,
            cached_etas: std::sync::Mutex::new(vec![DVector::zeros(model.n_eta); n_subj]),
            cached_etas_kind: std::sync::Mutex::new(PrevEtas::Placeholder),
            grad_cache: std::sync::Mutex::new(None),
            hess_stats: Default::default(),
            qn: std::sync::Mutex::new(None),
            nn_reg: crate::estimation::nn_reg::NnRegularizer::build(&model, &population, &options),
            priors: crate::estimation::outer_optimizer::build_prior_set(
                &model,
                &model.default_params,
            ),
        };
        let solver = TrustRegionWithStop::new(
            TrustRegion::new(Steihaug::new().with_max_iters(20))
                .with_radius(1.0)
                .unwrap()
                .with_max_radius(10.0)
                .unwrap(),
            &model,
            &options,
        );
        let res = Executor::new(problem, solver)
            .configure(|state| state.param(x0.clone()).max_iters(3))
            .run()
            .expect("the trust region runs");
        let best_x = res.state().get_best_param().cloned().expect("a best point");
        let best_cost = res.state().get_best_cost();
        let held = res.solver.held.as_ref().expect("the solver holds EBEs");
        assert_ne!(best_x, x0, "premise: the run left its start");
        assert_eq!(held.x, best_x, "the held EBEs are another point's");
        assert_eq!(held.cost, best_cost);
        assert_eq!(held.etas.len(), n_subj);
        // They are the EBEs the best objective was computed from: re-scoring them at
        // that point gives the same number.
        let p = res.problem.problem.as_ref().unwrap();
        assert_eq!(p.ofv_fixed(&best_x, &held.etas, &held.h_mats), best_cost);
    }

    #[test]
    fn test_grad_cache_sentinel_invariant() {
        use crate::estimation::parameterization::{clamp_to_bounds, compute_bounds, pack_params};
        use crate::io::datareader::read_nonmem_csv;
        use crate::parser::model_parser::parse_model_file;
        use argmin::core::CostFunction;
        use std::path::Path;

        let model = parse_model_file(Path::new("examples/warfarin.ferx"))
            .expect("warfarin model must parse");
        let population = read_nonmem_csv(Path::new("data/warfarin.csv"), None, None)
            .expect("warfarin data must load");
        let options = FitOptions::default();
        let bounds = compute_bounds(&model.default_params);
        let mut x0 = pack_params(&model.default_params);
        clamp_to_bounds(&mut x0, &bounds);
        let n_subj = population.subjects.len();
        let n_eta = model.n_eta;

        let problem = FoceiProblem {
            model: &model,
            population: &population,
            options: &options,
            init_params: &model.default_params,
            bounds,
            cached_etas: std::sync::Mutex::new(vec![nalgebra::DVector::zeros(n_eta); n_subj]),
            cached_etas_kind: std::sync::Mutex::new(PrevEtas::Placeholder),
            grad_cache: std::sync::Mutex::new(None),
            hess_stats: Default::default(),
            qn: std::sync::Mutex::new(None),
            nn_reg: crate::estimation::nn_reg::NnRegularizer::build(&model, &population, &options),
            priors: crate::estimation::outer_optimizer::build_prior_set(
                &model,
                &model.default_params,
            ),
        };

        // 1. Before cost(): cache is None.
        assert!(
            problem.grad_cache.lock().unwrap().is_none(),
            "cache must be empty before any call"
        );

        // 2. After cost(x0): partial sentinel written — x matches, per_subj_grads empty.
        let _ = problem.cost(&x0).expect("cost() must not fail");
        {
            let cache = problem.grad_cache.lock().unwrap();
            let c = cache.as_ref().expect("cost() must populate grad_cache");
            assert_eq!(c.x, x0, "cost() must write the current x into grad_cache");
            assert!(
                c.per_subj_grads.is_empty(),
                "cost() must write the partial sentinel (empty per_subj_grads)"
            );
        }

        // 3. After compute_ad_grads(x0): full entry — same x, per_subj_grads populated.
        let _ = problem.compute_ad_grads(&x0);
        {
            let cache = problem.grad_cache.lock().unwrap();
            let c = cache.as_ref().expect("compute_ad_grads() must populate grad_cache");
            assert_eq!(c.x, x0, "grad_cache x must still match x0 after full AD pass");
            assert!(
                !c.per_subj_grads.is_empty(),
                "compute_ad_grads() must upgrade sentinel to a full entry"
            );
            assert_eq!(
                c.per_subj_grads.len(),
                n_subj,
                "per_subj_grads must have one entry per subject"
            );
        }

        // 4. compute_ad_grads on a different x (miss path) must still produce a full entry.
        let x_other: Vec<f64> = x0.iter().map(|v| v + 0.01).collect();
        let _ = problem.compute_ad_grads(&x_other);
        {
            let cache = problem.grad_cache.lock().unwrap();
            let c = cache.as_ref().expect("miss path must populate grad_cache");
            assert_eq!(c.x, x_other, "miss path must write x_other into grad_cache");
            assert!(
                !c.per_subj_grads.is_empty(),
                "miss path must produce a full entry without a preceding cost() call"
            );
        }
    }

    /// #1778, the trust-region call site: on a TTE model with η, whose fixed-EBE score
    /// drops `∂_η log|H̃| · dη̂/dθ`, `gradient()` must be the total derivative `2·Σ dᵢ` (the
    /// exact adjoint) at the EBEs `compute_ad_grads` solved. Dies if the rows fall back to
    /// the fixed-mode score (the gradient to the biased `2·Σ gᵢ`).
    #[cfg(feature = "survival")]
    #[test]
    fn gradient_is_the_total_derivative_on_a_tte_model_with_eta() {
        use crate::estimation::parameterization::{clamp_to_bounds, compute_bounds, pack_params};
        use argmin::core::Gradient;

        let src = std::fs::read_to_string("examples/tte_exponential.ferx").expect("model file");
        let model = crate::parser::model_parser::parse_model_string(&src).expect("parse");
        assert!(crate::estimation::gauss_newton::fixed_ebe_score_drops_ebe_response(&model));
        let (population, _) = crate::api::read_population_for(
            &model,
            &None,
            "data/tte_exponential.csv",
            None,
            None,
            None,
            &[],
        )
        .expect("data");
        let options = FitOptions::default();
        let bounds = compute_bounds(&model.default_params);
        let mut x0 = pack_params(&model.default_params);
        clamp_to_bounds(&mut x0, &bounds);
        let n_subj = population.subjects.len();
        let problem = FoceiProblem {
            model: &model,
            population: &population,
            options: &options,
            init_params: &model.default_params,
            bounds,
            cached_etas: std::sync::Mutex::new(vec![nalgebra::DVector::zeros(model.n_eta); n_subj]),
            cached_etas_kind: std::sync::Mutex::new(PrevEtas::Placeholder),
            grad_cache: std::sync::Mutex::new(None),
            hess_stats: Default::default(),
            qn: std::sync::Mutex::new(None),
            nn_reg: crate::estimation::nn_reg::NnRegularizer::build(&model, &population, &options),
            priors: crate::estimation::outer_optimizer::build_prior_set(
                &model,
                &model.default_params,
            ),
        };

        let (etas, h_mats, _) = problem.compute_ad_grads(&x0);
        let g = problem.gradient(&x0).expect("gradient");
        // `dᵢ`: the exact total derivative (the adjoint at the mode), and the reconverged
        // difference as a loose cross-check of it.
        let mut want = vec![0.0_f64; x0.len()];
        let mut fd = vec![0.0_f64; x0.len()];
        let mut raw = vec![0.0_f64; x0.len()];
        let pt = crate::sens::ode_provider::adjoint::PackedPoint::new(&model.default_params, &x0)
            .unwrap();
        let fixed = crate::estimation::parameterization::packed_fixed_mask(&model.default_params);
        for (i, subject) in population.subjects.iter().enumerate() {
            let di = crate::sens::ode_provider::adjoint::subject_adjoint_gradient_at(
                &model,
                subject,
                &pt,
                etas[i].as_slice(),
                crate::sens::ode_provider::adjoint::Objective::Focei,
            )
            .expect("in the adjoint's scope");
            let (_, gi) = crate::estimation::gauss_newton::subject_nll_pop_grad(
                &x0,
                &model.default_params,
                &model,
                &population,
                i,
                &etas[i],
                &h_mats[i],
                &[],
                &problem.bounds,
                &options,
            );
            let fi = crate::estimation::outer_optimizer::subject_reconverged_fd_gradient(
                &x0,
                &model.default_params,
                &model,
                subject,
                &etas[i],
                &problem.bounds,
                &options,
            );
            for k in 0..x0.len() {
                if !fixed[k] {
                    want[k] += 2.0 * di[k];
                }
                fd[k] += 2.0 * fi[k];
                raw[k] += 2.0 * gi[k];
            }
        }
        assert!(
            g.iter().chain(&want).chain(&fd).chain(&raw).all(|v| v.is_finite()),
            "every side must be finite: gradient {g:?}, exact {want:?}, reconverged {fd:?}, raw {raw:?}"
        );
        let vs_fd = want.iter().zip(&fd).fold(0.0_f64, |m, (a, b)| m.max((a - b).abs()));
        // The reconverged difference's own error at its step and the inner tolerance.
        assert!(vs_fd < 1e-4, "exact vs reconverged {vs_fd:.3e}");
        let off = g.iter().zip(&want).fold(0.0_f64, |m, (a, b)| m.max((a - b).abs()));
        let raw_gap = raw.iter().zip(&want).fold(0.0_f64, |m, (a, b)| m.max((a - b).abs()));
        eprintln!("[#1778] trust-region: ‖g − 2Σd‖∞ = {off:.3e}, ‖2Σg − 2Σd‖∞ = {raw_gap:.3e}");
        // The gradient sums the rows `dᵢ` themselves: 1e-10 allows for summation-order
        // rounding. The raw gap was measured at 2.435e-1; 5e-2 is 4.9× under it.
        assert!(
            off < 1e-10,
            "the trust-region gradient must be the total derivative, off by {off:.3e}"
        );
        assert!(
            raw_gap > 5e-2,
            "fixture precondition: the raw score must be visibly biased, gap {raw_gap:.3e}"
        );
    }

    /// TR subproblem must respect the trust radius for a range of radii.
    #[test]
    fn test_solve_trust_region_subproblem_respects_radius() {
        let g = DVector::from_vec(vec![1.0, -2.0]);
        let h = DMatrix::from_row_slice(2, 2, &[4.0, 1.0, 1.0, 3.0]); // PD
        for &delta in &[0.1_f64, 0.5, 1.0, 5.0] {
            let step = solve_trust_region_subproblem(&g, &h, delta, 20);
            assert!(
                step.norm() <= delta * (1.0 + 1e-8),
                "‖step‖ = {:.6} > Δ = {} (violation)",
                step.norm(),
                delta
            );
        }
    }

    /// The step must decrease the quadratic model q(δ) = ½ δᵀ H δ + gᵀ δ < 0.
    #[test]
    fn test_solve_trust_region_subproblem_improves_quadratic_model() {
        let g = DVector::from_vec(vec![1.0, -2.0]);
        let h = DMatrix::from_row_slice(2, 2, &[4.0, 1.0, 1.0, 3.0]);
        let delta = solve_trust_region_subproblem(&g, &h, 1.0, 20);
        let q = 0.5 * delta.dot(&(h * &delta)) + g.dot(&delta);
        assert!(q < 0.0, "quadratic model must decrease: q = {:.6}", q);
    }

    /// With a Hessian that has a negative eigenvalue, the step must reach the
    /// TR boundary (Steihaug terminates at the boundary on negative curvature).
    #[test]
    fn test_solve_trust_region_subproblem_negative_curvature() {
        // H = diag(-1, 2) has a negative eigenvalue along e₁.
        // g must point along e₁ so the initial CG direction d = -g = [-1, 0]
        // immediately encounters d·Hd = -1 < 0 and triggers the boundary step.
        let g = DVector::from_vec(vec![1.0, 0.0]);
        let h = DMatrix::from_row_slice(2, 2, &[-1.0, 0.0, 0.0, 2.0]);
        let trust_radius = 1.0;
        let step = solve_trust_region_subproblem(&g, &h, trust_radius, 20);
        // Step must reach the boundary, not panic.
        assert!(
            (step.norm() - trust_radius).abs() < 1e-8,
            "negative curvature: ‖step‖ = {:.8} should equal Δ = {}",
            step.norm(),
            trust_radius
        );
    }

    /// `boundary_step` with d ≈ 0: the function must return a point on the sphere
    /// (‖result‖ = delta) rather than panicking or producing a degenerate step.
    /// This edge case is unreachable from the normal Steihaug flow but the guard
    /// (`d_sq < 1e-30`) is present and must be tested independently.
    #[test]
    fn test_boundary_step_near_zero_d() {
        // p is inside the ball; d is effectively zero.
        let p = DVector::from_vec(vec![0.3, 0.4]); // ‖p‖ = 0.5
        let d = DVector::from_vec(vec![0.0, 0.0]);
        let delta = 1.0;
        let result = boundary_step(&p, &d, delta);
        // With d ≈ 0 the function projects p onto the sphere.
        let result_norm = result.norm();
        assert!(
            (result_norm - delta).abs() < 1e-10,
            "boundary_step(d≈0): ‖result‖ = {result_norm:.8} should equal Δ = {delta}"
        );
    }

    #[test]
    fn test_steihaug_budget_option_none_uses_adaptive() {
        let options = FitOptions::default();
        assert!(options.steihaug_max_iters.is_none());
        // Simulate what optimize_trust_region does for n_params = 8.
        let budget = options.steihaug_max_iters.unwrap_or_else(|| adaptive_steihaug_budget(8));
        assert_eq!(budget, 5); // ceil(sqrt(8))=3, clamped to 5
    }

    #[test]
    fn test_steihaug_budget_option_some_pins_value() {
        let mut options = FitOptions::default();
        options.steihaug_max_iters = Some(20);
        let budget = options.steihaug_max_iters.unwrap_or_else(|| adaptive_steihaug_budget(8));
        assert_eq!(budget, 20);
    }

    // --- #1000: convergence reporting -----------------------------------------

    /// The whole defect in #1000 is this mapping: argmin returns `Ok(_)` for
    /// *every* normal termination, so treating the `Result` discriminant as the
    /// convergence verdict reported a budget-exhausted run as converged.
    #[test]
    fn classify_termination_only_calls_solver_side_stops_converged() {
        let (conv, warn) = classify_termination(
            &TerminationStatus::Terminated(TerminationReason::SolverConverged),
            300,
        );
        assert!(conv);
        assert!(warn.is_none());

        let (conv, warn) = classify_termination(
            &TerminationStatus::Terminated(TerminationReason::TargetCostReached),
            300,
        );
        assert!(conv, "a caller-set target cost is a deliberate stop");
        assert!(warn.is_none());

        // The regression: MaxItersReached must not read as convergence, and must
        // name the budget it exhausted.
        let (conv, warn) = classify_termination(
            &TerminationStatus::Terminated(TerminationReason::MaxItersReached),
            300,
        );
        assert!(!conv, "budget exhaustion is not convergence");
        let warn = warn.expect("MaxItersReached must warn");
        // Names the `[fit_options]` key the user can actually set — `maxiter`,
        // not the internal `outer_maxiter` field.
        assert!(warn.contains("maxiter = 300"), "{warn}");
        assert!(!warn.contains("outer_maxiter"), "{warn}");
        assert!(warn.contains("raise maxiter"), "{warn}");

        for reason in [
            TerminationReason::Interrupt,
            TerminationReason::Timeout,
            TerminationReason::SolverExit("bail".to_string()),
        ] {
            let (conv, warn) = classify_termination(&TerminationStatus::Terminated(reason), 300);
            assert!(!conv);
            assert!(warn.is_some());
        }

        let (conv, warn) = classify_termination(&TerminationStatus::NotTerminated, 300);
        assert!(!conv);
        assert!(warn.is_some());
    }

    /// Reaching the no-progress stop costs at least
    /// `TRUST_REGION_NO_PROGRESS_ITERS + 1` outer iterations, so a smaller budget
    /// makes `Converged: NO` structural rather than a verdict on the fit. The
    /// warning has to say so instead of telling the user to "improve the starting
    /// values" for a run that was never allowed to demonstrate settling.
    #[test]
    fn classify_termination_flags_a_budget_too_small_to_ever_converge() {
        let floor = u64::from(TRUST_REGION_NO_PROGRESS_ITERS) + 1;

        let (_, warn) = classify_termination(
            &TerminationStatus::Terminated(TerminationReason::MaxItersReached),
            floor - 1,
        );
        let warn = warn.expect("MaxItersReached must warn");
        assert!(
            warn.contains(&format!("cannot even be demonstrated below maxiter = {floor}")),
            "{warn}"
        );
        assert!(!warn.contains("improve the starting values"), "{warn}");

        // At the floor and above it is an ordinary budget verdict again.
        let (_, warn) = classify_termination(
            &TerminationStatus::Terminated(TerminationReason::MaxItersReached),
            floor,
        );
        let warn = warn.expect("MaxItersReached must warn");
        assert!(warn.contains("improve the starting values"), "{warn}");
        assert!(!warn.contains("cannot even be demonstrated"), "{warn}");
    }

    /// A run that rejected every step from iteration 0 gets its own reason, so
    /// the warning points at the starting values rather than at a budget that was
    /// never the constraint.
    #[test]
    fn classify_termination_names_the_starting_values_when_nothing_ever_moved() {
        let (conv, warn) = classify_termination(
            &TerminationStatus::Terminated(TerminationReason::SolverExit(
                TRUST_REGION_NO_INITIAL_PROGRESS.to_string(),
            )),
            500,
        );
        assert!(!conv, "a run that never started has not converged");
        let warn = warn.expect("the no-initial-progress exit must warn");
        assert!(warn.contains(TRUST_REGION_NO_INITIAL_PROGRESS), "{warn}");
        // Not just argmin's `Display` echo of the exit string — the arm has to
        // add the remedy, which is what distinguishes it from the generic
        // solver-bail-out branch.
        assert!(warn.contains("`inits_from_nca` helps"), "{warn}");
        assert!(warn.contains("every step was rejected"), "{warn}");
        assert!(!warn.contains("maxiter = 500"), "the budget is not the cause here: {warn}");
    }

    /// Analytic-gradient ↔ central-FD parity for the vector the trust region
    /// descends on.
    ///
    /// `Gradient::gradient` must equal `d/dx` of `CostFunction::cost` — the OFV
    /// *after* the inner loop has re-solved the EBEs at `x`, i.e. the marginal.
    /// Under `interaction` the fixed-η̂ analytic score `2·Σ gᵢ` alone does **not**:
    /// it drops the `log|H̃|` EBE-response term `tᵢ` (#274/#289), and a gradient
    /// optimizer descending on it stalls above the minimum. Dropping `tᵢ` here
    /// fails this test by orders of magnitude on the σ and Ω coordinates.
    ///
    /// Each evaluation gets a fresh `FoceiProblem` so `cost` is a pure function of
    /// `x` (no warm-started EBE carry-over between FD probes).
    #[test]
    fn gradient_matches_central_fd_of_the_marginal_cost() {
        use crate::io::datareader::read_nonmem_csv;
        use std::path::Path;

        let model = warfarin_model();
        let population = read_nonmem_csv(Path::new("data/warfarin.csv"), None, None)
            .expect("warfarin data must load");

        for interaction in [false, true] {
            let options = FitOptions {
                interaction,
                // The FD baseline is only as good as the EBE fixpoint under it.
                inner_tol: 1e-10,
                inner_maxiter: 200,
                verbose: false,
                ..FitOptions::default()
            };
            let init = &model.default_params;
            let bounds = compute_bounds(init);
            let mut x = pack_params(init);
            clamp_to_bounds(&mut x, &bounds);

            let fresh = || FoceiProblem {
                model: &model,
                population: &population,
                options: &options,
                init_params: init,
                bounds: compute_bounds(init),
                cached_etas: std::sync::Mutex::new(vec![
                    DVector::zeros(model.n_eta);
                    population.subjects.len()
                ]),
                cached_etas_kind: std::sync::Mutex::new(PrevEtas::Placeholder),
                grad_cache: std::sync::Mutex::new(None),
                hess_stats: Default::default(),
                qn: std::sync::Mutex::new(None),
                priors: crate::estimation::outer_optimizer::build_prior_set(&model, init),
                nn_reg: crate::estimation::nn_reg::NnRegularizer::build(
                    &model,
                    &population,
                    &options,
                ),
            };

            let analytic = fresh().gradient(&x).expect("gradient must evaluate");

            let h = 1e-5;
            for k in 0..x.len() {
                let mut up = x.clone();
                up[k] += h;
                let mut dn = x.clone();
                dn[k] -= h;
                let fd = (fresh().cost(&up).unwrap() - fresh().cost(&dn).unwrap()) / (2.0 * h);
                let scale = fd.abs().max(analytic[k].abs()).max(1.0);
                assert!(
                    (analytic[k] - fd).abs() / scale < 5e-3,
                    "interaction={interaction} coord {k}: analytic {} vs central FD {}",
                    analytic[k],
                    fd
                );
            }
        }
    }

    /// The **assembled** packed gradient — likelihood part plus the covariate-NN
    /// penalty spliced in at the NN-weight coordinates — against central FD of
    /// the penalized `cost` at λ > 0, on the DCM fixture. The per-kernel FD
    /// checks in `nn::` pin each penalty against its own value; this is the seam
    /// they cannot see: that the penalty gradient lands at the right *packed*
    /// index and in the right space (identity-packed weights, no scale factor),
    /// as AGENTS.md asks of "the provider that assembles them". The warfarin
    /// test above builds its regularizer from `FitOptions::default()` (λ = 0),
    /// so without this the new arm was exercised only as a no-op.
    ///
    /// Also pins the Hessian's penalty block: the exact `2λ` L2 diagonal and the
    /// Gauss–Newton curvature term must match central FD of the assembled
    /// gradient along the NN-weight coordinates (the BHHH likelihood part is an
    /// approximation, so only the *difference* between λ > 0 and λ = 0 is
    /// compared, which isolates the penalty's contribution).
    #[cfg(feature = "nn")]
    #[test]
    fn assembled_gradient_and_hessian_match_fd_of_penalized_cost_on_dcm() {
        use crate::io::datareader::read_nonmem_csv;
        use crate::nn::CovariateMapper;
        use crate::parser::model_parser::parse_full_model;
        use std::path::Path;

        // The bare start: its output-layer weights are live, so the curvature
        // penalty and its gradient are not ≈ 0 (see `dcm_fixture_without_init`).
        let parsed =
            parse_full_model(&crate::nn::dcm_fixture_without_init()).expect("DCM fixture parses");
        let model = parsed.model;
        let population =
            read_nonmem_csv(Path::new("data/two_cpt_oral_cov.csv"), Some(&["WT", "CRCL"]), None)
                .expect("dataset loads");

        let mk_options = |l2: f64, smooth: f64| FitOptions {
            inner_tol: 1e-10,
            inner_maxiter: 200,
            verbose: false,
            nn_l2_lambda: l2,
            nn_smooth_lambda: smooth,
            ..parsed.fit_options.clone()
        };
        let options = mk_options(3e-2, 2e-1);
        let init = &model.default_params;
        let bounds = compute_bounds(init);
        let mut x = pack_params(init);
        clamp_to_bounds(&mut x, &bounds);

        fn fresh<'a>(
            model: &'a CompiledModel, population: &'a Population, init: &'a ModelParameters,
            options: &'a FitOptions,
        ) -> FoceiProblem<'a> {
            FoceiProblem {
                model,
                population,
                options,
                init_params: init,
                bounds: compute_bounds(init),
                cached_etas: std::sync::Mutex::new(vec![
                    DVector::zeros(model.n_eta);
                    population.subjects.len()
                ]),
                cached_etas_kind: std::sync::Mutex::new(PrevEtas::Placeholder),
                grad_cache: std::sync::Mutex::new(None),
                hess_stats: Default::default(),
                qn: std::sync::Mutex::new(None),
                nn_reg: crate::estimation::nn_reg::NnRegularizer::build(model, population, options),
                priors: crate::estimation::outer_optimizer::build_prior_set(model, init),
            }
        }
        assert!(fresh(&model, &population, init, &options).nn_reg.is_active());

        let nn = &model.covariate_nns[0];
        let (w_lo, w_hi) = (nn.weights_offset, nn.weights_offset + nn.mapper.n_weights());
        let zero = mk_options(0.0, 0.0);

        // Gradient seam: [∇cost(λ) − ∇cost(0)] against central FD of
        // [cost(λ) − cost(0)], over *every* packed coordinate. At a fixed `x` the
        // likelihood part is identical in both, so the difference is exactly the
        // penalty as the optimizer sees it in packed space — which is the seam
        // under test (index placement, no stray scale factor), free of the
        // EBE-fixpoint FD noise the DCM likelihood carries. The likelihood part
        // of the assembled gradient is pinned by the warfarin test above.
        let grad_at = |o: &FitOptions, p: &Vec<f64>| -> Vec<f64> {
            fresh(&model, &population, init, o).gradient(p).expect("gradient must evaluate")
        };
        let pen_cost_at = |p: &Vec<f64>| -> f64 {
            fresh(&model, &population, init, &options).cost(p).unwrap()
                - fresh(&model, &population, init, &zero).cost(p).unwrap()
        };
        let (gl, g0) = (grad_at(&options, &x), grad_at(&zero, &x));
        let pen_grad: Vec<f64> = gl.iter().zip(&g0).map(|(a, b)| a - b).collect();
        assert!(
            pen_grad[w_lo..w_hi].iter().any(|g| g.abs() > 1e-6),
            "penalty gradient must be live on the NN block"
        );
        let h = 1e-6;
        for k in 0..x.len() {
            let mut up = x.clone();
            up[k] += h;
            let mut dn = x.clone();
            dn[k] -= h;
            let fd = (pen_cost_at(&up) - pen_cost_at(&dn)) / (2.0 * h);
            // The likelihood cancels exactly in value but its rayon reduction
            // order is not bit-stable across evals; ~1e-12 of noise on a cost of
            // O(1e3) divided by 2h is ~1e-6 absolute, so the comparison floors the
            // scale at 1e-3 and asks for 5e-3 relative — a misplaced index or a
            // stray scale factor still shows up as an O(1) mismatch.
            let scale = fd.abs().max(pen_grad[k].abs()).max(1e-3);
            assert!(
                (pen_grad[k] - fd).abs() / scale < 5e-3,
                "coord {k} (nn weight: {}): penalty grad {} vs central FD {}",
                (w_lo..w_hi).contains(&k),
                pen_grad[k],
                fd
            );
            if !(w_lo..w_hi).contains(&k) {
                assert_eq!(pen_grad[k], 0.0, "penalty gradient leaked to coord {k}");
            }
        }

        // Hessian seam: H(λ) − H(0) must be exactly the regularizer's own packed
        // Hessian (index placement into the `Vec<Vec<f64>>` the trust region
        // consumes), confined to the NN block. The kernel itself — Gauss–Newton
        // for the curvature term, exact for L2 — is pinned against FD of the
        // penalty gradient in `nn::regularization_tests`, where it is cheap;
        // here the point is that `hessian()` carries it at all, at the right
        // indices, and adds nothing anywhere else.
        let h_pen: Vec<Vec<f64>> = {
            let hl = fresh(&model, &population, init, &options).hessian(&x).unwrap();
            let h0 = fresh(&model, &population, init, &zero).hessian(&x).unwrap();
            hl.iter().zip(&h0).map(|(a, b)| a.iter().zip(b).map(|(p, q)| p - q).collect()).collect()
        };
        let mut expected = vec![vec![0.0; x.len()]; x.len()];
        let theta = unpack_params(&x, init).theta;
        crate::estimation::nn_reg::NnRegularizer::build(&model, &population, &options)
            .add_packed_hessian(&theta, &mut |i, j, v| expected[i][j] += v);
        assert!(
            (w_lo..w_hi).any(|k| expected[k][k] > 0.0),
            "penalty Hessian must be live on the NN block"
        );
        for k in 0..x.len() {
            for j in 0..x.len() {
                if !((w_lo..w_hi).contains(&k) && (w_lo..w_hi).contains(&j)) {
                    assert_eq!(h_pen[k][j], 0.0, "penalty Hessian leaked to ({k}, {j})");
                }
                assert!(
                    (h_pen[k][j] - expected[k][j]).abs() <= 1e-9 * (1.0 + expected[k][j].abs()),
                    "penalty Hessian ({k}, {j}): hessian() diff {} vs regularizer {}",
                    h_pen[k][j],
                    expected[k][j]
                );
            }
        }
        // …and with the curvature term off, the L2 block is exact: `2λ` on weight
        // entries, `0` on biases, nothing off-diagonal.
        let l2_only = mk_options(3e-2, 0.0);
        let hl2: Vec<Vec<f64>> = {
            let hl = fresh(&model, &population, init, &l2_only).hessian(&x).unwrap();
            let h0 = fresh(&model, &population, init, &zero).hessian(&x).unwrap();
            hl.iter().zip(&h0).map(|(a, b)| a.iter().zip(b).map(|(p, q)| p - q).collect()).collect()
        };
        let weight_idx: std::collections::HashSet<usize> =
            nn.mapper.mlp().weight_param_indices().into_iter().map(|i| w_lo + i).collect();
        for k in 0..x.len() {
            for j in 0..x.len() {
                let expect = if k == j && weight_idx.contains(&k) { 2.0 * 3e-2 } else { 0.0 };
                // 1e-8 absolute: the BHHH likelihood part cancels between the two
                // `hessian()` calls only up to rayon reduction-order noise (~1e-12
                // on entries of O(1e3)); the L2 term itself is exact.
                assert!(
                    (hl2[k][j] - expect).abs() < 1e-8,
                    "L2 Hessian ({k}, {j}): {} vs {expect}",
                    hl2[k][j]
                );
            }
        }
        // #3638 review: a covariate-NN fit keeps BHHH (with the penalty curvature) under
        // `bfgs`, since the exact seed would leave the penalty's curvature out.
        assert_eq!(options.trust_region_hessian, TrustRegionHessian::Bhhh, "fixture default");
        let bfgs = FitOptions { trust_region_hessian: TrustRegionHessian::Bfgs, ..options.clone() };
        let served = fresh(&model, &population, init, &bfgs);
        let h_bfgs = served.hessian(&x).unwrap();
        let h_bhhh = fresh(&model, &population, init, &options).hessian(&x).unwrap();
        for (k, (a, b)) in h_bfgs.iter().zip(&h_bhhh).enumerate() {
            for (j, (p, q)) in a.iter().zip(b).enumerate() {
                assert!((p - q).abs() <= 1e-9 * (1.0 + q.abs()), "bfgs ({k}, {j}): {p} vs {q}");
            }
        }
        assert!(served.qn.lock().unwrap().is_none(), "no BFGS model under an NN penalty");
    }

    /// The no-progress test that stands in for argmin's missing convergence
    /// criterion. Both limbs are relative, so neither depends on the scale of the
    /// dataset or the parameterization.
    #[test]
    fn made_progress_reads_objective_and_step() {
        let ftol = 1e-6;
        let xtol = 1e-4;
        let x = vec![1.0, 2.0];

        // Objective improvement above / below ftol * (1 + |cost|).
        assert!(made_progress(-100.0, -100.5, &x, &x, ftol, xtol));
        assert!(!made_progress(-100.0, -100.000_001, &x, &x, ftol, xtol));

        // A step larger than xtol * (1 + ||x||) is progress even with a flat
        // objective — the optimizer is still moving.
        let moved = vec![1.1, 2.0];
        assert!(made_progress(-100.0, -100.0, &x, &moved, ftol, xtol));
        let nudged = vec![1.0 + 1e-9, 2.0];
        assert!(!made_progress(-100.0, -100.0, &x, &nudged, ftol, xtol));

        // A rejected trust-region step leaves both untouched: no progress.
        assert!(!made_progress(-100.0, -100.0, &x, &x, ftol, xtol));

        // A cost *increase* is not progress by the objective limb (the step limb
        // still decides), and a NaN objective never reads as a settled fit.
        assert!(!made_progress(-100.0, -99.0, &x, &x, ftol, xtol));
        assert!(made_progress(f64::NAN, -100.0, &x, &x, ftol, xtol));
    }

    /// Warfarin (7 packed parameters) with its first `n` subjects (10 in all).
    fn warfarin_first(n: usize) -> (CompiledModel, Population) {
        use crate::io::datareader::read_nonmem_csv;
        use crate::parser::model_parser::parse_model_file;
        use std::path::Path;
        let model = parse_model_file(Path::new("examples/warfarin.ferx"))
            .expect("warfarin model must parse");
        let mut population = read_nonmem_csv(Path::new("data/warfarin.csv"), None, None)
            .expect("warfarin data must load");
        population.subjects.truncate(n);
        (model, population)
    }

    /// A cold `FoceiProblem` on `template`'s box, as `optimize_trust_region_seeded` builds one.
    fn tr_problem<'a>(
        model: &'a CompiledModel, population: &'a Population, template: &'a ModelParameters,
        options: &'a FitOptions,
    ) -> FoceiProblem<'a> {
        FoceiProblem {
            model,
            population,
            options,
            init_params: template,
            bounds: pack_with_bounds(template).bounds,
            cached_etas: std::sync::Mutex::new(vec![
                DVector::zeros(model.n_eta);
                population.subjects.len()
            ]),
            cached_etas_kind: std::sync::Mutex::new(PrevEtas::Placeholder),
            grad_cache: std::sync::Mutex::new(None),
            hess_stats: Default::default(),
            qn: std::sync::Mutex::new(None),
            nn_reg: crate::estimation::nn_reg::NnRegularizer::build(model, population, options),
            priors: crate::estimation::outer_optimizer::build_prior_set(model, template),
        }
    }

    /// #3638: `hessian()` in each mode. On 4 subjects (fewer than the 7 parameters) BHHH is
    /// rank deficient, so `auto` and `exact` serve the exact adjoint Hessian (symmetric,
    /// positive definite on the free block, different from BHHH, counted as exact) and `bhhh`
    /// never does; with the analytic route switched off the exact modes decline and return BHHH
    /// unchanged. On all 10 subjects (more than the 7 parameters) BHHH has full rank and `auto` keeps it bit for bit, so a
    /// gate stuck on either answer turns one half of this test red.
    #[test]
    fn hessian_modes_serve_exact_or_decline_to_bhhh() {
        use std::sync::atomic::Ordering::Relaxed;

        let (model, small) = warfarin_first(4);
        let (_, full) = warfarin_first(usize::MAX);
        assert_eq!(full.subjects.len(), 10, "fixture: the whole warfarin population");
        let PackedStart { packed: mut x0, bounds, .. } = pack_with_bounds(&model.default_params);
        clamp_to_bounds(&mut x0, &bounds);
        let free = free_mask(&bounds);

        // (matrix, exact count, declined count) for one population and option setting.
        let run = |population: &Population, mode: TrustRegionHessian, analytic: bool| {
            let options = FitOptions {
                verbose: false,
                trust_region_hessian: mode,
                analytic_cov_hessian: analytic,
                ..FitOptions::default()
            };
            let problem = tr_problem(&model, population, &model.default_params, &options);
            let h = problem.hessian(&x0).expect("hessian");
            (h, problem.hess_stats.exact.load(Relaxed), problem.hess_stats.declined.load(Relaxed))
        };
        let diff = |a: &Vec<Vec<f64>>, b: &Vec<Vec<f64>>| {
            a.iter()
                .zip(b)
                .flat_map(|(r, q)| r.iter().zip(q).map(|(x, y)| (x - y).abs()))
                .max_by(|a, b| a.total_cmp(b))
                .expect("non-empty")
        };

        let (bhhh, ex, de) = run(&small, TrustRegionHessian::Bhhh, true);
        assert_eq!((ex, de), (0, 0));
        assert!(bhhh_is_rank_deficient(&bhhh, &free), "fixture: 4 subjects, 7 parameters");
        let (exact, ex, de) = run(&small, TrustRegionHessian::Exact, true);
        assert_eq!((ex, de), (1, 0), "exact mode must serve the adjoint Hessian");
        let (auto, ex, de) = run(&small, TrustRegionHessian::Auto, true);
        assert_eq!((ex, de), (1, 0), "auto must switch on a rank-deficient BHHH");
        assert!(diff(&exact, &auto) < 1e-12, "auto and exact agree where auto switches");
        assert!(diff(&exact, &bhhh) > 1e-6, "the exact Hessian is not the outer product");
        let idx: Vec<usize> = (0..free.len()).filter(|&i| free[i]).collect();
        let dm = DMatrix::from_fn(idx.len(), idx.len(), |i, j| exact[idx[i]][idx[j]]);
        assert!(dm.iter().all(|v| v.is_finite()));
        assert!((&dm - dm.transpose()).abs().max() < 1e-9 * dm.abs().max());
        assert!(dm.symmetric_eigenvalues().min() > 0.0, "surrogate must be PD on the free block");

        let (declined, ex, de) = run(&small, TrustRegionHessian::Exact, false);
        assert_eq!((ex, de), (0, 1), "analytic route off: decline");
        assert!(diff(&declined, &bhhh) < 1e-12, "a declined step keeps BHHH");

        let (bhhh_full, ex, de) = run(&full, TrustRegionHessian::Bhhh, true);
        assert_eq!((ex, de), (0, 0));
        assert!(!bhhh_is_rank_deficient(&bhhh_full, &free), "fixture: 10 subjects, full rank");
        let (auto_full, ex, de) = run(&full, TrustRegionHessian::Auto, true);
        assert_eq!((ex, de), (0, 0), "auto must keep a full-rank BHHH");
        assert_eq!(diff(&auto_full, &bhhh_full), 0.0, "auto at full rank is BHHH bit for bit");
    }

    /// #3638: the damped BFGS update. With enough curvature (`sᵀy ≥ 0.2 sᵀBs`) it is plain BFGS,
    /// so the secant equation `B s = y` holds; with negative curvature the damping replaces `y`
    /// by `r` with `sᵀr = 0.2 sᵀBs`, and the matrix stays symmetric positive definite; a zero
    /// step or a non-finite `y` leaves it unchanged.
    #[test]
    fn damped_bfgs_update_meets_the_secant_and_stays_positive_definite() {
        let b0 = DMatrix::from_row_slice(3, 3, &[2.0, 0.5, 0.0, 0.5, 1.0, 0.0, 0.0, 0.0, 3.0]);
        let s = DVector::from_row_slice(&[1.0, -0.5, 0.25]);
        let bs0 = &b0 * &s;
        let sbs = s.dot(&bs0);

        let y = DVector::from_row_slice(&[3.0, 0.5, 1.0]);
        assert!(s.dot(&y) >= 0.2 * sbs, "fixture: undamped case");
        let mut b = b0.clone();
        damped_bfgs_update(&mut b, &s, &y);
        assert!((&b * &s - &y).amax() < 1e-12, "secant B s = y");
        assert!((&b - b.transpose()).amax() < 1e-12, "symmetric");

        let y = -&bs0;
        let mut b = b0.clone();
        damped_bfgs_update(&mut b, &s, &y);
        let bs = &b * &s;
        assert!((s.dot(&bs) - 0.2 * sbs).abs() < 1e-12, "damped curvature is 0.2 sᵀB₀s");
        assert!((&b - b.transpose()).amax() < 1e-12, "symmetric");
        let lam_min = b.clone().symmetric_eigenvalues().min();
        assert!(lam_min.is_finite() && lam_min > 0.0, "positive definite: λ_min {lam_min}");

        for (s, y) in [
            (DVector::zeros(3), DVector::from_row_slice(&[1.0, 0.0, 0.0])),
            (s.clone(), DVector::from_row_slice(&[f64::NAN, 0.0, 0.0])),
        ] {
            let mut b = b0.clone();
            damped_bfgs_update(&mut b, &s, &y);
            assert_eq!(b, b0, "unchanged for a zero step or a non-finite y");
        }
    }

    /// #3638: `trust_region_hessian = bfgs` through `hessian()`, on a template that holds TVKA.
    /// The first call serves the exact Hessian as `exact` does (counted once); the next calls are
    /// the damped BFGS update of the previous model with the step between the two points and the
    /// change of `gradient()` (EBEs re-solved), not new exact matrices; one step also moves the
    /// held TVKA, whose gradient and model row stay zero; the call after `BFGS_RESEED_EVERY - 1`
    /// updates re-seeds (a second exact count), and the call after that updates the new seed.
    /// With the analytic route off the seed is BHHH made positive definite and every seed
    /// declines: the re-seed call keeps updating the model instead of resetting it to BHHH.
    /// Swapping `s` or `y`, dropping the update, re-seeding at the wrong age, or
    /// resetting a declined re-seed to BHHH turns this red.
    #[test]
    fn bfgs_mode_seeds_exact_updates_then_reseeds() {
        use std::sync::atomic::Ordering::Relaxed;

        let (model, pop) = warfarin_first(4);
        let mut template = model.default_params.clone();
        template.theta_fixed = vec![false, false, true];
        let PackedStart { packed: mut x0, bounds, .. } = pack_with_bounds(&template);
        clamp_to_bounds(&mut x0, &bounds);
        let free = free_mask(&bounds);
        let held = 2;
        assert!(!free[held] && free.iter().filter(|f| !**f).count() == 1, "fixture: TVKA held");
        let free_idx: Vec<usize> = (0..x0.len()).filter(|&i| free[i]).collect();
        let to_mat = |h: &Vec<Vec<f64>>| DMatrix::from_fn(h.len(), h.len(), |i, j| h[i][j]);
        let diff = |a: &[f64], b: &[f64]| DVector::from_fn(a.len(), |i, _| a[i] - b[i]);

        for analytic in [true, false] {
            let options_for = |mode: TrustRegionHessian| FitOptions {
                verbose: false,
                trust_region_hessian: mode,
                analytic_cov_hessian: analytic,
                ..FitOptions::default()
            };
            let exact_opts = options_for(TrustRegionHessian::Exact);
            let bfgs_opts = options_for(TrustRegionHessian::Bfgs);
            let problem = tr_problem(&model, &pop, &template, &bfgs_opts);
            let mut b = to_mat(&problem.hessian(&x0).unwrap());
            let seed = if analytic {
                to_mat(&tr_problem(&model, &pop, &template, &exact_opts).hessian(&x0).unwrap())
            } else {
                positive_definite_surrogate(
                    &to_mat(&bhhh_matrix(&problem.compute_ad_grads(&x0).2, x0.len())),
                    &free,
                )
            };
            let scale = seed.amax();
            assert!(scale.is_finite() && scale > 0.0);
            assert!((&b - &seed).amax() <= 1e-9 * scale, "analytic {analytic}: seed");
            let counts = || {
                (problem.hess_stats.exact.load(Relaxed), problem.hess_stats.declined.load(Relaxed))
            };
            let seeds = |n: usize| if analytic { (n, 0) } else { (0, n) };
            assert_eq!(counts(), seeds(1));

            let mut x = x0.clone();
            let mut g = problem.gradient(&x).unwrap();
            let fresh = |c: &(usize, usize)| c.0 + c.1;
            for k in 1..=BFGS_RESEED_EVERY + 1 {
                let mut next = x.clone();
                next[free_idx[k % free_idx.len()]] += 0.05;
                if k == 2 {
                    next[held] += 0.05;
                }
                let g_next = problem.gradient(&next).unwrap();
                assert!(g_next.iter().all(|v| v.is_finite()));
                assert_eq!(g_next[held], 0.0, "the gradient is zero on the held TVKA");
                let served = to_mat(&problem.hessian(&next).unwrap());
                for i in 0..x.len() {
                    assert!(
                        served[(held, i)] == 0.0 && served[(i, held)] == 0.0,
                        "analytic {analytic}, call {k}: held row stays zero"
                    );
                }
                let mut updated = b.clone();
                damped_bfgs_update(&mut updated, &diff(&next, &x), &diff(&g_next, &g));
                let gap = (&served - &updated).amax();
                if k == BFGS_RESEED_EVERY && analytic {
                    assert_eq!(counts(), seeds(2), "re-seeded after {} updates", k - 1);
                    assert!(gap > 1e-6 * scale, "the re-seed replaces the model");
                } else {
                    assert!(gap <= 1e-9 * scale, "analytic {analytic}, call {k}: damped BFGS");
                    assert!((&served - &seed).amax() > 1e-6 * scale, "call {k} moved the model");
                    let expect = if k >= BFGS_RESEED_EVERY { 2 } else { 1 };
                    assert_eq!(fresh(&counts()), expect, "analytic {analytic}, call {k}: seeds");
                }
                (x, g, b) = (next, g_next, served);
            }
        }
    }

    /// #3638 review: a `NaN` gradient row makes the declined `bfgs` seed BHHH unchanged, never a
    /// matrix decomposed by the eigen-solver; a finite one is BHHH made positive definite, and a
    /// `NaN` confined to a held coordinate does not count.
    #[test]
    fn bhhh_seed_keeps_a_non_finite_matrix_out_of_the_eigen_solver() {
        let rows = vec![vec![1.0, 0.5, 0.0], vec![0.2, f64::NAN, 0.0]];
        let free = [true, true, false];
        let raw = DMatrix::from_fn(3, 3, |i, j| bhhh_matrix(&rows, 3)[i][j]);
        let seed = bhhh_seed(&rows, &free);
        for (a, b) in seed.iter().zip(raw.iter()) {
            assert!(a == b || (a.is_nan() && b.is_nan()), "non-finite: BHHH unchanged");
        }
        assert!(seed[(1, 1)].is_nan());

        let finite = vec![vec![1.0, 0.5, f64::NAN], vec![0.2, 1.0, 0.0]];
        let raw = DMatrix::from_fn(3, 3, |i, j| bhhh_matrix(&finite, 3)[i][j]);
        let seed = bhhh_seed(&finite, &free);
        assert_eq!(seed, positive_definite_surrogate(&raw, &free), "finite free block: surrogate");
        assert!(seed.iter().all(|v| v.is_finite()));
    }

    /// #3638 review: the verbose summary names its counters by what they count, Hessian calls
    /// under `exact`/`auto` and model seeds under `bfgs`, and is silent for `bhhh` or without
    /// `verbose`.
    #[test]
    fn hess_summary_labels_seeds_under_bfgs() {
        let st = HessStats::default();
        let line = |mode: TrustRegionHessian, verbose: bool| {
            let options =
                FitOptions { verbose, trust_region_hessian: mode, ..FitOptions::default() };
            hess_summary(&options, &st, Some(3))
        };
        let bfgs = line(TrustRegionHessian::Bfgs, true).expect("bfgs prints");
        assert!(bfgs.contains("0 exact seeds, 0 seeds declined, 3 iterations"), "{bfgs}");
        let exact = line(TrustRegionHessian::Exact, true).expect("exact prints");
        assert!(exact.contains("0 exact evaluations, 0 declined to BHHH"), "{exact}");
        assert!(!exact.contains("seeds"), "{exact}");
        assert_eq!(line(TrustRegionHessian::Bhhh, true), None);
        assert_eq!(line(TrustRegionHessian::Bfgs, false), None);
    }

    /// #3638 review: the exact Hessian is in the coordinates `gradient()` differentiates in
    /// (packed, OFV scale), so it is the central difference of `gradient()`, whose EBEs are
    /// re-solved at every point. The template holds TVKA (FIX) and gives TVCL a negative lower
    /// bound, so TVCL is identity-packed against a box while TVV, Ω and σ are log-packed. A
    /// factor-of-2 or a coordinate mismatch would be an O(1) relative gap; FOCE and FOCEI.
    #[test]
    fn exact_hessian_is_the_central_difference_of_the_gradient() {
        use crate::estimation::parameterization::packed_fixed_mask;
        use crate::types::EstimationMethod;

        let (model, pop) = warfarin_first(4);
        let mut template = model.default_params.clone();
        template.theta_fixed = vec![false, false, true];
        template.theta_lower[0] = -1.0;
        for interaction in [false, true] {
            let options = FitOptions {
                method: if interaction { EstimationMethod::FoceI } else { EstimationMethod::Foce },
                interaction,
                inner_tol: 1e-10,
                verbose: false,
                ..FitOptions::default()
            };
            let problem = tr_problem(&model, &pop, &template, &options);
            let free = free_mask(&problem.bounds);
            let held: Vec<bool> = packed_fixed_mask(&template);
            assert_eq!(free, held.iter().map(|h| !h).collect::<Vec<_>>(), "held = not free");
            assert!(held[2] && !held[0], "fixture: TVKA held, TVCL free");
            let PackedStart { packed: mut x0, .. } = pack_with_bounds(&template);
            clamp_to_bounds(&mut x0, &problem.bounds);
            assert_eq!(x0[0], 0.2, "fixture: TVCL identity-packed");
            assert!((x0[1] - 10.0_f64.ln()).abs() < 1e-15, "fixture: TVV log-packed");

            let (etas, _, _) = problem.compute_ad_grads(&x0);
            let raw = problem.exact_likelihood_hessian_raw(&x0, &etas).expect("in scope");
            let n = x0.len();
            let scale = raw.abs().max();
            assert!(scale.is_finite() && scale > 0.0);
            let step = 1e-4;
            let mut worst = 0.0_f64;
            for k in 0..n {
                if !free[k] {
                    assert!((0..n).all(|i| raw[(i, k)] == 0.0 && raw[(k, i)] == 0.0));
                    continue;
                }
                let grad_at = |s: f64| {
                    let mut x = x0.clone();
                    x[k] += s;
                    *problem.cached_etas.lock().unwrap() = etas.clone();
                    problem.gradient(&x).expect("gradient")
                };
                let (gp, gm) = (grad_at(step), grad_at(-step));
                for i in (0..n).filter(|&i| free[i]) {
                    let gap = (raw[(i, k)] - (gp[i] - gm[i]) / (2.0 * step)).abs() / scale;
                    assert!(gap.is_finite(), "interaction {interaction}: ({i},{k}) not finite");
                    worst = worst.max(gap);
                }
            }
            eprintln!("exact Hessian vs FD of gradient, interaction {interaction}: worst {worst:.3e} relative to max|H| {scale:.3e}");
            // Measured 4.8e-7 (FOCE) and 6.0e-7 (FOCEI) on Windows x86_64; a scale or coordinate
            // error would be O(1).
            assert!(worst < 1e-5, "interaction {interaction}: worst relative gap {worst:.3e}");
        }
    }

    /// #3638: a verbose `exact` run prints its summary and stops within the iteration budget
    /// with a finite objective and a final gradient (a smoke test of the verbose path).
    #[test]
    fn verbose_exact_hessian_run_completes_within_its_budget() {
        let (model, population) = warfarin_first(4);
        let opts = FitOptions {
            outer_maxiter: 3,
            run_covariance_step: false,
            verbose: true,
            trust_region_hessian: TrustRegionHessian::Exact,
            ..FitOptions::default()
        };
        let exact = optimize_trust_region(&model, &population, &model.default_params, &opts);
        assert!(exact.ofv.is_finite());
        assert!(exact.n_iterations <= 3, "the budget bounds the run");
        assert!(exact.final_gradient.is_some());
    }

    /// #1000 regression: a fit given a budget it cannot finish in must report
    /// `converged = false` and say why. Two outer iterations on warfarin is
    /// nowhere near the point it settles at (iteration 59), so this is
    /// deterministic without being a convergence test.
    #[test]
    fn trust_region_maxiter_exhaustion_is_not_converged() {
        use crate::io::datareader::read_nonmem_csv;
        use crate::parser::model_parser::parse_model_file;
        use std::path::Path;

        let model = parse_model_file(Path::new("examples/warfarin.ferx"))
            .expect("warfarin model must parse");
        let population = read_nonmem_csv(Path::new("data/warfarin.csv"), None, None)
            .expect("warfarin data must load");
        let opts = FitOptions {
            outer_maxiter: 2,
            run_covariance_step: false,
            verbose: false,
            ..FitOptions::default()
        };
        let res = optimize_trust_region(&model, &population, &model.default_params, &opts);
        assert!(!res.converged, "a run that exhausted outer_maxiter must not report converged");
        // #2799: the typed form of the same fact.
        assert!(res.eval_budget_spent, "MaxItersReached is a spent budget");
        assert!(
            res.warnings.iter().any(|w| w.contains("maxiter = 2")),
            "missing the budget-exhaustion warning: {:?}",
            res.warnings
        );
        // The same run must now carry the gradient it stopped at, which the
        // trust-region path previously left unset.
        assert!(res.final_gradient.is_some(), "trust_region must report final_gradient");
        // ...and the iteration count it stopped at, which was hardcoded to 0
        // right next to the warning that names the budget.
        assert_eq!(
            res.n_iterations, 2,
            "the reported iteration count must be the budget it exhausted"
        );
    }

    /// #574: the trust region polls the cancel flag at every iteration boundary and
    /// skips the post-run gradient pass. Without the `terminate` check a pre-cancelled
    /// run walks on (every trial scored 1e20) until the no-initial-progress stop, whose
    /// warning names the starting values instead of the cancel.
    #[test]
    fn a_cancelled_trust_region_stops_at_the_next_iteration() {
        use crate::io::datareader::read_nonmem_csv;
        use std::path::Path;

        let model = warfarin_model();
        let population = read_nonmem_csv(Path::new("data/warfarin.csv"), None, None)
            .expect("warfarin data must load");
        let flag = crate::cancel::CancelFlag::new();
        flag.cancel();
        let opts = FitOptions {
            outer_maxiter: 50,
            run_covariance_step: false,
            verbose: false,
            cancel: Some(flag),
            ..FitOptions::default()
        };
        let res = optimize_trust_region(&model, &population, &model.default_params, &opts);
        assert!(!res.converged);
        assert!(
            res.warnings.iter().any(|w| w.contains("cancelled by user")),
            "the stop must name the cancel: {:?}",
            res.warnings
        );
        assert!(res.n_iterations <= 1, "ran {} iterations", res.n_iterations);
        assert!(res.final_gradient.is_none(), "a cancelled run paid a gradient pass");
    }

    /// #574 review r2: the cancel check runs at every iteration boundary, not only before
    /// the first. A tracker whose flag trips after a non-cancelled boundary must stop at the
    /// next one, with the run already past iteration 0.
    #[test]
    fn a_cancel_after_the_first_iteration_stops_the_trust_region() {
        let mut tracker = stall_tracker();
        tracker.cancel = Some(crate::cancel::CancelFlag::trip_after(1));
        let mut state = TrState::new().param(vec![0.0, 1.0]).cost(1.0);
        state.increment_iter();
        assert!(state.get_iter() > 0, "fixture: past iteration 0");
        assert!(matches!(tracker.terminate(&state), TerminationStatus::NotTerminated));
        state.increment_iter();
        match tracker.terminate(&state) {
            TerminationStatus::Terminated(TerminationReason::SolverExit(reason)) => {
                assert_eq!(reason, TRUST_REGION_CANCELLED)
            }
            other => panic!("expected the cancel stop, got {other:?}"),
        }
    }

    fn warfarin_model() -> crate::types::CompiledModel {
        crate::parser::model_parser::parse_model_file(std::path::Path::new(
            "examples/warfarin.ferx",
        ))
        .expect("warfarin model must parse")
    }

    fn stall_tracker() -> TrustRegionWithStop {
        TrustRegionWithStop::new(
            TrustRegion::new(Steihaug::new()).with_radius(1.0).unwrap(),
            &warfarin_model(),
            &FitOptions { verbose: false, ..FitOptions::default() },
        )
    }

    /// The no-progress test must run on the same objective tolerance every other
    /// outer optimizer resolves, not a hardcoded `1e-6`: `resolve_outer_ftol`
    /// tightens to `1e-8` for a pure non-Gaussian (TTE) non-ODE objective, and
    /// that tightening is the #469 fix for the near-flat frailty-ω² ridge.
    /// Hardcoding would have left `trust_region` stopping 100× looser than
    /// `bobyqa` on exactly that model, and reporting `Converged: YES` for it.
    #[test]
    fn stall_tolerance_follows_resolve_outer_ftol() {
        let tracker = |model: &crate::types::CompiledModel, override_ftol| {
            TrustRegionWithStop::new(
                TrustRegion::new(Steihaug::new()).with_radius(1.0).unwrap(),
                model,
                &FitOptions { outer_ftol: override_ftol, ..FitOptions::default() },
            )
        };

        let gaussian = warfarin_model();
        assert!(!gaussian.has_non_gaussian());
        assert_eq!(tracker(&gaussian, None).ftol, 1e-6);

        // An explicit `[fit_options] outer_ftol` still wins.
        assert_eq!(tracker(&gaussian, Some(1e-10)).ftol, 1e-10);

        // The step limb is the user's `outer_xtol` verbatim.
        assert_eq!(tracker(&gaussian, None).xtol, FitOptions::default().outer_xtol);

        // The branch that matters — a pure-TTE objective gets the #469 `1e-8` —
        // needs a model only the `survival` build can parse.
        #[cfg(feature = "survival")]
        {
            let tte = crate::parser::model_parser::parse_model_file(std::path::Path::new(
                "examples/tte_weibull.ferx",
            ))
            .expect("tte_weibull model must parse");
            assert!(tte.has_non_gaussian() && !tte.is_ode_based());
            assert_eq!(
                tracker(&tte, None).ftol,
                1e-8,
                "a pure-TTE fit must inherit the #469 tightening"
            );
            assert_eq!(tracker(&tte, Some(1e-5)).ftol, 1e-5);
        }
    }

    /// The three verdicts `Solver::terminate` can return, driven through the trait
    /// method itself rather than through the tracker.
    ///
    /// The tracker tests below pin `note_iteration` and
    /// `stalled_without_ever_progressing` in isolation; this pins the wiring —
    /// that a settled run reports `SolverConverged`, a never-started one reports
    /// the [`TRUST_REGION_NO_INITIAL_PROGRESS`] `SolverExit` (the branch that
    /// lets the fit bail out instead of paying out `maxiter`), and everything
    /// before either threshold reports `NotTerminated` so the executor keeps
    /// going.
    #[test]
    fn terminate_maps_the_tracker_onto_argmin_statuses() {
        let state_at = |iter: u64, cost: f64, x: Vec<f64>| -> TrState {
            let mut st: TrState = IterState::new().param(x).cost(cost);
            for _ in 0..iter {
                st.increment_iter();
            }
            st
        };
        let terminated_as = |status: &TerminationStatus| -> Option<String> {
            match status {
                TerminationStatus::Terminated(r) => Some(format!("{r}")),
                TerminationStatus::NotTerminated => None,
            }
        };

        // Settled: descend once, then freeze for a full window.
        let mut settled = stall_tracker();
        let x = vec![0.5, -0.25];
        assert!(matches!(
            settled.terminate(&state_at(0, 100.0, x.clone())),
            TerminationStatus::NotTerminated
        ));
        // Call k = 0 is the drop from 100 to 50 (progress, resetting the window);
        // k = 1..N-1 are stalls, so the window closes on the call after the loop.
        for k in 0..u64::from(TRUST_REGION_NO_PROGRESS_ITERS) {
            assert!(
                matches!(
                    settled.terminate(&state_at(k + 1, 50.0, x.clone())),
                    TerminationStatus::NotTerminated
                ),
                "terminated early at iteration {}",
                k + 1
            );
        }
        let status = settled.terminate(&state_at(99, 50.0, x.clone()));
        assert!(
            matches!(status, TerminationStatus::Terminated(TerminationReason::SolverConverged)),
            "a settled run must report SolverConverged, got {status}"
        );

        // Never started: frozen from iteration 0, so the *other* exit fires and
        // `classify_termination` turns it into the starting-values warning.
        let mut frozen = stall_tracker();
        let y = vec![1.0, 1.0];
        // Call k = 0 only seeds `prev`, so the window closes one call later.
        for k in 0..u64::from(TRUST_REGION_NO_PROGRESS_ITERS) {
            assert!(
                matches!(
                    frozen.terminate(&state_at(k, 42.0, y.clone())),
                    TerminationStatus::NotTerminated
                ),
                "bailed out after only {k} frozen iterations"
            );
        }
        let status = frozen.terminate(&state_at(99, 42.0, y.clone()));
        let reason = terminated_as(&status).expect("a fully frozen run must terminate");
        assert!(
            reason.contains(TRUST_REGION_NO_INITIAL_PROGRESS),
            "expected the no-initial-progress exit, got {reason}"
        );
        // ...and never `SolverConverged`, which would recreate #1000.
        assert!(!matches!(
            status,
            TerminationStatus::Terminated(TerminationReason::SolverConverged)
        ));
        let (converged, warn) = classify_termination(&status, 500);
        assert!(!converged);
        assert!(warn.expect("must warn").contains("starting values"));

        // A state with no parameter vector cannot be judged; the executor keeps going.
        let mut empty = stall_tracker();
        let bare: TrState = IterState::new();
        assert!(matches!(empty.terminate(&bare), TerminationStatus::NotTerminated));
    }

    /// A run that rejects every step from iteration 0 must bail out on its own
    /// rather than paying out the whole `maxiter` budget on a frozen state. The
    /// converged verdict stays false either way (see
    /// `note_iteration_never_converges_without_progress_first`); this pins the
    /// *early exit* that keeps it from costing 500 inner-loop solves.
    #[test]
    fn stalled_without_ever_progressing_bails_out_of_a_frozen_run() {
        let mut tracker = stall_tracker();
        let x = vec![1.0, 1.0];

        for k in 0..TRUST_REGION_NO_PROGRESS_ITERS {
            assert!(!tracker.note_iteration(k as u64, 42.0, x.clone()));
            assert!(
                !tracker.stalled_without_ever_progressing(),
                "bailed out after only {k} frozen iterations"
            );
        }
        // Call k = 0 only seeded `prev`, so the window closes one call later.
        assert!(!tracker.note_iteration(
            u64::from(TRUST_REGION_NO_PROGRESS_ITERS),
            42.0,
            x.clone()
        ));
        assert!(
            tracker.stalled_without_ever_progressing(),
            "a fully frozen run must bail out instead of burning the budget"
        );

        // A run that did move is never diverted onto this exit, however long it
        // then sits still — that is the converged stop's business.
        let mut moving = stall_tracker();
        moving.note_iteration(0, 100.0, vec![1.0]);
        moving.note_iteration(1, 90.0, vec![1.0]);
        for k in 0..(TRUST_REGION_NO_PROGRESS_ITERS * 2) {
            moving.note_iteration(2 + k as u64, 90.0, vec![1.0]);
            assert!(
                !moving.stalled_without_ever_progressing(),
                "a run that progressed must not take the never-started exit"
            );
        }
    }

    /// The other half of #1000: with argmin's `TrustRegion` never terminating on
    /// its own, a run only earns `Converged: YES` from this no-progress rule, so
    /// it has to actually fire. Pins the exact iteration it fires on.
    #[test]
    fn note_iteration_declares_convergence_after_a_settled_run() {
        let mut tracker = stall_tracker();
        let x = vec![0.5, -0.25];

        // Descending: each step improves the objective well above ftol.
        for k in 0..5 {
            let cost = 100.0 - 10.0 * k as f64;
            assert!(
                !tracker.note_iteration(k, cost, x.clone()),
                "a descending run must not read as converged"
            );
        }

        // Frozen: the trust region now rejects every step (identical cost and
        // parameters), which is what a settled run looks like.
        // The first frozen call still registers the drop from the descent, so a
        // settled window of N stalled iterations takes N + 1 calls.
        let settled = 50.0;
        for k in 0..TRUST_REGION_NO_PROGRESS_ITERS {
            assert!(
                !tracker.note_iteration(10 + k as u64, settled, x.clone()),
                "must not declare convergence at only {} stalled iterations",
                k + 1
            );
        }
        assert!(
            tracker.note_iteration(100, settled, x.clone()),
            "must converge on the {TRUST_REGION_NO_PROGRESS_ITERS}th stalled iteration"
        );
    }

    /// A trust region that rejects from the very first iteration never started —
    /// reporting that as convergence would recreate #1000 in a different guise.
    #[test]
    fn note_iteration_never_converges_without_progress_first() {
        let mut tracker = stall_tracker();
        let x = vec![1.0, 1.0];
        for k in 0..(TRUST_REGION_NO_PROGRESS_ITERS * 3) {
            assert!(
                !tracker.note_iteration(k as u64, 42.0, x.clone()),
                "a run that never progressed must never read as converged"
            );
        }
    }

    /// A single improving step resets the stall count: a fit that pauses, moves,
    /// then pauses again must serve the full stall window from the later pause.
    #[test]
    fn note_iteration_resets_the_stall_count_on_progress() {
        let mut tracker = stall_tracker();
        let x = vec![2.0];
        tracker.note_iteration(0, 100.0, x.clone());
        tracker.note_iteration(1, 90.0, x.clone()); // progress
        for k in 0..(TRUST_REGION_NO_PROGRESS_ITERS - 1) {
            assert!(!tracker.note_iteration(2 + k as u64, 90.0, x.clone()));
        }
        // One more improving step, then the window restarts from zero.
        assert!(!tracker.note_iteration(50, 80.0, x.clone()));
        for k in 0..(TRUST_REGION_NO_PROGRESS_ITERS - 1) {
            assert!(
                !tracker.note_iteration(51 + k as u64, 80.0, x.clone()),
                "the stall window must restart after progress"
            );
        }
        assert!(tracker.note_iteration(100, 80.0, x));
    }
}
