//! The AGQ / Laplace gradient through the subject's compiled plan (#2786): [`run_agq`]'s
//! quantity, with no taped recording.
//!
//! - At `η̂`, the second-order forward is kept ([`plan_forward`]).
//! - The objective's part off the grid (`½n·ln π + ½ log|H_a|`, or the whole Laplace term) and
//!   `∇_η l(η̂)` come from the subject's kernel plan ([`kernel`]), one multi-seed reverse
//!   giving every output's adjoint at every leaf. Its outputs carry the anchor's Cholesky
//!   factor `L` too, which the grid is built on.
//! - The grid is a loop of one node at a time (#3696): a node's location `b_j = η̂ + √2·L⁻ᵀz_j`
//!   is a small shared plan, its term `t_j = c_j − l(f_j, b_j) − q_j` another, and the plan
//!   forward of its predictions `f_j` a third. `A = (part off the grid) − log Σ exp t_j`, so
//!   `∂A/∂x = −Σ softmax_j · ∂t_j/∂x`, linear in the node's reverse: the reverse of every
//!   node runs as soon as its forward is made, accumulated under the running maximum of the
//!   `t_j` (rescaled when it moves, the streaming log-sum-exp). One node is alive at a time:
//!   the memory does not grow with the grid, and no node's forward runs twice.
//! - Reverse 1 of the kept forward is seeded with `A`'s adjoints of `f`, `G` and `Q`. Its
//!   η lanes are the exact `∂A/∂η` through the predictions (the third-order `∂Q/∂η`
//!   contraction included, no directions), and its θ lanes are `∂A/∂θ` there.
//! - Reverse 2 seeds `−wᵀ∇_η l` and the mode-response rows, all fixed combinations of
//!   the `∇_η l` lanes; where a reverse already seeded each `(∇_η l)_o` (the Gauss–Newton
//!   anchor's, the contracted route's step 2) they are mixed from its θ lanes instead.
//! - An endpoint-only subject (no prediction rows) has no node forwards: its terms alone.
//!
//! # The contracted second-order route (exact anchor)
//!
//! The exact anchor differentiates `A` through `H_a`, which holds the η-Hessians `Q_j` of the
//! predictions only as `C = Σ_j ½ℓ_j′·Q_j` (`focei_kernel::q_weights_and_slopes`). Forming `Q` costs
//! `q(q+1)/2` second-order lanes forward and back. `A` reads `Q` through `C` alone, so with
//! `W = ∂A/∂C` (the matrix the kernel reverse returns, `-½H⁻¹` at one node, plus the grid's
//! response under AGQ), `Σ_t ā_t·Q_j,t = Σ_r s_r·v_rᵀ Q_j v_r` for `W = Σ_r s_r v_r v_rᵀ`. That
//! is the contracted layout (`Layout::th`, η seeded along the `√|s_r|·v_r`, chunks folded
//! triangular, `kernel_jit::lower_spec`): `2 + q` lanes, the last half the paper's σ, one state's
//! second derivatives summed with `W`; its reverse gives the `∂Q/∂η`
//! contraction (the paper's ρ, van de Beek et al. 2026, Eq. 21, A8–A12). Steps:
//!
//! 1. first-order forward at `η̂` (the inner solve's own where the plan is chunks alone);
//! 2. `H` and `C = Σ_j ½ℓ_j′Q_j` from one curvature sweep
//!    ([`exact_hessian_by_reverse`]: tangent `o` is `(∇_η l)_o`'s adjoint in the predictions), whose
//!    θ lanes also stand in for reverse 2 below (its seeds are combinations of those);
//! 3. the kernel with `C` a leaf; its reverse gives `W` and every other adjoint of `A` (`f`,
//!    `G`, θ). Under AGQ the grid depends on `C` only through the anchor factor `L`, so `W` is
//!    complete once the node loop has seeded `L`'s adjoint back: steps 4-6 run after it;
//! 4. `W = L·D·Lᵀ` ([`ldl`]); the contracted forward along `L`'s scaled columns ([`Dirs`]) gives
//!    `κ_j = ⟨W, Q_j⟩`;
//! 5. a small kernel of `B = Σ_j w_j·κ_j`, the data term's derivative along `κ` in the
//!    predictions: its reverse gives the row weights `w_j = ∂l/∂f_j` (at `κ`) and how `A` moves
//!    with them, i.e. with `f`, η and σ, through the `Q` term;
//! 6. reverse 1 at the contracted layout, seeded `(ā_f, ā_G in the directions' coordinates,
//!    2w_j)`, the lane being half the sum.
//!
//! `∇²l` holds `Q` only as `Σ_j w_j·Q_j` whatever the rows are — a dense `R`, FREM rows, the RUV-IIV
//! scale, an SDE filter's predictions and variances, η densities — so every subject with rows
//! takes it. Written `½ℓ_j′` above for a row that stands alone, `w_j` in general.
//!
//! The full second-order layout evaluates the same contraction on the dense `Q` lanes: it is the
//! test oracle (`ExactRoute::Layout2`), and serves where a contracted kernel did not or `W` has
//! no `L·D·Lᵀ` (an indefinite one with a zero pivot).
use super::objective_plan::{anchor_run, row_gradient_adjoints, AnchorAt, AnchorStore};
use super::*;
use crate::math::PortableMath;
use crate::sens::num::vm::Layout;
use crate::sens::num::{wsum3, PkNum};

/// The contracted route's first-order reverse ([`exact_hessian_by_reverse`]): the exact inner
/// Hessian `H`, its second-order part `C = Σ_j w_j·Q_j`, and per `∇_η l` component `o` the
/// plan's θ adjoint `theta[o·np + i]`.
pub(super) struct ExactRev {
    pub h: DMatrix<f64>,
    pub c: DMatrix<f64>,
    theta: Vec<f64>,
    np: usize,
}

/// [`ExactRev`] at the first-order forward `fwd` of the subject's plan, with no `Q`: one
/// curvature sweep of the plan ([`curvature_rows`]), its tangent `o` seeded with the adjoint of
/// `(∇_η l)_o` in the predictions (`d_oj` on row `j`'s value, `w_j = ∂l/∂f_j` on its `G_jo`).
/// Its η lanes are `Σ_j d_oj·G_j + (Σ_j w_j·Q_j)_o`,
/// so `C` is them less the first sum and `H` them plus `∇_η l`'s own η-derivative; its θ lanes
/// are every later seed's — the gradient's `−wᵀ∇_η l` and the mode-response rows are fixed
/// combinations of the `(∇_η l)_o`, so they are mixed from these rows with no reverse of their
/// own (as the Gauss–Newton anchor's `combined`).
///
/// The seeds: a row that meets η only through its prediction has them in closed form
/// (`focei_kernel::q_weights_and_slopes`, one row pass). Any other — a dense `R`, a FREM row, the
/// RUV-IIV scale, an SDE filter's variances, an η density — has them from `∇_η l`'s own kernel
/// plan, reversed once per component.
///
/// `not_served` is set where the plan's reverse did not run: the one failure here the full
/// layout may not share.
#[allow(clippy::too_many_arguments)]
pub(super) fn exact_hessian_by_reverse(
    model: &CompiledModel, subject: &Subject, ctx: &LikCtx, so: &StackedOmega, pv: &ParT<f64>,
    fwd: &(PlanArc, Vec<f64>, kj_fwd::Fwd), p1: &PredLanes<&[f64]>, eta: &[f64],
    not_served: &std::cell::Cell<bool>,
) -> Option<ExactRev> {
    let n = eta.len();
    let n_rows = p1.rows();
    let (seeds, own) = hessian_seeds(model, subject, ctx, so, pv, p1, eta)?;
    let np = fwd.0.n_theta();
    let Some(rev) = curvature_rows(&fwd.0, &fwd.2, n, |o, j| seeds[o * n_rows + j]) else {
        not_served.set(true);
        return None;
    };
    let u = DMatrix::from_fn(n, n, |o, k| rev.eta(o, k));
    let c = DMatrix::from_fn(n, n, |o, k| {
        u[(o, k)] - (0..n_rows).map(|j| seeds[o * n_rows + j].0 * p1.g(j, k)).sum::<f64>()
    });
    let sym = |m: DMatrix<f64>| (m.clone() + m.transpose()) * 0.5;
    let theta = (0..n * np).map(|i| rev.theta(i / np, i % np)).collect();
    Some(ExactRev { h: sym(own + u), c: sym(c), theta, np })
}

/// What the exact inner Hessian is of a subject's rows: per component `o` of `∇_η l` and row `j`,
/// `(d_oj, w_j)`, the component's adjoint of the prediction and `∂l/∂f_j`, and `∇_η l`'s derivative
/// in η itself, its predictions held: `H = own + Σ_j d_oj·G_jk + Σ_j w_j·Q_j`.
pub(super) fn hessian_seeds(
    model: &CompiledModel, subject: &Subject, ctx: &LikCtx, so: &StackedOmega, pv: &ParT<f64>,
    p1: &PredLanes<&[f64]>, eta: &[f64],
) -> Option<(Vec<(f64, f64)>, DMatrix<f64>)> {
    let (n, n_rows) = (eta.len(), p1.rows());
    let mut seeds = vec![(0.0, 0.0); n * n_rows];
    // `∇_η l`'s derivative in η itself, its predictions held.
    let own = if crate::sens::focei_kernel::hessian_through_predictions(ctx) {
        let f_v: Vec<f64> = (0..n_rows).map(|j| p1.v(j)).collect();
        let wd = crate::sens::focei_kernel::q_weights_and_slopes(ctx, &f_v, pv)?;
        for (j, &(w, d)) in wd.iter().enumerate() {
            for o in 0..n {
                seeds[o * n_rows + j] = (d * p1.g(j, o), w);
            }
        }
        let oi = &pv.omega.inv;
        DMatrix::from_fn(n, n, |a, b| 0.5 * (oi[a][b] + oi[b][a]))
    } else if let Some(rows) = row_gradient_adjoints(model, subject, ctx, so, pv, p1, eta) {
        for (o, a) in rows.base.iter().enumerate() {
            for j in 0..n_rows {
                seeds[o * n_rows + j] = (rows.f[j].adj(a), rows.s[j]);
            }
        }
        DMatrix::from_fn(n, n, |o, k| rows.eta[k].adj(&rows.base[o]))
    } else {
        use kernel::Leaf;
        let mut inp = kernel::Inputs::default();
        let (pr, _) = param_leaves(pv, so, &mut inp);
        let fr: Vec<Leaf> = (0..n_rows).map(|j| inp.leaf(p1.v(j))).collect();
        let gr: Vec<Vec<Leaf>> =
            (0..n_rows).map(|j| (0..n).map(|k| inp.leaf(p1.g(j, k))).collect()).collect();
        let er: Vec<Leaf> = eta.iter().map(|&v| inp.leaf(v)).collect();
        let placed = so.placed.iter().map(|p| &p.1).collect::<Vec<_>>();
        let kr = kernel::kernel_run(
            model,
            subject,
            kernel::variant_of(&(9u8, n_rows, n, &placed)),
            Layout::F64,
            &inp.vals,
            n,
            &|lv| {
                let t = |l: &Leaf| l.tr(lv);
                let fr: Vec<kj_tr::Tr> = fr.iter().map(t).collect();
                let gr: Vec<Vec<kj_tr::Tr>> =
                    gr.iter().map(|r| r.iter().map(t).collect()).collect();
                let er: Vec<kj_tr::Tr> = er.iter().map(t).collect();
                inner_grad(ctx, &fr, &gr, &er, &param_tr(model, subject, &pr, lv)?, None)
            },
        )?;
        let units: Vec<Vec<f64>> =
            (0..n).map(|o| (0..n).map(|c| f64::from(u8::from(c == o))).collect()).collect();
        let adj = kr.reverse_values(&units)?;
        for (o, a) in adj.iter().enumerate() {
            for j in 0..n_rows {
                seeds[o * n_rows + j] = (fr[j].adj(a), gr[j][o].adj(a));
            }
        }
        DMatrix::from_fn(n, n, |o, k| er[k].adj(&adj[o]))
    };
    Some((seeds, own))
}

/// The symmetric `W` of a packed adjoint `adj` of a symmetric matrix's lower triangle, with
/// `Σ_t adj_t·Q_t = Σ_ab W_ab·Q_ab` for every packed symmetric `Q`: an off-diagonal entry
/// feeds both `W_ab` and `W_ba`, so each takes half of it.
pub(super) fn packed_adjoint_matrix(adj: &[f64], n: usize) -> DMatrix<f64> {
    DMatrix::from_fn(n, n, |a, b| {
        let v = adj[crate::sens::jet::tri(a, b)];
        if a == b {
            v
        } else {
            0.5 * v
        }
    })
}

/// `W = L·D·Lᵀ` with `L` unit lower-triangular, unpivoted: the directions the directional
/// layout's chunks are folded for (`kernel_jit::lower_spec`). Direction `r` (column `r` of
/// `L`) is zero in η `0..r` and one in η `r`, so a value that depends only on the first `k`
/// η carries no lane past `k`, and a direct η seed is as sparse as a one-hot one. Any
/// `Σ_r d_r·l_r·l_rᵀ = W` contracts `Σ_ab W_ab·Q_ab = Σ_r d_r·l_rᵀ·Q·l_r`; `W`'s eigenpairs
/// did the same along dense directions, which no chunk input folds (measured below,
/// `kernel_jit::lower_spec`).
///
/// `W` is `±H⁻¹` up to scale (the adjoint of `log det H` through `Q`), definite wherever the
/// mode is a strict minimum, and an unpivoted `L·D·Lᵀ` of a definite matrix is backward stable.
/// A semidefinite `W`'s zero pivot gets weight zero. `None` where the factors do not reproduce
/// `W` (a zero pivot with a live column, which only an indefinite `W` has): the full layout then
/// serves.
///
/// Every comparison is of an entry with its own row's and column's size, never with the largest
/// of `W`: entry `(a, b)` carries `1/(units of η_a · η_b)`, so an additive η on a volume in µL
/// beside a log-scale one puts entries 1e14 apart in the same well-conditioned `W`, and a pivot
/// read against the largest would drop the small η's direction.
pub(super) fn ldl(w: &DMatrix<f64>) -> Option<(DMatrix<f64>, Vec<f64>)> {
    let n = w.nrows();
    let mut l = DMatrix::<f64>::identity(n, n);
    let mut d = vec![0.0; n];
    for j in 0..n {
        let dj = w[(j, j)] - (0..j).map(|k| l[(j, k)] * l[(j, k)] * d[k]).sum::<f64>();
        if !dj.is_finite() {
            return None;
        }
        // A zero pivot of a semidefinite `W` (its column below is zero too, which the residual
        // check confirms): weight zero, the direction left one-hot.
        if dj.abs() <= 1e-14 * w[(j, j)].abs() {
            continue;
        }
        d[j] = dj;
        for i in j + 1..n {
            let v = w[(i, j)] - (0..j).map(|k| l[(i, k)] * l[(j, k)] * d[k]).sum::<f64>();
            l[(i, j)] = v / dj;
        }
    }
    let reproduced = (0..n).all(|a| {
        (0..=a).all(|b| {
            let r: f64 = (0..=b).map(|k| l[(a, k)] * d[k] * l[(b, k)]).sum();
            let size = (w[(a, a)].abs().sqrt() * w[(b, b)].abs().sqrt()).max(w[(a, b)].abs());
            (r - w[(a, b)]).abs() <= 1e-13 * size
        })
    });
    reproduced.then_some((l, d))
}

/// The contracted layout's directions for `W` under the plan's order `rank` (η `k` on
/// direction `rank[k]`, `kernel_jit::Plan::th_rank`): `W = Σ_p sign_p·V_p·V_pᵀ` over `parts`, a
/// run of the layout each, `V`'s columns in η's coordinates. They are the columns of [`ldl`] of
/// `W`, η permuted into that order, times `√|d_r|`, so no weight enters a kernel. A definite `W`
/// is one part. Where a pivot is zero or has the other sign, the first part takes it at `1` or
/// `|d_r|` (its directions span every η, which [`Dirs::coords`] needs) and a second one takes the
/// excess off again.
pub(super) struct Dirs {
    pub parts: Vec<(DMatrix<f64>, f64)>,
    scale: Vec<f64>,
    l: DMatrix<f64>,
    /// `order[i]` is the η ranked `i`.
    order: Vec<usize>,
}

#[cfg(any(test, feature = "test-support"))]
thread_local! {
    /// Test switch: the first part of every [`Dirs`] takes three times `W`, so a second takes two
    /// off again, as for an indefinite `W`.
    pub static SPLIT_W: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

impl Dirs {
    pub(super) fn new(w: &DMatrix<f64>, rank: &[u16]) -> Option<Dirs> {
        let n = w.nrows();
        let mut order = vec![usize::MAX; n];
        for (k, &r) in rank.iter().enumerate().take(n) {
            *order.get_mut(r as usize)? = k;
        }
        if order.contains(&usize::MAX) {
            return None;
        }
        let wp = DMatrix::from_fn(n, n, |i, j| w[(order[i], order[j])]);
        let (l, d) = ldl(&wp)?;
        let sign = if d.iter().sum::<f64>() < 0.0 { -1.0 } else { 1.0 };
        #[cfg_attr(not(any(test, feature = "test-support")), allow(unused_mut))]
        let mut taken: Vec<f64> = d.iter().map(|x| if *x == 0.0 { 1.0 } else { x.abs() }).collect();
        #[cfg(any(test, feature = "test-support"))]
        if SPLIT_W.with(std::cell::Cell::get) {
            taken.iter_mut().for_each(|t| *t *= 3.0);
        }
        let excess: Vec<f64> = taken.iter().zip(&d).map(|(t, x)| t - sign * x).collect();
        let columns =
            |w: &[f64]| DMatrix::from_fn(n, n, |k, r| l[(rank[k] as usize, r)] * w[r].sqrt());
        let mut parts = vec![(columns(&taken), sign)];
        if excess.iter().any(|&x| x > 0.0) {
            parts.push((columns(&excess), -sign));
        }
        let scale = taken.iter().map(|t| t.sqrt()).collect();
        Some(Dirs { parts, scale, l, order })
    }

    /// `β` with `Σ_r β_r·v_r = a` over the first part's columns: an adjoint `a` of `G` in the
    /// directions' coordinates (`Σ_r β_r·v_rᵀG = aᵀG`).
    pub(super) fn coords(&self, a: &[f64]) -> Vec<f64> {
        let ap: Vec<f64> = self.order.iter().map(|&k| a[k]).collect();
        let mut b = unit_lower_solve(&self.l, &ap);
        b.iter_mut().zip(&self.scale).for_each(|(b, s)| *b /= s);
        b
    }
}

/// `β` with `L·β = a`, `L` unit lower-triangular ([`ldl`]'s): forward substitution.
pub(super) fn unit_lower_solve(l: &DMatrix<f64>, a: &[f64]) -> Vec<f64> {
    let mut b = a.to_vec();
    for r in 0..b.len() {
        b[r] -= (0..r).map(|k| l[(r, k)] * b[k]).sum::<f64>();
    }
    b
}

/// A quadrature node's plan forward at `b`: its rows, the plan, and the forward. An SDE
/// subject's rows are its filter's (predictions, then variances), one plan over θ then σ (#1285).
#[allow(clippy::too_many_arguments)]
fn node_forward(
    model: &CompiledModel, subject: &Subject,
    lay: Option<&crate::stats::stacked_layout::StackedLayout>, theta: &[f64], sigma: &[f64],
    sde: bool, mode_plan: Option<&PlanArc>, b: &[f64],
) -> Option<(Vec<f64>, PlanArc, kj_fwd::Fwd)> {
    let (plan, du, f) = if sde {
        plan_forward_in(model, subject, lay, theta, Some(sigma), b, Layout::F64)?
    } else {
        plan_forward_f64(mode_plan, model, subject, lay, theta, b)?
    };
    Some((du, plan, f))
}

// How many node reverses the streaming reduction has run, a test's proof that the grid ran
// through the loop.
#[cfg(any(test, feature = "test-support"))]
thread_local! {
    pub static NODE_REVERSES: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

/// The running `Σ_j e^{t_j − M} · (adjoint of t_j)` of the grid's nodes, with the maximum `M`
/// and the running `S = Σ e^{t_j − M}` they are scaled by.
struct NodeSum {
    max: f64,
    s: f64,
    /// `∂t/∂(leaves 0..n_prefix)`: the parameters.
    prefix: Vec<f64>,
    /// `∂t/∂L` (the anchor factor's lower triangle) and `∂t/∂η̂`.
    lh: Vec<f64>,
    er: Vec<f64>,
    /// `∂t/∂(θ, σ)` through the node's plan forward.
    theta: Vec<f64>,
}

impl NodeSum {
    /// Rescale the accumulators to a maximum of `t` if it is a new one; returns `e^{t − M}`.
    fn weight(&mut self, t: f64) -> f64 {
        if t > self.max {
            if self.s > 0.0 {
                let r = (self.max - t).pexp();
                self.s *= r;
                for v in [&mut self.prefix, &mut self.lh, &mut self.er, &mut self.theta] {
                    v.iter_mut().for_each(|x| *x *= r);
                }
            }
            self.max = t;
        }
        (t - self.max).pexp()
    }
}

/// The quadrature (AGQ, Laplace) gradient of a subject through its plans; `None` where a
/// plan cannot be recorded.
///
/// A node that diverged is left out, as the objective leaves it out: a node scores
/// `individual_nll`'s `1e20` sentinel (`agq::agq_terms`), a log-term of ~-1e20 that
/// `logsumexp` takes to exactly zero weight, whose derivative is `0 * d(huge or non-finite)`
/// (a NaN that declined the whole subject, a `[covariate_nn]` DCM under 3-node AGQ, #3004). So a
/// node whose total term (the Gaussian `l` plus the non-Gaussian endpoint term `q`, the sum the
/// value path scores) is non-finite or the sentinel runs no reverse: the value and every
/// gradient component are unchanged by it. A finite node whose weight merely underflows runs
/// (`0 * finite`) or, at exactly zero weight, is skipped.
#[allow(clippy::too_many_arguments)]
pub(super) fn agq_planned(
    model: &CompiledModel, subject: &Subject,
    lay: Option<&crate::stats::stacked_layout::StackedLayout>, template: &ModelParameters,
    params: &ModelParameters, x: &[f64], eta: &[f64], ctx: &LikCtx, so: &StackedOmega,
    pv: &ParT<f64>, grid: &[(Vec<f64>, f64)], h_exact: Option<&DMatrix<f64>>, exact: bool,
    held: bool, ng: Option<&NgJets>, mut eta_dx: Option<&mut ModeOut>,
    mode_fwd: Option<&(PlanArc, Vec<f64>, kj_fwd::Fwd)>,
    var_fwd: Option<&(PlanArc, Vec<f64>, kj_fwd::Fwd)>, p1: &PredLanes<&[f64]>,
    rev: Option<&ExactRev>, not_served: &std::cell::Cell<bool>,
) -> Option<Vec<f64>> {
    let theta = &params.theta;
    let contracted = rev.is_some();
    let c_hess = rev.map(|r| &r.c);
    let n_bsv = model.n_eta;
    let n = eta.len();
    let n_obs = subject.observations.len();
    // The full second-order layout, formed only where `Q` is (the exact anchor, not contracted).
    let full = terms::layout2(n);
    // A reverse that seeds no `Q` lane runs at the first-order layout, the kept forward's
    // leading lanes.
    let first = terms::layout1(n);
    // An SDE subject's rows are its filter's (the kernel's rows `0..2n`, #1285): one plan
    // over θ then σ, at η̂ and at every node, in place of the predictions'.
    let sde = var_fwd.is_some();
    let filter = filter_sigma(&params.sigma.values, &params.residual_correlations);
    let sigma: &[f64] = &filter;
    let n_rows = p1.rows();
    let n_th = theta.len();
    let n_cols = n_th + if sde { sigma.len() } else { 0 };

    // ---- the part off the grid and ∇_η l from the kernel plan -------------------------
    // Every input that moves between calls is a leaf: the parameters (leaves `0..n_prefix`,
    // which every node's plan shares), the predictions and their jets at η̂ (`Q` too, which only
    // the exact anchor reads), η̂, and the non-Gaussian term's jets.
    use kernel::Leaf;
    let mut inp = kernel::Inputs::default();
    let (pr, om) = param_leaves(pv, so, &mut inp);
    let n_prefix = inp.vals.len();
    let fr: Vec<Leaf> = (0..n_rows).map(|j| inp.leaf(p1.v(j))).collect();
    // The contracted route's `C = Σ_j w_j Q_j` (packed), a leaf each so the kernel's reverse
    // gives `W`.
    let c_leaves: Vec<Leaf> = if let Some(c) = c_hess {
        (0..n)
            .flat_map(|a| (0..=a).map(move |b| (a, b)))
            .map(|(a, b)| inp.leaf(c[(a, b)]))
            .collect()
    } else {
        Vec::new()
    };
    let er: Vec<Leaf> = eta.iter().map(|&v| inp.leaf(v)).collect();
    let ng_r = ng.map(|jets| ng_leaves(n, jets, &mut inp));
    let n_l = n * (n + 1) / 2;
    let on_grid = !grid.is_empty();
    let placed = so.placed.iter().map(|p| &p.1).collect::<Vec<_>>();
    type T = kj_tr::Tr;
    // The matrix algebra in closed form (`ode_adjoint_objective`), or, outside its scope, `G`
    // and `Q` as leaves too and all of it on the plan.
    let g_vals: Vec<f64> =
        (0..n_rows).flat_map(|j| (0..n).map(move |k| (j, k))).map(|(j, k)| p1.g(j, k)).collect();
    let mut store = AnchorStore::default();
    let split_inp = kernel::Inputs { vals: inp.vals.clone() };
    let at = AnchorAt {
        ctx,
        so,
        inp: &split_inp,
        pr: &pr,
        f: &fr,
        eta: &er,
        ng: ng.zip(ng_r.as_ref()),
        c: c_hess.map(|c| (c, c_leaves.as_slice())),
        on_grid,
    };
    let mut split = if exact && !contracted {
        None
    } else {
        anchor_run(model, subject, &at, &g_vals, &mut store)
    };
    let (gr, qr): (Vec<Vec<Leaf>>, Vec<Vec<Leaf>>) = if split.is_some() {
        Default::default()
    } else {
        let gr = (0..n_rows).map(|j| (0..n).map(|k| inp.leaf(p1.g(j, k))).collect()).collect();
        let q = |inp: &mut kernel::Inputs, j: usize, t: usize| {
            if exact && !contracted {
                inp.leaf(p1.q(j, t))
            } else {
                Leaf::c(0.0)
            }
        };
        let qr = (0..n_rows).map(|j| (0..n_l).map(|t| q(&mut inp, j, t)).collect()).collect();
        (gr, qr)
    };
    let recorded = if split.is_some() {
        None
    } else {
        // Outputs: `A`'s part off the grid, `∇_η l`, and (with a grid) the anchor factor's lower
        // triangle, row by row, which the nodes' locations are built on.
        let n_out = 1 + n + if on_grid { n_l } else { 0 };
        let variant =
            kernel::variant_of(&(5u8, exact, contracted, on_grid, ng.map(|j| j.g.len()), &placed));
        let kr =
            kernel::kernel_run(model, subject, variant, Layout::F64, &inp.vals, n_out, &|lv| {
                let t = |l: Leaf| l.tr(lv);
                let c = T::from_f64;
                let fr: Vec<T> = fr.iter().map(|&l| t(l)).collect();
                let gr: Vec<Vec<T>> =
                    gr.iter().map(|r| r.iter().map(|&l| t(l)).collect()).collect();
                let qr: Vec<Vec<T>> =
                    qr.iter().map(|r| r.iter().map(|&l| t(l)).collect()).collect();
                let er: Vec<T> = er.iter().map(|&l| t(l)).collect();
                let pr = param_tr(model, subject, &pr, lv)?;
                let ngr = ng_r.as_ref().map(|n| ng_tr(n, lv));
                let mut h_a: Vec<Vec<T>> = if exact {
                    let mut h = crate::sens::focei_kernel::exact_inner_hessian_kernel(
                        ctx, &fr, &gr, &qr, &er, &pr,
                    )?;
                    for a in (0..n).filter(|_| contracted) {
                        for b in 0..=a {
                            let c = t(c_leaves[crate::sens::jet::tri(a, b)]);
                            h[a][b] = h[a][b] + c;
                            if a != b {
                                h[b][a] = h[b][a] + c;
                            }
                        }
                    }
                    h
                } else {
                    crate::sens::focei_kernel::focei_htilde(ctx, &fr, &gr, &er, &pr)?
                };
                if let Some(ngr) = ngr.as_ref() {
                    for k in 0..n_bsv {
                        for l in 0..n_bsv {
                            h_a[k][l] = h_a[k][l] + ngr.h[k][l];
                        }
                    }
                }
                let nh = h_a.len();
                let lh = factor_anchor(&mut h_a, pr.omega_inv(nh))?;
                let half_logdet = c(0.5) * crate::sens::focei_kernel::chol_logdet(&lh);
                let ng_q = ngr.as_ref().map_or(c(0.0), |n| n.q);
                let a = if on_grid {
                    c(0.5 * n as f64 * std::f64::consts::PI.pln()) + half_logdet
                } else {
                    inner_l(ctx, &fr, &er, &pr, None)? + ng_q + half_logdet
                };
                let mut lg = inner_grad(ctx, &fr, &gr, &er, &pr, None)?;
                if let Some(ngr) = ngr.as_ref() {
                    for k in 0..n {
                        lg[k] = lg[k] + ngr.g[k];
                    }
                }
                let mut outs = vec![a];
                outs.extend(lg);
                if on_grid {
                    for i in 0..n {
                        outs.extend(lh[i][..=i].iter().copied());
                    }
                }
                Some(outs)
            })?;
        // The adjoint rows of `A`'s part off the grid and of each `∇_η l` component.
        let unit =
            |o: usize| -> Vec<f64> { (0..n_out).map(|c| if c == o { 1.0 } else { 0.0 }).collect() };
        let base = kr.reverse_values(&(0..=n).map(unit).collect::<Vec<_>>())?;
        Some((kr, base))
    };
    let value = |o: usize| match (&split, &recorded) {
        (Some(r), _) if o == 0 => r.value,
        (Some(r), _) => r.grad_l[o - 1],
        (None, Some((kr, _))) => kr.value(o),
        (None, None) => f64::NAN,
    };
    let value0 = value(0);
    let grad_l: Vec<f64> = (0..n).map(|k| value(1 + k)).collect();
    // The anchor factor's lower triangle, and its adjoint folded back once the nodes gave it.
    let lh_vals: Vec<f64> = match (&split, &recorded) {
        (_, _) if !on_grid => Vec::new(),
        (Some(r), _) => r.factor(),
        (None, Some((kr, _))) => (0..n_l).map(|t| kr.value(1 + n + t)).collect(),
        (None, None) => Vec::new(),
    };

    // ---- the grid: every node's term and its reverse, one node at a time -----------------
    let mut theta_nodes = vec![0.0; n_cols];
    // Per node its softmax weight's numerator `t_j` (none: left out), `A`'s adjoint of `q_j` is
    // that node's weight.
    let mut node_t: Vec<Option<f64>> = vec![None; grid.len()];
    // Where each node sits. Built on the kernel's own factor `L`, so a node and its derivative
    // belong to the same branch of the anchor (`factor_anchor`) however close `H` is to singular.
    let mut node_b: Vec<Vec<f64>> = Vec::with_capacity(grid.len());
    let mut objective = value0;
    let mut minus_nodes = None;
    if on_grid {
        let mode_plan = mode_fwd.map(|m| &m.0);
        let mut sum = NodeSum {
            max: f64::NEG_INFINITY,
            s: 0.0,
            prefix: vec![0.0; n_prefix],
            lh: vec![0.0; n_l],
            er: vec![0.0; n],
            theta: vec![0.0; n_cols],
        };
        // The location's plan: `b = η̂ + √2·L⁻ᵀz`, over the leaves `[L, η̂, z]`, one for every
        // subject of this dimension.
        let loc_variant = kernel::variant_of(&(6u8, n));
        let loc_f = |lv: &[T]| -> Option<Vec<T>> {
            let c = T::from_f64;
            let lh = |i: usize, j: usize| lv[i * (i + 1) / 2 + j];
            let mut step = vec![c(0.0); n];
            for i in (0..n).rev() {
                let mut acc = lv[n_l + n + i];
                for jj in (i + 1)..n {
                    acc = acc - lh(jj, i) * step[jj];
                }
                step[i] = acc / lh(i, i);
            }
            Some((0..n).map(|k| lv[n_l + k] + c(std::f64::consts::SQRT_2) * step[k]).collect())
        };
        let mut loc_plan = None;
        let mut term_plan = None;
        for (j, (z, cw)) in grid.iter().enumerate() {
            // The node's location, a plan run on `[L, η̂, z]`.
            let loc_in: Vec<f64> = lh_vals.iter().chain(eta).chain(z.iter()).copied().collect();
            let loc = match loc_plan
                .as_ref()
                .and_then(|p| kernel::KernelRun::of_plan(p, Layout::F64, &loc_in, n))
            {
                Some(r) => r,
                None => {
                    let r = kernel::kernel_run_shared(
                        model,
                        subject,
                        loc_variant.clone(),
                        Layout::F64,
                        &loc_in,
                        n,
                        &loc_f,
                    )?;
                    loc_plan = Some(r.plan().clone());
                    r
                }
            };
            let b: Vec<f64> = (0..n).map(|k| loc.value(k)).collect();
            node_b.push(b.clone());
            // The non-Gaussian term's value and η-gradient at the node.
            let ng_node = match ng {
                Some(_) => Some(ng_value_grad(model, subject, theta, &b[..n_bsv])?),
                None => None,
            };
            let fwd = if n_obs == 0 {
                None
            } else {
                Some(node_forward(model, subject, lay, theta, sigma, sde, mode_plan, &b)?)
            };
            // The term the value path scores at this node, in plain arithmetic: whether the
            // node is one the objective drops (its predictions `NaN`, a variance out of range).
            let unusable = || {
                let du = fwd.as_ref().map_or(&[][..], |(du, ..)| &du[..]);
                !inner_l(ctx, du, &b, pv, None).is_some_and(|l| {
                    crate::stats::likelihood::is_usable_subject_nll(
                        l + ng_node.as_ref().map_or(0.0, |(q, _)| *q),
                    )
                })
            };
            if fwd.as_ref().is_some_and(|(du, ..)| du.iter().any(|v| !v.is_finite())) {
                continue;
            }
            // The node's term over the leaves `[parameters, b, c, b₀, f, q, ∂q/∂b]` (`b₀ = b`, held:
            // where the non-Gaussian term is linearised).
            let mut tin = kernel::Inputs { vals: inp.vals[..n_prefix].to_vec() };
            let b_l: Vec<Leaf> = b.iter().map(|&v| tin.leaf(v)).collect();
            let cw_l = tin.leaf(*cw);
            let b0_l: Vec<Leaf> = b.iter().map(|&v| tin.leaf(v)).collect();
            let f_l: Vec<Leaf> =
                fwd.iter().flat_map(|(fv, ..)| fv.iter()).map(|&v| tin.leaf(v)).collect();
            let (q_l, gq_l): (Leaf, Vec<Leaf>) = match &ng_node {
                Some((q, gq)) => {
                    (tin.leaf(*q), gq.iter().take(n_bsv).map(|&v| tin.leaf(v)).collect())
                }
                None => (Leaf::c(0.0), Vec::new()),
            };
            let term_variant = kernel::variant_of(&(7u8, f_l.len(), ng.map(|_| n_bsv), &placed));
            let term_f = |lv: &[T]| -> Option<Vec<T>> {
                let t = |l: Leaf| l.tr(lv);
                let one = T::from_f64(1.0);
                let pr = param_tr(model, subject, &pr, lv)?;
                let b: Vec<T> = b_l.iter().map(|&l| t(l)).collect();
                let fb: Vec<T> = f_l.iter().map(|&l| t(l)).collect();
                let qb = match ng {
                    Some(_) => {
                        t(q_l)
                            + wsum3(0.0, (0..n_bsv).map(|k| (t(gq_l[k]), b[k] - t(b0_l[k]), one)))
                    }
                    None => T::from_f64(0.0),
                };
                let lq = inner_l(ctx, &fb, &b, &pr, None)? + qb;
                Some(vec![t(cw_l) - lq, lq])
            };
            let term = match term_plan
                .as_ref()
                .and_then(|p| kernel::KernelRun::of_plan(p, Layout::F64, &tin.vals, 2))
            {
                Some(r) => r,
                None => {
                    // A term that cannot be formed is a dropped node when the value path drops
                    // it, else the subject's failure.
                    let Some(r) = kernel::kernel_run(
                        model,
                        subject,
                        term_variant,
                        Layout::F64,
                        &tin.vals,
                        2,
                        &term_f,
                    ) else {
                        if unusable() {
                            continue;
                        }
                        return None;
                    };
                    term_plan = Some(r.plan().clone());
                    r
                }
            };
            let (t_j, lq) = (term.value(0), term.value(1));
            // A node the objective drops (see the function's docs).
            if !crate::stats::likelihood::is_usable_subject_nll(lq) || !t_j.is_finite() {
                continue;
            }
            node_t[j] = Some(t_j);
            let e = sum.weight(t_j);
            sum.s += e;
            if e == 0.0 {
                continue;
            }
            #[cfg(any(test, feature = "test-support"))]
            NODE_REVERSES.with(|c| c.set(c.get() + 1));
            let radj = term.reverse_one(&[1.0, 0.0])?;
            let mut rb: Vec<f64> = b_l.iter().map(|l| l.adj(&radj)).collect();
            // The node's predictions: `ā` back through its plan to its location (`Gᵀā`) and θ.
            if let Some((_, plan, ff)) = &fwd {
                let du: Vec<f64> = f_l.iter().map(|l| l.adj(&radj)).collect();
                if du.iter().any(|&x| x != 0.0) {
                    let (mut ub, mut pb) = (vec![0.0; n], vec![0.0; plan.n_theta()]);
                    if !plan.reverse_from(ff, Layout::F64, 1, &mut ub, &mut pb, &du) {
                        return None;
                    }
                    for (r, u) in rb.iter_mut().zip(&ub) {
                        *r += u;
                    }
                    for (t, d) in sum.theta.iter_mut().zip(&pb) {
                        *t += e * d;
                    }
                }
            }
            // Through the location to `L` and η̂, then every leaf's adjoint under the weight.
            let ladj = loc.reverse_one(&rb)?;
            for (a, v) in sum.lh.iter_mut().zip(&ladj[..n_l]) {
                *a += e * v;
            }
            for (a, v) in sum.er.iter_mut().zip(&ladj[n_l..n_l + n]) {
                *a += e * v;
            }
            for (a, v) in sum.prefix.iter_mut().zip(&radj[..n_prefix]) {
                *a += e * v;
            }
        }
        if sum.s <= 0.0 {
            return None;
        }
        // `A = (part off the grid) − (M + ln S)`; its adjoints are `−Σ/S`.
        objective = value0 - (sum.max + sum.s.pln());
        let neg = |v: &f64| -v / sum.s;
        for (t, d) in theta_nodes.iter_mut().zip(&sum.theta) {
            *t += neg(d);
        }
        let all = |v: &[f64]| -> Vec<f64> { v.iter().map(neg).collect() };
        minus_nodes = Some((all(&sum.prefix), all(&sum.er), all(&sum.lh)));
        // Each node's weight, which `A`'s adjoint of its `q_j` is.
        let lse = sum.max + sum.s.pln();
        for t in node_t.iter_mut().flatten() {
            *t = (*t - lse).pexp();
        }
    }
    let node_w = node_t;
    // The nodes' adjoints of the factor, folded back through `H_a`, then of the leaves.
    if let (Some(r), Some((_, _, lh))) = (split.as_mut(), &minus_nodes) {
        r.add_factor_adjoint(lh)?;
    }
    let (mut base, g_bar, s_row) = match (split, recorded) {
        (Some(r), _) => (r.base, r.g_bar, r.s),
        (None, Some((kr, mut base))) => {
            if let Some((_, _, lh)) = &minus_nodes {
                let mut seed = vec![0.0; 1 + n];
                seed.extend(lh);
                for (a, c) in base[0].iter_mut().zip(kr.reverse_one(&seed)?.iter()) {
                    *a += c;
                }
            }
            let g_bar = gr.iter().flatten().map(|l| l.adj(&base[0])).collect();
            let weight = |r: &Vec<Leaf>| r.first().map_or(0.0, |l| l.adj(&base[1]));
            let s_row = gr.iter().map(weight).collect();
            (base, g_bar, s_row)
        }
        (None, None) => return None,
    };
    if let Some((prefix, at_eta, _)) = &minus_nodes {
        base[0].iter_mut().zip(prefix).for_each(|(a, v)| *a += v);
        for (l, v) in er.iter().zip(at_eta) {
            if let Some(i) = l.i {
                base[0][i as usize] += v;
            }
        }
    }
    // The contracted route's second-order step (module docs, steps 4-5): `W` from the adjoints of
    // `C`, its `L·D·Lᵀ`, the contracted forward's `κ`, and `B`'s adjoint folded into `A`'s.
    let mut contract = || {
        let (plan, _, _) = mode_fwd.or(var_fwd)?;
        let adj: Vec<f64> = c_leaves.iter().map(|&l| l.adj(&base[0])).collect();
        let w = packed_adjoint_matrix(&adj, n);
        let dirs = Dirs::new(&w, plan.th_rank())?;
        let layout = Layout { n: n as u16, m: 1, th: true, wide: false, tan: 0 };
        let l = layout.lanes();
        let mut pp = kj_fwd::Buf::new(plan.n_theta() * l);
        // An SDE filter's plan runs over θ then σ.
        for (j, &t) in theta.iter().chain(if sde { sigma } else { &[] }).enumerate() {
            pp[j * l] = t;
        }
        let mut kappa = vec![0.0; n_rows];
        let mut runs = Vec::with_capacity(dirs.parts.len());
        for (v, sign) in &dirs.parts {
            let mut u = kj_fwd::Buf::new(n * l);
            for k in 0..n {
                u[k * l] = eta[k];
                for r in 0..n {
                    u[k * l + 1 + r] = v[(k, r)];
                }
            }
            let (_, du, fwd) = serve_forward(plan, layout, &u, &pp, n_rows)?;
            kappa.iter_mut().enumerate().for_each(|(j, x)| *x += 2.0 * sign * du[j * l + 1 + n]);
            runs.push(fwd);
        }
        // `B = Σ_j w_j·κ_j`, `w_j = ∂l/∂f_j`: the data term's derivative along `κ` in the
        // predictions, one dual pass whatever couples the rows. Its adjoint is the one place `w`
        // (so `f`, η and σ) meets `Q` once `C` is a leaf, and at `κ` it is `w` itself.
        let mut binp = kernel::Inputs { vals: inp.vals.clone() };
        let kap: Vec<Leaf> = kappa.iter().map(|&x| binp.leaf(x)).collect();
        let kernel_b = kernel::kernel_run(
            model,
            subject,
            kernel::variant_of(&(8u8, n_rows, n, &placed)),
            Layout::F64,
            &binp.vals,
            1,
            &|lv| {
                type D = crate::sens::jet::DualT<1, T>;
                let fr: Vec<D> =
                    fr.iter().zip(&kap).map(|(f, k)| D { v: f.tr(lv), g: [k.tr(lv)] }).collect();
                let er: Vec<D> =
                    er.iter().map(|e| D { v: e.tr(lv), g: [T::from_f64(0.0)] }).collect();
                let pr = param_tr(model, subject, &pr, lv)?.wrap::<1>();
                let data = crate::sens::focei_kernel::data_l(ctx, &fr, &er, &pr, None)?;
                Some(vec![T::from_f64(0.5) * data.g[0]])
            },
        )?;
        let bb = kernel_b.reverse_one(&[1.0])?;
        for (a, c) in base[0].iter_mut().zip(bb.iter()) {
            *a += c;
        }
        let hw: Vec<f64> = kap.iter().map(|k| k.adj(&bb)).collect();
        Some((layout, runs, dirs, hw, plan))
    };
    let th = if contracted {
        let served = contract();
        if served.is_none() {
            not_served.set(true);
            return None;
        }
        served
    } else {
        None
    };
    let ba = |o: usize, v: Leaf| v.adj(&base[o]);

    // ---- reverse 1: A through the predictions at η̂ ------------------------------------
    // Seeds of output combination `c` (over the lanes `[A, ∇_η l]`) on (f, G, and at the
    // second-order layout `Q`), `lf` lanes per row.
    let seed_preds = |c: &[f64], du: &mut [f64], lf: usize| {
        let comb = |v: Leaf| -> f64 {
            c.iter().enumerate().filter(|(_, &k)| k != 0.0).map(|(o, &k)| k * ba(o, v)).sum()
        };
        for j in 0..n_rows {
            du[j * lf] = comb(fr[j]);
            for k in 0..n {
                // `(∇_η l)_o` reads a row's `G` as `s·G_o`.
                du[j * lf + 1 + k] = c[0] * g_bar[j * n + k] + c[1 + k] * s_row[j];
            }
            if lf > 1 + n {
                for t in 0..qr.get(j).map_or(0, Vec::len) {
                    du[j * lf + 1 + n + t] = comb(qr[j][t]);
                }
            }
        }
    };
    // The plans' reverses at η̂ over `rl`: `seeds` rows of seeds over all `n_rows` rows (the
    // predictions', then the variances'), each plan taking its own rows. Returns the η lanes
    // (both plans' summed) and, per seed, the θ (then σ) adjoints.
    let reverse_at_mode = |seeds: usize, du_bar: &[f64], rl: Layout| {
        let lf = rl.lanes();
        let (nu, w_out) = (n * lf, n_rows * lf);
        let (mut ub, mut pb) = (vec![0.0; seeds * nu], vec![0.0; seeds * n_cols]);
        let mut off = 0;
        for (plan, _, fwd) in [mode_fwd, var_fwd].into_iter().flatten() {
            let (w_p, cols) = (plan.n_out() * lf, plan.n_theta());
            let mut dub = vec![0.0; seeds * w_p];
            for s in 0..seeds {
                dub[s * w_p..(s + 1) * w_p]
                    .copy_from_slice(&du_bar[s * w_out + off..s * w_out + off + w_p]);
            }
            off += w_p;
            let (mut u, mut p) = (vec![0.0; seeds * nu], vec![0.0; seeds * cols * lf]);
            if !plan.reverse_from(fwd, rl, seeds, &mut u, &mut p, &dub) {
                return None;
            }
            for (a, b) in ub.iter_mut().zip(&u) {
                *a += b;
            }
            for s in 0..seeds {
                for j in 0..cols {
                    pb[s * n_cols + j] += p[(s * cols + j) * lf];
                }
            }
        }
        Some((ub, pb))
    };
    let mut a_seed = vec![0.0; 1 + n];
    a_seed[0] = 1.0;
    // Only the exact anchor reads `Q`, so only its reverse 1 seeds it. The Gauss-Newton anchor
    // ran the mode forward first order, so one walk back carries `A` and the `n` components of
    // `∇_η l` (`gradient_and_curvature_rows`): `A`'s η lanes, the exact inner Hessian's
    // contraction through the plans, and (linearly) every later `-wᵀ∇_η l` / mode-response
    // θ adjoint, with no second-order lane and no separate pass.
    let r1 = match &th {
        Some(t) => t.0,
        None if exact => full,
        None => first,
    };
    let lf = r1.lanes();
    let mut du_bar = vec![0.0; n_rows * lf];
    match &th {
        // `ā_f`, `ā_G` in the directions' coordinates (`L·β = ā_G`, so `Σ_r β_r·l_rᵀG = ā_Gᵀ·G`)
        // and `2w_j` on the contracted lane (a half sum).
        Some((_, _, dirs, hw, _)) => {
            for j in 0..n_rows {
                du_bar[j * lf] = ba(0, fr[j]);
                let a: Vec<f64> = g_bar[j * n..(j + 1) * n].to_vec();
                for (r, b) in dirs.coords(&a).into_iter().enumerate() {
                    du_bar[j * lf + 1 + r] = b;
                }
                du_bar[j * lf + 1 + n] = 2.0 * hw[j] * dirs.parts[0].1;
            }
        }
        None => seed_preds(&a_seed, &mut du_bar, lf),
    }
    let combined = if exact {
        None
    } else {
        // `A`'s lanes by its reverse and `∇_η l`'s `n` rows by the curvature sweep, one walk
        // back per plan.
        let nu = n * lf;
        let (mut ub, mut pb) = (vec![0.0; (1 + n) * nu], vec![0.0; (1 + n) * n_cols]);
        let mut off = 0;
        for (plan, _, fwd) in [mode_fwd, var_fwd].into_iter().flatten() {
            let rows = plan.n_out();
            let du = du_bar[off * lf..(off + rows) * lf].to_vec();
            let (u, p, rev) = gradient_and_curvature_rows(plan, fwd, n, du, |o, j| {
                (ba(1 + o, fr[off + j]), s_row[off + j])
            })?;
            off += rows;
            for (a, b) in ub.iter_mut().zip(&u) {
                *a += b;
            }
            for j in 0..plan.n_theta() {
                pb[j] += p[j * lf];
            }
            for o in 0..n {
                for k in 0..n {
                    ub[(1 + o) * nu + k * lf] += rev.eta(o, k);
                }
                for j in 0..plan.n_theta() {
                    pb[(1 + o) * n_cols + j] += rev.theta(o, j);
                }
            }
        }
        Some((ub, pb))
    };
    let (ub, pb) = match (&combined, &th) {
        (Some((u, p)), _) => (u[..n * lf].to_vec(), p[..n_cols].to_vec()),
        (None, Some((layout, runs, dirs, hw, plan))) => {
            let (mut u, mut p) = (vec![0.0; n * lf], vec![0.0; plan.n_theta() * lf]);
            for (i, fwd) in runs.iter().enumerate() {
                if i > 0 {
                    // The first part's run took every other seed.
                    du_bar.fill(0.0);
                    for j in 0..n_rows {
                        du_bar[j * lf + 1 + n] = 2.0 * hw[j] * dirs.parts[i].1;
                    }
                }
                if !plan.reverse_from(fwd, *layout, 1, &mut u, &mut p, &du_bar) {
                    not_served.set(true);
                    return None;
                }
            }
            (u, (0..n_cols).map(|j| p[j * lf]).collect())
        }
        (None, None) => reverse_at_mode(1, &du_bar, r1)?,
    };
    let mut grad_eta: Vec<f64> = (0..n).map(|k| ba(0, er[k]) + ub[k * lf]).collect();
    if let (Some(ngr), Some(ng)) = (ng_r.as_ref(), ng) {
        let d = ng_eta_contraction(ng, ngr, |v| ba(0, v))?;
        for k in 0..n_bsv {
            grad_eta[k] += d[k];
        }
    }
    // The inner Hessian the mode response solves with: the exact one, handed in under the
    // exact anchor; else the unit seeds' rows d(grad_eta l)_o / d eta_k, symmetrised, plus the
    // non-Gaussian second derivative.
    let h_inner = match h_exact {
        Some(h) => h.clone(),
        None => {
            let (u, _) = combined.as_ref()?;
            let h = DMatrix::from_fn(n, n, |o, k| ba(1 + o, er[k]) + u[((1 + o) * n + k) * lf]);
            let mut h = (h.clone() + h.transpose()) * 0.5;
            if let Some(ng) = ng {
                for a in 0..n_bsv {
                    for b in 0..n_bsv {
                        h[(a, b)] += ng.h[a][b];
                    }
                }
            }
            h
        }
    };
    let h_inner = &h_inner;
    // A's θ adjoint: at η̂, then through every node's predictions (their blocks' reverses).
    let mut theta_a: Vec<f64> = pb[..n_cols].to_vec();
    for (t, d) in theta_a.iter_mut().zip(&theta_nodes) {
        *t += d;
    }

    // ---- the mode solve ----------------------------------------------------------------
    let bvec = DVector::from_column_slice(&grad_eta);
    let mut at_mode = true;
    let w = match mode_solve(h_inner, &bvec, &grad_l, || {
        let mut g = inner_search_gradient(model, subject, lay, theta, eta, ctx, pv, None)?;
        if let Some(ng) = ng {
            for (gk, qk) in g.iter_mut().zip(&ng.g) {
                *gk += qk;
            }
        }
        Some(g)
    }) {
        Some(w) => w,
        None if held => {
            at_mode = false;
            DVector::zeros(n)
        }
        None => {
            if let Some(o) = eta_dx {
                o.polish = polish_proposal(h_inner, &grad_l);
            }
            return None;
        }
    };
    if at_mode {
        if let Some(o) = eta_dx.as_deref_mut().filter(|o| o.polishing) {
            o.polish = polish_proposal(h_inner, &grad_l).filter(|p| !(p.gn <= POLISH_TARGET_TOL));
        }
    }

    // ---- reverse 2: −wᵀ∇_η l and the rows, from the kept forward -----------------------
    let mut coefs: Vec<Vec<f64>> = vec![std::iter::once(0.0).chain(w.iter().map(|v| -v)).collect()];
    let want_rows = matches!(&eta_dx, Some(o) if o.want_dx) && at_mode;
    if want_rows {
        coefs.extend(eta_dx_coefs(h_inner, n_bsv));
    }
    // `∇_η l` reads `f` and `G` only: no `Q` seed, the first-order layout.
    let seeds = coefs.len();
    // Linear in the seeds: each combination's θ adjoint is its mix of the `(∇_η l)_o` seeds'
    // (row `o` of `unit`, stride `st`), where a reverse already gave those.
    let mix = |unit: &[f64], st: usize| {
        let mut out = vec![0.0; seeds * n_cols];
        for (s, c) in coefs.iter().enumerate() {
            for o in 0..n {
                for j in 0..n_cols {
                    out[s * n_cols + j] += c[1 + o] * unit[o * st + j];
                }
            }
        }
        out
    };
    let pb2 = match (&combined, rev) {
        (Some((_, pbc)), _) => mix(&pbc[n_cols..], n_cols),
        (None, Some(r)) => mix(&r.theta, r.np),
        _ => {
            let (l1, w_out) = (first.lanes(), n_rows * first.lanes());
            let mut du_bar = vec![0.0; seeds * w_out];
            for (s, c) in coefs.iter().enumerate() {
                seed_preds(c, &mut du_bar[s * w_out..(s + 1) * w_out], l1);
            }
            reverse_at_mode(seeds, &du_bar, first)?.1
        }
    };
    let theta_of = |s: usize| -> Vec<f64> { pb2[s * n_cols..(s + 1) * n_cols].to_vec() };
    let comb_adj = |c: &[f64], v: Leaf| -> f64 {
        c.iter().enumerate().filter(|(_, &k)| k != 0.0).map(|(o, &k)| k * ba(o, v)).sum()
    };
    let psi_c: Vec<f64> = std::iter::once(1.0).chain(w.iter().map(|v| -v)).collect();
    let psi_of = |v: Leaf| comb_adj(&psi_c, v);
    let mut theta_adj = theta_a;
    for (t, d) in theta_adj.iter_mut().zip(theta_of(0)) {
        *t += d;
    }
    if let (Some(ngr), Some(_)) = (ng_r.as_ref(), ng) {
        let (a_q, a_g, a_h) = ng_adjoints(ngr, n_bsv, psi_of);
        let mut parts = vec![NgSeed { eta: &eta[..n_bsv], a_q, a_g: &a_g, a_h: &a_h }];
        for (b, w) in node_b.iter().zip(&node_w) {
            if let Some(w) = w {
                parts.push(NgSeed { eta: &b[..n_bsv], a_q: *w, a_g: &[], a_h: &[] });
            }
        }
        for (t, d) in theta_adj.iter_mut().zip(ng_theta_adjoint(model, subject, theta, &parts)?) {
            *t += d;
        }
    }
    let out =
        packed_gradient(model, template, params, x.len(), &theta_adj, &psi_of, &pr, &om, so, pv);
    if !out.iter().all(|v| v.is_finite()) {
        return None;
    }
    if let Some(o) = eta_dx {
        // The objective the plan scored at this pass's `η̂`, over the nodes it kept: the value
        // `agq_subject_evaluate` would otherwise re-predict every node for.
        o.objective = Some(objective).filter(|a| a.is_finite());
        o.eta_dx = None;
        o.hessian = (o.want_hessian && at_mode)
            .then(|| h_inner.clone())
            .filter(|h| h.iter().all(|v| v.is_finite()));
        let n_rows = seeds - 1;
        if want_rows && n_rows > 0 {
            let row_c = |r: usize| coefs[1 + r].as_slice();
            let mut tas: Vec<Vec<f64>> = (0..n_rows).map(|r| theta_of(1 + r)).collect();
            if let Some(ngr) = ng_r.as_ref() {
                let ng_seeds: Vec<_> = (0..n_rows)
                    .map(|r| ng_adjoints(ngr, n_bsv, |v| comb_adj(row_c(r), v)))
                    .collect();
                let d = ng_theta_adjoint_seeds(model, subject, theta, &eta[..n_bsv], &ng_seeds)?;
                for (ta, d) in tas.iter_mut().zip(d) {
                    for (t, dv) in ta.iter_mut().zip(d) {
                        *t += dv;
                    }
                }
            }
            let mut cols = vec![DVector::<f64>::zeros(n_rows); x.len()];
            for (r, ta) in tas.iter().enumerate() {
                let of = |v: Leaf| comb_adj(row_c(r), v);
                let row =
                    packed_gradient(model, template, params, x.len(), ta, &of, &pr, &om, so, pv);
                for (c, v) in cols.iter_mut().zip(row) {
                    c[r] = -v;
                }
            }
            let ok = cols.iter().all(|c| c.iter().all(|v| v.is_finite()));
            o.eta_dx = ok.then_some(cols);
        }
    }
    Some(out)
}

#[cfg(test)]
mod ldl_tests {
    use super::{ldl, unit_lower_solve, Dirs};
    use nalgebra::DMatrix;

    /// `Σ_p sign_p·V_p·V_pᵀ` is `W` whatever its signs, in the plan's order, one part for a definite
    /// one and two otherwise; `coords` are an adjoint's in the first part's columns, a zero pivot's
    /// direction included.
    ///
    /// Mutations: the excess left out; a zero pivot taken at its own size (`β` divides by zero).
    #[test]
    fn the_parts_of_an_indefinite_w_add_up_to_it() {
        let rank = [2u16, 0, 3, 1];
        let diag = |d: [f64; 4]| {
            let l = DMatrix::from_fn(4, 4, |i, j| match i.cmp(&j) {
                std::cmp::Ordering::Less => 0.0,
                std::cmp::Ordering::Equal => 1.0,
                _ => ((2 * i + 5 * j) as f64).sin(),
            });
            let w = &l
                * DMatrix::from_diagonal(&nalgebra::DVector::from_vec(d.to_vec()))
                * l.transpose();
            // In η's own order: η `k` is ranked `rank[k]`.
            DMatrix::from_fn(4, 4, |a, b| w[(rank[a] as usize, rank[b] as usize)])
        };
        for (d, parts) in [
            ([1.5, 0.2, 3.0, 0.7], 1),
            ([-1.5, -0.2, -3.0, -0.7], 1),
            ([1.5, -0.2, 3.0, 0.7], 2),
            ([-1.5, 0.2, -3.0, 0.7], 2),
        ] {
            let w = diag(d);
            let dirs = Dirs::new(&w, &rank).expect("factors");
            assert_eq!(dirs.parts.len(), parts, "{d:?}");
            let sum = dirs
                .parts
                .iter()
                .fold(DMatrix::zeros(4, 4), |s, (v, sign)| s + v * v.transpose() * *sign);
            let gap = (sum - &w).amax();
            assert!(gap <= 1e-14 * w.amax() * 4.0, "{d:?}: {gap:e}");
            let a = [0.3, -1.1, 0.4, 2.0];
            let b = nalgebra::DVector::from_vec(dirs.coords(&a));
            let back = &dirs.parts[0].0 * b;
            for (x, y) in back.iter().zip(&a) {
                assert!((x - y).abs() <= 1e-13, "{d:?}: {x} for {y}");
            }
        }
        // A semidefinite one: a zero row and column.
        let mut w = definite(4, -1.0);
        w.row_mut(1).fill(0.0);
        w.column_mut(1).fill(0.0);
        let dirs = Dirs::new(&w, &[0, 1, 2, 3]).expect("factors");
        let sum = dirs
            .parts
            .iter()
            .fold(DMatrix::zeros(4, 4), |s, (v, sign)| s + v * v.transpose() * *sign);
        assert!((sum - &w).amax() <= 1e-14 * w.amax() * 4.0);
        assert!(dirs.coords(&[0.0, 1.0, 0.0, 0.0]).iter().all(|b| b.is_finite()));
    }

    /// `A·Aᵀ` (positive definite) from a fixed non-symmetric `A`, scaled by `sign`.
    fn definite(n: usize, sign: f64) -> DMatrix<f64> {
        let a = DMatrix::from_fn(n, n, |i, j| {
            ((3 * i + 7 * j + 1) as f64).sin() + if i == j { 2.0 } else { 0.0 }
        });
        (&a * a.transpose()) * sign
    }

    /// `L·D·Lᵀ` reproduces a definite `W` of either sign to round-off, `L` is unit lower-triangular
    /// (the contracted layout's fold reads exactly that: `kernel_jit::lower_spec`), and
    /// `unit_lower_solve` inverts it. A semidefinite `W` (a zero row and column) keeps a zero
    /// weight on a one-hot direction; an indefinite one with a zero leading pivot declines.
    #[test]
    fn ldl_reproduces_definite_and_semidefinite_w_and_declines_a_zero_pivot() {
        for (n, sign) in [(1, 1.0), (3, 1.0), (6, -1.0), (14, 1.0)] {
            let w = definite(n, sign);
            let (l, d) = ldl(&w).expect("a definite W factors");
            let back = &l
                * DMatrix::from_diagonal(&nalgebra::DVector::from_vec(d.clone()))
                * l.transpose();
            let scale = w.amax();
            assert!((back - &w).amax() <= 1e-14 * scale * n as f64, "n {n}");
            for r in 0..n {
                assert_eq!(l[(r, r)], 1.0);
                for k in 0..r {
                    assert_eq!(l[(k, r)], 0.0, "zero above the diagonal");
                }
                assert!(d[r] * sign > 0.0, "every weight has W's sign");
            }
            let a: Vec<f64> = (0..n).map(|k| (k as f64 * 0.7).cos()).collect();
            let b = unit_lower_solve(&l, &a);
            for k in 0..n {
                let lb: f64 = (0..n).map(|r| l[(k, r)] * b[r]).sum();
                assert!((lb - a[k]).abs() <= 1e-12 * (1.0 + a[k].abs()), "L·β = a at {k}");
            }
        }
        // Entries 1e14 apart, as η in very different units give: every pivot is kept, and each
        // entry is reproduced to its own size.
        let units = [1e7, 1.0, 1e-7, 1.0];
        let w = definite(4, 1.0);
        let w = DMatrix::from_fn(4, 4, |a, b| units[a] * w[(a, b)] * units[b]);
        let (l, d) = ldl(&w).expect("a definite W factors in any units");
        for a in 0..4 {
            assert!(d[a] > 0.0, "direction {a} keeps its weight");
            for b in 0..4 {
                let r: f64 = (0..4).map(|k| l[(a, k)] * d[k] * l[(b, k)]).sum();
                let size = (w[(a, a)] * w[(b, b)]).sqrt();
                assert!((r - w[(a, b)]).abs() <= 1e-14 * size, "({a}, {b})");
            }
        }
        let mut w = definite(4, 1.0);
        for k in 0..4 {
            w[(1, k)] = 0.0;
            w[(k, 1)] = 0.0;
        }
        let (l, d) = ldl(&w).expect("a semidefinite W factors");
        assert_eq!(d[1], 0.0);
        assert!(
            (0..4).all(|k| l[(k, 1)] == if k == 1 { 1.0 } else { 0.0 }),
            "direction 1 stays one-hot"
        );
        let swap = DMatrix::from_row_slice(2, 2, &[0.0, 1.0, 1.0, 0.0]);
        assert!(ldl(&swap).is_none(), "an indefinite W with a zero leading pivot declines");
    }
}
