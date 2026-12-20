//! The AGQ / Laplace gradient through the subject's compiled plan (#2786): [`run_agq`]'s
//! quantity, with no taped recording.
//!
//! - At `η̂`, the second-order forward is kept ([`plan_forward`]).
//! - The objective `A` and `∇_η l(η̂)` come from the subject's kernel plan ([`kernel`]),
//!   one multi-seed reverse giving every output's adjoint at every leaf. A node's
//!   predictions are leaves of it and its location `b_j` an output: a node's reverse turns
//!   `A`'s adjoint of its predictions into `Gᵀā`, which one more kernel reverse seeded on
//!   the `b_j` carries to the leaves `b_j` is built from — exact, with `G` never formed.
//! - Reverse 1 of the kept forward is seeded with `A`'s adjoints of `f`, `G` and `Q`. Its
//!   η lanes are the exact `∂A/∂η` through the predictions (the third-order `∂Q/∂η`
//!   contraction included, no directions), and its θ lanes are `∂A/∂θ` there.
//! - Reverse 2 seeds `−wᵀ∇_η l` and the mode-response rows, all fixed combinations of
//!   the `∇_η l` lanes; where a reverse already seeded each `(∇_η l)_o` (the Gauss–Newton
//!   anchor's, the contracted route's step 2) they are mixed from its θ lanes instead.
//! - A node's predictions are a value forward at `b_j` (of the plan whose guard holds
//!   there), kept for that value-only reverse.
//! - An endpoint-only subject (no prediction rows) has no plan: its term alone.
//!
//! # The contracted second-order route (exact anchor)
//!
//! The exact anchor differentiates `A` through `H_a`, which holds the η-Hessians `Q_j` of the
//! predictions only as `C = Σ_j ½ℓ_j′·Q_j` (`focei_kernel::q_weights`). Forming `Q` costs
//! `q(q+1)/2` second-order lanes forward and back. `A` reads `Q` through `C` alone, so with
//! `W = ∂A/∂C` (the matrix the kernel reverse returns, `-½H⁻¹` at one node, plus the grid's
//! response under AGQ), `Σ_t ā_t·Q_j,t = Σ_r s_r·v_rᵀ Q_j v_r` for `W = Σ_r s_r v_r v_rᵀ`. That
//! is the directional layout (`Layout::th`, η seeded along the `v_r`, chunks folded dense,
//! `kernel_jit::dense_spec`): `1 + 2q` lanes, whose reverse seeded `½ℓ_j′·s_r` gives the `∂Q/∂η`
//! contraction (the paper's ρ, van de Beek et al. 2026, Eq. 21, A8–A12). Steps:
//!
//! 1. first-order forward at `η̂` (the inner solve's own, adopted);
//! 2. `H` and `C = Σ_j ½ℓ_j′Q_j` from one multi-seed first-order reverse
//!    ([`exact_hessian_by_reverse`]: seed `o` is `(∇_η l)_o`'s adjoint in the predictions), whose
//!    θ lanes also stand in for reverse 2 below (its seeds are combinations of those);
//! 3. the kernel with `C` a leaf; its reverse gives
//!    `W` and every other adjoint of `A` (`f`, `G`, θ, nodes);
//! 4. `W = L·D·Lᵀ` ([`ldl`]); the directional forward along `L`'s columns gives
//!    `κ_j = Σ_r d_r h_jr = ⟨W, Q_j⟩`;
//! 5. a small kernel of the row weights `½ℓ_j′` alone, its reverse seeded `κ`, adds the adjoint of
//!    `B = Σ_j ½ℓ_j′κ_j` (how `A` moves with `ℓ_j′`, i.e. with `f` and σ, through the `Q` term);
//! 6. reverse 1 at the directional layout, seeded `(ā_f, L⁻¹ā_G, ½ℓ′d_r)`.
//!
//! The full second-order layout evaluates the same contraction on the dense `Q` lanes: it stays for
//! rows that read η directly, SDE filters, and as the test oracle (`ExactRoute::Layout2`); at
//! every `q` the contracted route costs no more (`contracted_route`).
use super::*;
use crate::sens::num::vm::Layout;

use crate::sens::num::{log_sum_exp, wsum3};

/// The contracted route's first-order reverse ([`exact_hessian_by_reverse`]): the exact inner
/// Hessian `H`, its second-order part `C = Σ_j w_j·Q_j`, and per `∇_η l` component `o` the
/// plan's θ adjoint `theta[o·np + i]`.
pub(super) struct ExactRev {
    pub h: DMatrix<f64>,
    pub c: DMatrix<f64>,
    theta: Vec<f64>,
    np: usize,
}

/// [`ExactRev`] at the first-order forward `fwd` of the subject's plan, with no `Q`: one reverse
/// of the plan with `q` seeds, seed `o` the adjoint of `(∇_η l)_o = Σ_j ½ℓ_j′·G_jo + (Ω⁻¹η)_o` in
/// the predictions (`½ℓ_j″·G_jo` on row `j`'s value, `½ℓ_j′` on its `G_jo`;
/// `focei_kernel::q_weights_and_slopes`, one row pass for both). Its η lanes are `∂(∇_η l)/∂η`
/// through the predictions, `Σ_j ½ℓ_j″·G_jGⱼᵀ + C`, so `H = ½(Ω⁻¹ + Ω⁻ᵀ)` plus them
/// (`focei_kernel::inner_hessian_through_predictions`) and `C` is them less the Gauss–Newton
/// sum; its θ lanes are every later seed's — the gradient's `−wᵀ∇_η l` and the mode-response rows
/// are fixed combinations of the `(∇_η l)_o`, so they are mixed from these rows with no reverse
/// of their own (as the Gauss–Newton anchor's `combined`).
pub(super) fn exact_hessian_by_reverse(
    ctx: &LikCtx, pv: &ParT<f64>, fwd: &(PlanArc, Vec<f64>, kj_fwd::Fwd), p1: &PredLanes<&[f64]>,
    eta: &[f64],
) -> Option<ExactRev> {
    let n = eta.len();
    let n_rows = p1.rows();
    let f_v: Vec<f64> = (0..n_rows).map(|j| p1.v(j)).collect();
    let wd = crate::sens::focei_kernel::q_weights_and_slopes(ctx, &f_v, pv)?;
    let fl = terms::layout1(n);
    let l = fl.lanes();
    let width = n_rows * l;
    let mut du_bar = vec![0.0; n * width];
    let mut gn = DMatrix::<f64>::zeros(n, n);
    for (j, &(w, d)) in wd.iter().enumerate() {
        for o in 0..n {
            let dg = d * p1.g(j, o);
            du_bar[o * width + j * l] = dg;
            du_bar[o * width + j * l + 1 + o] = w;
            for k in 0..n {
                gn[(o, k)] += dg * p1.g(j, k);
            }
        }
    }
    let np = fwd.0.n_theta();
    let (mut u_bar, mut p_bar) = (vec![0.0; n * n * l], vec![0.0; n * np * l]);
    if !fwd.0.reverse_from(&fwd.2, fl, n, &mut u_bar, &mut p_bar, &du_bar) {
        return None;
    }
    let u = DMatrix::from_fn(n, n, |o, k| u_bar[(o * n + k) * l]);
    let u = (u.clone() + u.transpose()) * 0.5;
    let oi = &pv.omega.inv;
    let h = DMatrix::from_fn(n, n, |a, b| 0.5 * (oi[a][b] + oi[b][a])) + &u;
    let theta = (0..n * np).map(|i| p_bar[i * l]).collect();
    Some(ExactRev { h, c: u - gn, theta, np })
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
/// `W` to `1e-13` of its largest entry (a zero pivot with a live column, which only an
/// indefinite `W` has): the step then declines as any failed kernel does.
pub(super) fn ldl(w: &DMatrix<f64>) -> Option<(DMatrix<f64>, Vec<f64>)> {
    let n = w.nrows();
    let scale = w.iter().fold(0.0f64, |a, v| a.max(v.abs()));
    let mut l = DMatrix::<f64>::identity(n, n);
    let mut d = vec![0.0; n];
    for j in 0..n {
        let dj = w[(j, j)] - (0..j).map(|k| l[(j, k)] * l[(j, k)] * d[k]).sum::<f64>();
        if !dj.is_finite() {
            return None;
        }
        // A zero pivot of a semidefinite `W` (its column below is zero too, which the residual
        // check confirms): weight zero, the direction left one-hot.
        if dj.abs() <= 1e-14 * scale {
            continue;
        }
        d[j] = dj;
        for i in j + 1..n {
            let v = w[(i, j)] - (0..j).map(|k| l[(i, k)] * l[(j, k)] * d[k]).sum::<f64>();
            l[(i, j)] = v / dj;
        }
    }
    let worst = (0..n)
        .flat_map(|a| (0..n).map(move |b| (a, b)))
        .map(|(a, b)| {
            let r: f64 = (0..n).map(|k| l[(a, k)] * d[k] * l[(b, k)]).sum();
            (r - w[(a, b)]).abs()
        })
        .fold(0.0f64, f64::max);
    (worst <= 1e-13 * scale && l.iter().all(|v| v.is_finite())).then_some((l, d))
}

/// The directional layout's directions for `W` under the plan's order `rank` (η `k` on
/// direction `rank[k]`, `kernel_jit::Plan::th_rank`): [`ldl`] of `W` with η permuted into that
/// order, its columns `v` back in η's coordinates and their weights `d`
/// (`W = Σ_r d_r·v_r·v_rᵀ`).
pub(super) struct Dirs {
    pub v: DMatrix<f64>,
    pub d: Vec<f64>,
    l: DMatrix<f64>,
    /// `order[i]` is the η ranked `i`.
    order: Vec<usize>,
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
        let v = DMatrix::from_fn(n, n, |k, r| l[(rank[k] as usize, r)]);
        Some(Dirs { v, d, l, order })
    }

    /// `β` with `Σ_r β_r·v_r = a`: an adjoint `a` of `G` in the directions' coordinates
    /// (`Σ_r β_r·v_rᵀG = aᵀG`).
    pub(super) fn coords(&self, a: &[f64]) -> Vec<f64> {
        let ap: Vec<f64> = self.order.iter().map(|&k| a[k]).collect();
        unit_lower_solve(&self.l, &ap)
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

/// A quadrature node's plan forward, kept for its one reverse.
type Fwd = (PlanArc, std::sync::Arc<kj_fwd::Fwd>);
/// Per node: its rows (the predictions, or an SDE's filter rows: predictions then variances)
/// and the plan forward that produced them.
type Node = (Vec<f64>, Fwd);

/// The quadrature (AGQ, Laplace) gradient of a subject through its plans; `None` where a
/// plan cannot be recorded.
///
/// Every node's forward is recorded once (a forward that fails declines the subject). The
/// gradient is formed over every node; only when it does not form is each node's term examined,
/// and it is re-run (over the same recorded forwards) only when that drops one: a diverged node
/// (see below) is left out as the objective leaves it out, while a subject with no diverged node
/// pays nothing for the check.
#[allow(clippy::too_many_arguments)]
pub(super) fn agq_planned(
    model: &CompiledModel, subject: &Subject,
    lay: Option<&crate::stats::stacked_layout::StackedLayout>, template: &ModelParameters,
    params: &ModelParameters, x: &[f64], eta: &[f64], ctx: &LikCtx, so: &StackedOmega,
    pv: &ParT<f64>, grid: &[(Vec<f64>, f64, Vec<f64>)], h_exact: Option<&DMatrix<f64>>,
    exact: bool, held: bool, ng: Option<&AgqNg>, mut eta_dx: Option<&mut ModeOut>,
    mode_fwd: Option<&(PlanArc, Vec<f64>, kj_fwd::Fwd)>,
    var_fwd: Option<&(PlanArc, Vec<f64>, kj_fwd::Fwd)>, p1: &PredLanes<&[f64]>,
    rev: Option<&ExactRev>,
) -> Option<Vec<f64>> {
    let theta = &params.theta;
    let n_obs = subject.observations.len();
    let sigma = params.sigma.values.as_slice();
    // The node predictions, values only, each forward kept for its one reverse: a node's
    // reverse returns `Gᵀ·adjoint` — all `b` needs — and the node's θ adjoint with it, so
    // `G` itself is never formed.
    let mut nodes: Vec<Node> = Vec::with_capacity(grid.len());
    let mode_plan = mode_fwd.map(|m| &m.0);
    for (_, _, b) in grid {
        if n_obs == 0 {
            break;
        }
        // An SDE subject's node rows are its filter's (predictions, then variances), one
        // plan over θ then σ (#1285).
        let rec = || -> Option<Node> {
            let (plan, du, f) = if var_fwd.is_some() {
                plan_forward_in(model, subject, lay, theta, Some(sigma), &b[..], Layout::F64)?
            } else {
                plan_forward_f64(mode_plan, model, subject, lay, theta, &b[..])?
            };
            Some((du, (plan, std::sync::Arc::new(f))))
        };
        nodes.push(rec()?);
    }
    let kept: Vec<usize> = (0..grid.len()).collect();
    let mut run = |keep: &[usize]| {
        agq_planned_over(
            model,
            subject,
            lay,
            template,
            params,
            x,
            eta,
            ctx,
            so,
            pv,
            grid,
            &nodes,
            keep,
            h_exact,
            exact,
            held,
            ng,
            eta_dx.as_deref_mut(),
            mode_fwd,
            var_fwd,
            p1,
            rev,
        )
        .filter(|g| g.iter().all(|v| v.is_finite()))
    };
    if let Some(g) = run(&kept) {
        return Some(g);
    }
    // The nodes the objective itself drops. A diverged node scores `individual_nll`'s `1e20`
    // sentinel (`agq::agq_terms`), a log-term of ~-1e20 that `logsumexp` takes to exactly
    // zero weight; its derivative is then `0 * d(huge or non-finite)`, which the reverse
    // turns into a NaN and declines the whole subject (a `[covariate_nn]` DCM under 3-node
    // AGQ, #3004). So a node whose total term (the Gaussian `l` plus the non-Gaussian endpoint
    // term `q`, the sum the value path scores) is non-finite or the sentinel is left out of the
    // kernel, as it is out of the sum: the value and every gradient component are unchanged by
    // it. A finite node whose weight merely underflows stays: its derivative is `0 * finite`.
    // Only a node with a recorded forward can fail the reverse this way (the endpoint term enters
    // as numbers, so an unusable `q` alone never does: no reverse runs through it), which is why
    // a subject with no prediction rows keeps every node.
    let live: Vec<usize> = kept
        .iter()
        .copied()
        .filter(|&j| {
            let Some((du, _)) = nodes.get(j) else {
                return true;
            };
            inner_l(ctx, du, &grid[j].2, pv, None).is_some_and(|l| {
                crate::stats::likelihood::is_usable_subject_nll(
                    l + ng.map_or(0.0, |ng| ng.nodes[j].0),
                )
            })
        })
        .collect();
    if live.len() < kept.len() && !live.is_empty() {
        run(&live)
    } else {
        None
    }
}

/// [`agq_planned`] over the nodes `keep` names (indices into `grid`; `nodes` holds their recorded
/// forwards, none when the subject has no prediction rows).
#[allow(clippy::too_many_arguments)]
fn agq_planned_over(
    model: &CompiledModel, subject: &Subject,
    lay: Option<&crate::stats::stacked_layout::StackedLayout>, template: &ModelParameters,
    params: &ModelParameters, x: &[f64], eta: &[f64], ctx: &LikCtx, so: &StackedOmega,
    pv: &ParT<f64>, grid: &[(Vec<f64>, f64, Vec<f64>)], nodes: &[Node], keep: &[usize],
    h_exact: Option<&DMatrix<f64>>, exact: bool, held: bool, ng: Option<&AgqNg>,
    mut eta_dx: Option<&mut ModeOut>, mode_fwd: Option<&(PlanArc, Vec<f64>, kj_fwd::Fwd)>,
    var_fwd: Option<&(PlanArc, Vec<f64>, kj_fwd::Fwd)>, p1: &PredLanes<&[f64]>,
    rev: Option<&ExactRev>,
) -> Option<Vec<f64>> {
    let contracted = rev.is_some();
    let c_hess = rev.map(|r| &r.c);
    let theta = &params.theta;
    let n_bsv = model.n_eta;
    let n = eta.len();
    // The full second-order layout, formed only where `Q` is (the exact anchor, not contracted).
    let full = terms::layout2(n);
    // A reverse that seeds no `Q` lane runs at the first-order layout, the kept forward's
    // leading lanes.
    let first = terms::layout1(n);
    // An SDE subject's rows are its filter's (the kernel's rows `0..2n`, #1285): one plan
    // over θ then σ, at η̂ and at every node, in place of the predictions'.
    let sde = var_fwd.is_some();
    let sigma = params.sigma.values.as_slice();
    let n_rows = p1.rows();
    let n_th = theta.len();
    let n_cols = n_th + if sde { sigma.len() } else { 0 };
    let nodes: Vec<&Node> = keep.iter().filter_map(|&j| nodes.get(j)).collect();
    let kept_grid;
    let grid: &[(Vec<f64>, f64, Vec<f64>)] = if keep.len() == grid.len() {
        grid
    } else {
        kept_grid = keep.iter().map(|&j| grid[j].clone()).collect::<Vec<_>>();
        &kept_grid
    };
    let ng_nodes: Vec<&(f64, Vec<f64>)> =
        ng.map(|ng| keep.iter().map(|&j| &ng.nodes[j]).collect()).unwrap_or_default();

    // ---- the objective and ∇_η l from the kernel plan --------------------------------
    // Every input that moves between calls is a leaf: the predictions and their jets at η̂
    // (`Q` too, which only the exact anchor reads), η̂, the parameters, the non-Gaussian
    // term's jets and its node values, and per node its grid point, weight, location and
    // predictions.
    use kernel::Leaf;
    let mut inp = kernel::Inputs::default();
    let fr: Vec<Leaf> = (0..n_rows).map(|j| inp.leaf(p1.v(j))).collect();
    let gr: Vec<Vec<Leaf>> =
        (0..n_rows).map(|j| (0..n).map(|k| inp.leaf(p1.g(j, k))).collect()).collect();
    let qr: Vec<Vec<Leaf>> = (0..n_rows)
        .map(|j| {
            (0..n * (n + 1) / 2)
                .map(|t| if exact && !contracted { inp.leaf(p1.q(j, t)) } else { Leaf::c(0.0) })
                .collect()
        })
        .collect();
    // The contracted route's `C = Σ_j w_j Q_j` (packed) and the
    // row weights' `κ_j = ⟨W, Q_j⟩`, a leaf each so the kernel's reverse gives `W` and, at the
    // true `κ`, the adjoint of `B = Σ_j ½ℓ_j′κ_j`.
    let c_leaves: Vec<Leaf> = if let Some(c) = c_hess {
        (0..n)
            .flat_map(|a| (0..=a).map(move |b| (a, b)))
            .map(|(a, b)| inp.leaf(c[(a, b)]))
            .collect()
    } else {
        Vec::new()
    };
    let er: Vec<Leaf> = eta.iter().map(|&v| inp.leaf(v)).collect();
    let (pr, om) = param_leaves(pv, so, &mut inp);
    let ng_r = ng.map(|ng| ng_leaves(n, &ng.jets, &mut inp));
    let node_qr: Vec<Leaf> =
        ng.map(|_| ng_nodes.iter().map(|(q, _)| inp.leaf(*q)).collect()).unwrap_or_default();
    let node_gq: Vec<Vec<Leaf>> = ng
        .map(|_| {
            ng_nodes
                .iter()
                .map(|(_, gq)| gq.iter().take(n_bsv).map(|&v| inp.leaf(v)).collect())
                .collect()
        })
        .unwrap_or_default();
    #[allow(clippy::type_complexity)]
    let grid_l: Vec<(Vec<Leaf>, Leaf, Vec<Leaf>)> = grid
        .iter()
        .map(|(z, c, b0)| {
            (
                z.iter().map(|&v| inp.leaf(v)).collect(),
                inp.leaf(*c),
                b0.iter().map(|&v| inp.leaf(v)).collect(),
            )
        })
        .collect();
    let node_f: Vec<Vec<Leaf>> =
        nodes.iter().map(|(fv, _)| fv.iter().map(|&v| inp.leaf(v)).collect()).collect();
    let n_nodes_b = nodes.len();
    let n_out = 1 + n + n_nodes_b * n;
    let variant = kernel::variant_of(&(
        4u8,
        exact,
        contracted,
        grid.len(),
        n_nodes_b,
        ng.map(|n| n.jets.g.len()),
        &so.placed.iter().map(|p| &p.1).collect::<Vec<_>>(),
    ));
    type T = kj_tr::Tr;
    let kr = kernel::kernel_run(model, subject, variant, Layout::F64, &inp.vals, n_out, &|lv| {
        use crate::sens::num::PkNum;
        let t = |l: Leaf| l.tr(lv);
        let c = T::from_f64;
        let one = c(1.0);
        let fr: Vec<T> = fr.iter().map(|&l| t(l)).collect();
        let gr: Vec<Vec<T>> = gr.iter().map(|r| r.iter().map(|&l| t(l)).collect()).collect();
        let qr: Vec<Vec<T>> = qr.iter().map(|r| r.iter().map(|&l| t(l)).collect()).collect();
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
        let mut bs: Vec<T> = Vec::with_capacity(n_nodes_b * n);
        let a = if grid_l.is_empty() {
            inner_l(ctx, &fr, &er, &pr, None)? + ng_q + half_logdet
        } else {
            let mut terms: Vec<T> = Vec::with_capacity(grid_l.len());
            for (j, (z, cw, b0)) in grid_l.iter().enumerate() {
                // b = η̂ + √2·L⁻ᵀz.
                let mut step = vec![c(0.0); n];
                for i in (0..n).rev() {
                    let mut acc = t(z[i]);
                    for jj in (i + 1)..n {
                        acc = acc - lh[jj][i] * step[jj];
                    }
                    step[i] = acc / lh[i][i];
                }
                let b: Vec<T> =
                    (0..n).map(|k| er[k] + c(std::f64::consts::SQRT_2) * step[k]).collect();
                let fb: Vec<T> = match node_f.get(j) {
                    Some(f) => {
                        bs.extend(b.iter().copied());
                        f.iter().map(|&l| t(l)).collect()
                    }
                    None => Vec::new(),
                };
                let qb = match ng {
                    Some(_) => {
                        let gq = &node_gq[j];
                        t(node_qr[j])
                            + wsum3(0.0, (0..n_bsv).map(|k| (t(gq[k]), b[k] - t(b0[k]), one)))
                    }
                    None => c(0.0),
                };
                terms.push(t(*cw) - (inner_l(ctx, &fb, &b, &pr, None)? + qb));
            }
            c(0.5 * n as f64 * std::f64::consts::PI.ln()) + half_logdet - log_sum_exp(&terms)
        };
        let mut lg = inner_grad(ctx, &fr, &gr, &er, &pr, None)?;
        if let Some(ngr) = ngr.as_ref() {
            for k in 0..n {
                lg[k] = lg[k] + ngr.g[k];
            }
        }
        let mut outs = vec![a];
        outs.extend(lg);
        outs.extend(bs);
        Some(outs)
    })?;
    // The adjoint rows of `A` and of each `∇_η l` component.
    let unit =
        |o: usize| -> Vec<f64> { (0..n_out).map(|c| if c == o { 1.0 } else { 0.0 }).collect() };
    let mut base = kr.reverse_values(&(0..=n).map(unit).collect::<Vec<_>>())?;
    // `A` through every node's predictions: `ā` of them, back through the node's plan to its
    // location (`Gᵀā`) and θ, and the locations' adjoints through the kernel to the leaves.
    let mut theta_nodes = vec![0.0; n_cols];
    if n_nodes_b > 0 {
        let mut seed = vec![0.0; n_out];
        for (j, (_, (plan, ff))) in nodes.iter().enumerate() {
            let du: Vec<f64> = node_f[j].iter().map(|&l| l.adj(&base[0])).collect();
            if du.iter().all(|&x| x == 0.0) {
                continue;
            }
            let (mut ub, mut pb) = (vec![0.0; n], vec![0.0; plan.n_theta()]);
            if !plan.reverse_from(ff, Layout::F64, 1, &mut ub, &mut pb, &du) {
                return None;
            }
            seed[1 + n + j * n..1 + n + (j + 1) * n].copy_from_slice(&ub[..n]);
            for (t, d) in theta_nodes.iter_mut().zip(&pb) {
                *t += d;
            }
        }
        if seed.iter().any(|&x| x != 0.0) {
            let corr = kr.reverse_one(&seed)?;
            for (a, c) in base[0].iter_mut().zip(corr.iter()) {
                *a += c;
            }
        }
    }
    // The contracted route's second-order step (module docs, steps 4-5): `W` from the adjoints of
    // `C`, its `L·D·Lᵀ`, the directional forward's `κ`, and `B`'s adjoint folded into `A`'s.
    let th = if contracted {
        let (plan, _, _) = mode_fwd?;
        let adj: Vec<f64> = c_leaves.iter().map(|&l| l.adj(&base[0])).collect();
        let w = packed_adjoint_matrix(&adj, n);
        let dirs = Dirs::new(&w, plan.th_rank())?;
        let sv = dirs.d.clone();
        let vm = &dirs.v;
        let layout = Layout { n: n as u16, m: n as u16, th: true, wide: false, tan: 0 };
        let l = layout.lanes();
        let mut u = kj_fwd::Buf::new(n * l);
        for k in 0..n {
            u[k * l] = eta[k];
            for r in 0..n {
                u[k * l + 1 + r] = vm[(k, r)];
            }
        }
        let mut pp = kj_fwd::Buf::new(plan.n_theta() * l);
        for (j, &t) in theta.iter().enumerate() {
            pp[j * l] = t;
        }
        let (_, du, fwd) = serve_forward(plan, layout, &u, &pp, n_rows)?;
        let kappa: Vec<f64> =
            (0..n_rows).map(|j| (0..n).map(|r| sv[r] * du[j * l + 1 + n + r]).sum()).collect();
        // `B = Σ_j w_j·κ_j`'s adjoint, `w_j = ½ℓ_j′`: the one place `ℓ′` (so `f` and σ) meets `Q`
        // once `C` is a leaf. A kernel of the weights alone over the same inputs, its reverse
        // seeded with `κ`: a few rows' work, where the main kernel's reverse runs every node.
        let kernel_w = kernel::kernel_run(
            model,
            subject,
            kernel::variant_of(&(
                8u8,
                n_rows,
                n,
                &so.placed.iter().map(|p| &p.1).collect::<Vec<_>>(),
            )),
            Layout::F64,
            &inp.vals,
            n_rows,
            &|lv| {
                let fr: Vec<T> = fr.iter().map(|&l| l.tr(lv)).collect();
                let pr = param_tr(model, subject, &pr, lv)?;
                crate::sens::focei_kernel::q_weights(ctx, &fr, &pr)
            },
        )?;
        let hw: Vec<f64> = (0..n_rows).map(|j| kernel_w.value(j)).collect();
        let bb = kernel_w.reverse_one(&kappa)?;
        for (a, c) in base[0].iter_mut().zip(bb.iter()) {
            *a += c;
        }
        Some((layout, fwd, sv, dirs, hw, plan))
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
                du[j * lf + 1 + k] = comb(gr[j][k]);
            }
            if lf > 1 + n {
                for t in 0..qr[j].len() {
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
    // ran the mode forward first order, so one first-order reverse carries `A` and the `n`
    // components of `∇_η l` (seeds `0..=n`): `A`'s η lanes, the exact inner Hessian's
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
        // and `½ℓ′·d_r` on the curvature lanes.
        Some((_, _, sv, dirs, hw, _)) => {
            for j in 0..n_rows {
                du_bar[j * lf] = ba(0, fr[j]);
                let a: Vec<f64> = (0..n).map(|k| ba(0, gr[j][k])).collect();
                for (r, b) in dirs.coords(&a).into_iter().enumerate() {
                    du_bar[j * lf + 1 + r] = b;
                    du_bar[j * lf + 1 + n + r] = hw[j] * sv[r];
                }
            }
        }
        None => seed_preds(&a_seed, &mut du_bar, lf),
    }
    let combined = if exact {
        None
    } else {
        let w_out = n_rows * lf;
        let mut du = vec![0.0; (1 + n) * w_out];
        du[..w_out].copy_from_slice(&du_bar);
        for o in 0..n {
            let c: Vec<f64> = (0..=n).map(|i| if i == 1 + o { 1.0 } else { 0.0 }).collect();
            seed_preds(&c, &mut du[(1 + o) * w_out..(2 + o) * w_out], lf);
        }
        Some(reverse_at_mode(1 + n, &du, first)?)
    };
    let (ub, pb) = match (&combined, &th) {
        (Some((u, p)), _) => (u[..n * lf].to_vec(), p[..n_cols].to_vec()),
        (None, Some((layout, fwd, _, _, _, plan))) => {
            let (mut u, mut p) = (vec![0.0; n * lf], vec![0.0; plan.n_theta() * lf]);
            if !plan.reverse_from(fwd, *layout, 1, &mut u, &mut p, &du_bar) {
                return None;
            }
            (u, (0..n_cols).map(|j| p[j * lf]).collect())
        }
        (None, None) => reverse_at_mode(1, &du_bar, r1)?,
    };
    let mut grad_eta: Vec<f64> = (0..n).map(|k| ba(0, er[k]) + ub[k * lf]).collect();
    if let (Some(ngr), Some(ng)) = (ng_r.as_ref(), ng) {
        let d = ng_eta_contraction(&ng.jets, ngr, |v| ba(0, v))?;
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
                        h[(a, b)] += ng.jets.h[a][b];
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
    let grad_l: Vec<f64> = (0..n).map(|k| kr.value(1 + k)).collect();
    let bvec = DVector::from_column_slice(&grad_eta);
    let mut at_mode = true;
    let w = match mode_solve(h_inner, &bvec, &grad_l, || {
        let mut g = inner_search_gradient(model, subject, lay, theta, eta, ctx, pv, None)?;
        if let Some(ng) = ng {
            for (gk, qk) in g.iter_mut().zip(&ng.jets.g) {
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
        for ((_, _, b), &q) in grid.iter().zip(&node_qr) {
            parts.push(NgSeed { eta: &b[..n_bsv], a_q: psi_of(q), a_g: &[], a_h: &[] });
        }
        for (t, d) in theta_adj.iter_mut().zip(ng_theta_adjoint(model, subject, theta, &parts)?) {
            *t += d;
        }
    }
    let out =
        packed_gradient(model, template, params, x.len(), &theta_adj, &psi_of, &pr, &om, so, pv);
    if let Some(o) = eta_dx {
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
    use super::{ldl, unit_lower_solve};
    use nalgebra::DMatrix;

    /// `A·Aᵀ` (positive definite) from a fixed non-symmetric `A`, scaled by `sign`.
    fn definite(n: usize, sign: f64) -> DMatrix<f64> {
        let a = DMatrix::from_fn(n, n, |i, j| {
            ((3 * i + 7 * j + 1) as f64).sin() + if i == j { 2.0 } else { 0.0 }
        });
        (&a * a.transpose()) * sign
    }

    /// `L·D·Lᵀ` reproduces a definite `W` of either sign to round-off, `L` is unit lower-triangular
    /// (the directional layout's fold reads exactly that: `kernel_jit::lower_spec`), and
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
