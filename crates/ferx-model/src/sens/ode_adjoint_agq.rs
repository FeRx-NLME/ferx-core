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
//!   contraction included, no eigen-directions), and its θ lanes are `∂A/∂θ` there.
//! - Reverse 2 seeds `−wᵀ∇_η l` and the mode-response rows, all fixed combinations of
//!   the `∇_η l` lanes.
//! - An endpoint-only subject (no prediction rows) has no node forwards: its terms alone.
use super::*;
use crate::sens::num::vm::Layout;
use crate::sens::num::{wsum3, PkNum};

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
                let r = (self.max - t).exp();
                self.s *= r;
                for v in [&mut self.prefix, &mut self.lh, &mut self.er, &mut self.theta] {
                    v.iter_mut().for_each(|x| *x *= r);
                }
            }
            self.max = t;
        }
        (t - self.max).exp()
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
    pv: &ParT<f64>, grid: &[(Vec<f64>, f64, Vec<f64>)], h_exact: Option<&DMatrix<f64>>,
    exact: bool, held: bool, ng: Option<&AgqNg>, mut eta_dx: Option<&mut ModeOut>,
    mode_fwd: Option<&(PlanArc, Vec<f64>, kj_fwd::Fwd)>,
    var_fwd: Option<&(PlanArc, Vec<f64>, kj_fwd::Fwd)>, p1: &PredLanes<&[f64]>,
) -> Option<Vec<f64>> {
    let theta = &params.theta;
    let n_bsv = model.n_eta;
    let n = eta.len();
    let n_obs = subject.observations.len();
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

    // ---- the part off the grid and ∇_η l from the kernel plan -------------------------
    // Every input that moves between calls is a leaf: the parameters (leaves `0..n_prefix`,
    // which every node's plan shares), the predictions and their jets at η̂ (`Q` too, which only
    // the exact anchor reads), η̂, and the non-Gaussian term's jets.
    use kernel::Leaf;
    let mut inp = kernel::Inputs::default();
    let (pr, om) = param_leaves(pv, so, &mut inp);
    let n_prefix = inp.vals.len();
    let fr: Vec<Leaf> = (0..n_rows).map(|j| inp.leaf(p1.v(j))).collect();
    let gr: Vec<Vec<Leaf>> =
        (0..n_rows).map(|j| (0..n).map(|k| inp.leaf(p1.g(j, k))).collect()).collect();
    let qr: Vec<Vec<Leaf>> = (0..n_rows)
        .map(|j| {
            (0..n * (n + 1) / 2)
                .map(|t| if exact { inp.leaf(p1.q(j, t)) } else { Leaf::c(0.0) })
                .collect()
        })
        .collect();
    let er: Vec<Leaf> = eta.iter().map(|&v| inp.leaf(v)).collect();
    let ng_r = ng.map(|ng| ng_leaves(n, &ng.jets, &mut inp));
    let n_l = n * (n + 1) / 2;
    let on_grid = !grid.is_empty();
    // Outputs: `A`'s part off the grid, `∇_η l`, and (with a grid) the anchor factor's lower
    // triangle, row by row, which the nodes' locations are built on.
    let n_out = 1 + n + if on_grid { n_l } else { 0 };
    let placed = so.placed.iter().map(|p| p.1.clone()).collect::<Vec<_>>();
    let variant = kernel::variant_of(&(5u8, exact, on_grid, ng.map(|n| n.jets.g.len()), &placed));
    type T = kj_tr::Tr;
    let kr = kernel::kernel_run(model, subject, variant, Layout::F64, &inp.vals, n_out, &|lv| {
        let t = |l: Leaf| l.tr(lv);
        let c = T::from_f64;
        let fr: Vec<T> = fr.iter().map(|&l| t(l)).collect();
        let gr: Vec<Vec<T>> = gr.iter().map(|r| r.iter().map(|&l| t(l)).collect()).collect();
        let qr: Vec<Vec<T>> = qr.iter().map(|r| r.iter().map(|&l| t(l)).collect()).collect();
        let er: Vec<T> = er.iter().map(|&l| t(l)).collect();
        let pr = param_tr(model, subject, &pr, lv)?;
        let ngr = ng_r.as_ref().map(|n| ng_tr(n, lv));
        let mut h_a: Vec<Vec<T>> = if exact {
            crate::sens::focei_kernel::exact_inner_hessian_kernel(ctx, &fr, &gr, &qr, &er, &pr)?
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
            c(0.5 * n as f64 * std::f64::consts::PI.ln()) + half_logdet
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
    let mut base = kr.reverse_values(&(0..=n).map(unit).collect::<Vec<_>>())?;

    // ---- the grid: every node's term and its reverse, one node at a time -----------------
    let mut theta_nodes = vec![0.0; n_cols];
    // Per node its softmax weight's numerator `t_j` (none: left out), `A`'s adjoint of `q_j` is
    // that node's weight.
    let mut node_t: Vec<Option<f64>> = vec![None; grid.len()];
    let mut objective = kr.value(0);
    if on_grid {
        let lh_vals: Vec<f64> = (1 + n..n_out).map(|o| kr.value(o)).collect();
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
        for (j, (z, cw, b0)) in grid.iter().enumerate() {
            let fwd = if n_obs == 0 {
                None
            } else {
                Some(node_forward(model, subject, lay, theta, sigma, sde, mode_plan, &b0[..])?)
            };
            // The node's location, a plan run on `[L, η̂, z]`.
            // The term the value path scores at this node, in plain arithmetic: whether the
            // node is one the objective drops (its predictions `NaN`, a variance out of range).
            let unusable = || {
                let du = fwd.as_ref().map_or(&[][..], |(du, ..)| &du[..]);
                !inner_l(ctx, du, &b0[..], pv, None).is_some_and(|l| {
                    crate::stats::likelihood::is_usable_subject_nll(
                        l + ng.map_or(0.0, |ng| ng.nodes[j].0),
                    )
                })
            };
            if fwd.as_ref().is_some_and(|(du, ..)| du.iter().any(|v| !v.is_finite())) {
                continue;
            }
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
            // The node's term over the leaves `[parameters, b, c, b₀, f, q, ∂q/∂b]`.
            let mut tin = kernel::Inputs { vals: inp.vals[..n_prefix].to_vec() };
            let b_l: Vec<Leaf> = b.iter().map(|&v| tin.leaf(v)).collect();
            let cw_l = tin.leaf(*cw);
            let b0_l: Vec<Leaf> = b0.iter().map(|&v| tin.leaf(v)).collect();
            let f_l: Vec<Leaf> =
                fwd.iter().flat_map(|(fv, ..)| fv.iter()).map(|&v| tin.leaf(v)).collect();
            let (q_l, gq_l): (Leaf, Vec<Leaf>) = match ng {
                Some(ng) => {
                    let (q, gq) = &ng.nodes[j];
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
        objective = kr.value(0) - (sum.max + sum.s.ln());
        let neg = |v: &f64| -v / sum.s;
        for (a, v) in base[0].iter_mut().zip(&sum.prefix) {
            *a += neg(v);
        }
        for (k, v) in sum.er.iter().enumerate() {
            if let Some(i) = er[k].i {
                base[0][i as usize] += neg(v);
            }
        }
        for (t, d) in theta_nodes.iter_mut().zip(&sum.theta) {
            *t += neg(d);
        }
        // The factor's adjoint, one more kernel reverse seeded on its outputs.
        let mut seed = vec![0.0; n_out];
        for (s, v) in seed[1 + n..].iter_mut().zip(&sum.lh) {
            *s = neg(v);
        }
        let corr = kr.reverse_one(&seed)?;
        for (a, c) in base[0].iter_mut().zip(corr.iter()) {
            *a += c;
        }
        // Each node's weight, which `A`'s adjoint of its `q_j` is.
        let lse = sum.max + sum.s.ln();
        for t in node_t.iter_mut().flatten() {
            *t = (*t - lse).exp();
        }
    }
    let node_w = node_t;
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
    let r1 = if exact { full } else { first };
    let lf = r1.lanes();
    let mut du_bar = vec![0.0; n_rows * lf];
    seed_preds(&a_seed, &mut du_bar, lf);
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
    let (ub, pb) = match &combined {
        Some((u, p)) => (u[..n * lf].to_vec(), p[..n_cols].to_vec()),
        None => reverse_at_mode(1, &du_bar, r1)?,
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
    let (l1, w_out) = (first.lanes(), n_rows * first.lanes());
    let mut du_bar = vec![0.0; seeds * w_out];
    for (s, c) in coefs.iter().enumerate() {
        seed_preds(c, &mut du_bar[s * w_out..(s + 1) * w_out], l1);
    }
    let pb2 = match &combined {
        // Linear in the seeds: each combination's theta adjoint is its mix of the unit seeds'.
        Some((_, pbc)) => {
            let mut out = vec![0.0; seeds * n_cols];
            for (s, c) in coefs.iter().enumerate() {
                for o in 0..n {
                    for j in 0..n_cols {
                        out[s * n_cols + j] += c[1 + o] * pbc[(1 + o) * n_cols + j];
                    }
                }
            }
            out
        }
        None => reverse_at_mode(seeds, &du_bar, first)?.1,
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
        for ((_, _, b), w) in grid.iter().zip(&node_w) {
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
