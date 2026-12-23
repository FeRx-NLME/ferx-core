//! A subject's FOCE/FOCEI objective `F` and inner gradient `∇_η l` with their adjoints at every
//! input: the rows recorded, the matrix algebra in closed form.
//!
//! `F` reads the predictions' η-sensitivities `G` only through a matrix: FOCEI's
//! `H̃ = B + Σ_j α_j·G_jG_jᵀ`, FOCE's `I + S` with `S = LᵀGᵀD⁻¹GL`. Recorded entry by entry, that
//! is `O(n_obs·N²) + O(N³)` instructions to record, compile and reverse for `N` random effects.
//! Its derivative is known, though:
//!
//! ```text
//! ∂(½·log|H̃|)/∂H̃ = ½·H̃⁻¹  ⇒  α_j: ½·G_jᵀH̃⁻¹G_j,  G_j: α_j·H̃⁻¹G_j,  B: ½·H̃⁻¹
//! ```
//!
//! So the plan ([`kernel::kernel_run`]) holds only the scalars the rows, the prior and a
//! non-Gaussian term give (`α`, `B`, …: [`RowParts`], [`MarginalRows`]), the matrix step runs
//! once natively, and its derivatives seed the plan's reverse. `(∇_η l)_o = q_o + Σ_j s_j·G_jo`
//! needs no matrix at all: `s` and `q` are the plan's outputs, `G_jo` their seeds.
//!
//! A residual covariance that couples rows is recorded whole ([`objective`]): its rows are not
//! scalar functions of their own predictions. So is a model without random effects, which has no
//! matrix.
use super::*;
use crate::parser::model_parser::rhs_regcode::kernel_jit::Tr;
use crate::sens::focei_kernel::{
    foce_rows, focei_row_parts, frozen_grad_parts, GradParts, MarginalRows, NonGauss, RowParts,
};
use kernel::Leaf;

/// The objective's inputs at one point.
pub(super) struct ObjectiveAt<'a> {
    pub ctx: &'a LikCtx<'a>,
    pub so: &'a StackedOmega,
    pub pv: &'a ParT<f64>,
    pub interaction: bool,
    /// The prediction rows (an SDE subject's variance rows after them) and their `G`.
    pub f: &'a [f64],
    pub g: &'a dyn Fn(usize, usize) -> f64,
    pub eta: &'a [f64],
    /// FOCE's population prediction, where the variance reads it.
    pub fpop: Option<&'a [f64]>,
    pub ng: Option<&'a NgJets>,
}

/// `F`, `∇_η l` and their adjoints. A lane is `0` (`F`) or `1 + o` (`(∇_η l)_o`).
pub(super) struct ObjectiveRun {
    pub value: f64,
    pub grad_l: Vec<f64>,
    pub f: Vec<Leaf>,
    pub fpop: Option<Vec<Leaf>>,
    pub eta: Vec<Leaf>,
    pub pr: ParT<Leaf>,
    pub om: Vec<Leaf>,
    pub ng: Option<NonGauss<Leaf>>,
    /// Per lane, the adjoint of every leaf above.
    pub base: Vec<Vec<f64>>,
    /// `∂F/∂G_jk`, row after row.
    pub g_bar: Vec<f64>,
    /// `∂(∇_η l)_o/∂G_jk = s_j` at `k = o`, else zero.
    pub s: Vec<f64>,
}

/// The lower-triangle entries of `H̃` that `B` can fill: pairs of random effects one Ω block, one
/// density group or the non-Gaussian term joins.
fn base_entries(at: &ObjectiveAt<'_>) -> Vec<(usize, usize)> {
    let n = at.eta.len();
    let mut root: Vec<usize> = (0..n).collect();
    let mut join = |a: usize, b: usize| {
        let (ra, rb) = (root[a], root[b]);
        root.iter_mut().filter(|r| **r == rb).for_each(|r| *r = ra);
    };
    for &(i, j) in at.so.placed.iter().flat_map(|p| &p.1) {
        join(i, j);
    }
    for d in at.ctx.densities.iter() {
        d.etas.windows(2).for_each(|w| join(w[0], w[1]));
    }
    (1..at.ng.map_or(0, |j| j.g.len())).for_each(|k| join(0, k));
    (0..n).flat_map(|a| (0..=a).map(move |b| (a, b))).filter(|&(a, b)| root[a] == root[b]).collect()
}

/// The matrix step: its value, its derivatives at the plan's outputs that feed it (in their
/// order) and at `G`.
struct MatrixStep {
    value: f64,
    seeds: Vec<f64>,
    g_bar: Vec<f64>,
}

fn dot(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}

/// `½·log|H̃|` from the outputs `[α, β, B's entries]` ([`RowParts`]).
fn conditional_step(
    x: &[f64], g: &[f64], n: usize, n_obs: usize, rr: Option<usize>, entries: &[(usize, usize)],
) -> Option<MatrixStep> {
    let n_beta = x.len() - n_obs - entries.len();
    let (alpha, rest) = x.split_at(n_obs);
    let (beta, base) = rest.split_at(n_beta);
    let mut h = DMatrix::<f64>::zeros(n, n);
    for (&(a, b), &v) in entries.iter().zip(base) {
        h[(a, b)] = v;
    }
    let row = |j: usize| &g[j * n..(j + 1) * n];
    // The lower triangle, column by column (`DMatrix` is column-major).
    for (j, &al) in alpha.iter().enumerate().filter(|(_, &al)| al != 0.0) {
        for (b, &gb) in row(j).iter().enumerate().filter(|(_, &gb)| gb != 0.0) {
            let w = al * gb;
            let col = &mut h.as_mut_slice()[b * n..(b + 1) * n];
            col[b..].iter_mut().zip(&row(j)[b..]).for_each(|(c, &ga)| *c += w * ga);
        }
    }
    if let Some(r) = rr {
        for (j, &be) in beta.iter().enumerate() {
            for (k, &gk) in row(j).iter().enumerate() {
                h[(r.max(k), r.min(k))] += be * gk * if k == r { 2.0 } else { 1.0 };
            }
        }
    }
    let chol = h.cholesky()?;
    let value = (0..n).map(|k| chol.l_dirty()[(k, k)].ln()).sum::<f64>();
    let inv = chol.inverse();
    let col = |k: usize| &inv.as_slice()[k * n..(k + 1) * n];
    let mut seeds = Vec::with_capacity(x.len());
    let mut g_bar = vec![0.0; g.len()];
    let mut beta_bar = Vec::with_capacity(n_beta);
    for j in 0..n_obs {
        let p: Vec<f64> = (0..n).map(|k| dot(col(k), row(j))).collect();
        seeds.push(0.5 * dot(&p, row(j)));
        let bar = &mut g_bar[j * n..(j + 1) * n];
        bar.iter_mut().zip(&p).for_each(|(b, &pk)| *b = alpha[j] * pk);
        if let (Some(r), Some(&be)) = (rr, beta.get(j)) {
            beta_bar.push(p[r]);
            bar.iter_mut().zip(col(r)).for_each(|(b, &hk)| *b += be * hk);
        }
    }
    seeds.extend(beta_bar);
    seeds.extend(entries.iter().map(|&(a, b)| inv[(a, b)] * if a == b { 0.5 } else { 1.0 }));
    Some(MatrixStep { value, seeds, g_bar })
}

/// `½·(min_w ‖w‖² + ‖D^-½(res − lg·w)‖² + log|I + S|)` from the outputs `[R⁰_jj, res_j]` of the
/// quantified rows, `lg = GL` their rows; the derivative at `lg` in `g_bar`. The rows are rotated
/// into the triangular factor of `I + S` (#2988), so nothing large is subtracted at any `S`, and
/// the derivatives are those of the least-squares form: `w` is its minimiser, so it contributes
/// none of its own.
fn marginal_step(x: &[f64], lg: &[f64], n: usize) -> Option<MatrixStep> {
    let nq = x.len() / 2;
    let (rdiag, res) = x.split_at(nq);
    let row = |i: usize| &lg[i * n..(i + 1) * n];
    // Upper triangular `R` with `RᵀR = I + S`, and `z = Qᵀ·rhs`.
    let mut r = vec![0.0; n * n];
    (0..n).for_each(|k| r[k * n + k] = 1.0);
    let mut z = vec![0.0; n];
    let mut quad = 0.0;
    let mut v = vec![0.0; n];
    for i in 0..nq {
        let w = 1.0 / rdiag[i].sqrt();
        v.iter_mut().zip(row(i)).for_each(|(v, &x)| *v = x * w);
        let mut t = res[i] * w;
        for k in 0..n {
            if v[k] == 0.0 {
                continue;
            }
            let rk = &mut r[k * n..(k + 1) * n];
            let h = (rk[k] * rk[k] + v[k] * v[k]).sqrt();
            let (cs, sn) = (rk[k] / h, v[k] / h);
            rk[k] = h;
            for (a, b) in rk[k + 1..].iter_mut().zip(&mut v[k + 1..]) {
                (*a, *b) = (cs * *a + sn * *b, cs * *b - sn * *a);
            }
            (z[k], t) = (cs * z[k] + sn * t, cs * t - sn * z[k]);
        }
        quad += t * t;
    }
    let log_det: f64 = (0..n).map(|k| 2.0 * r[k * n + k].ln()).sum();
    let value = 0.5 * (quad + log_det);
    if !value.is_finite() {
        return None;
    }
    let back = |b: &mut [f64]| {
        for k in (0..n).rev() {
            let s = dot(&r[k * n + k + 1..(k + 1) * n], &b[k + 1..]);
            b[k] = (b[k] - s) / r[k * n + k];
        }
    };
    let mut w = z;
    back(&mut w);
    let (mut rd_bar, mut res_bar) = (Vec::with_capacity(nq), Vec::with_capacity(nq));
    let mut g_bar = vec![0.0; nq * n];
    for i in 0..nq {
        // `h = (I + S)⁻¹·lg_i`.
        let mut h = row(i).to_vec();
        for k in 0..n {
            h[k] /= r[k * n + k];
            let hk = h[k];
            h[k + 1..]
                .iter_mut()
                .zip(&r[k * n + k + 1..(k + 1) * n])
                .for_each(|(b, a)| *b -= hk * a);
        }
        back(&mut h);
        let iv = 1.0 / rdiag[i];
        let e = res[i] - dot(row(i), &w);
        rd_bar.push(-0.5 * iv * iv * (e * e + dot(row(i), &h)));
        res_bar.push(iv * e);
        for (k, b) in g_bar[i * n..(i + 1) * n].iter_mut().enumerate() {
            *b = iv * (h[k] - e * w[k]);
        }
    }
    rd_bar.extend(res_bar);
    Some(MatrixStep { value, seeds: rd_bar, g_bar })
}

/// What FOCE's marginal reads of `G`: per row the linearised mean `f₀_j = f_j − G_j·η` and
/// `lg_j = LᵀG_j` (a FREM row's `G_j` its unit column).
struct Linearised {
    f0: Vec<f64>,
    lg: Vec<f64>,
    /// `L`'s nonzero entries `(r, c)`.
    l: Vec<(usize, usize)>,
}

impl Linearised {
    fn new(at: &ObjectiveAt<'_>, g: &[f64], n_obs: usize) -> Self {
        let n = at.eta.len();
        let chol = &at.pv.omega.chol;
        let l: Vec<(usize, usize)> = (0..n)
            .flat_map(|r| (0..=r).map(move |c| (r, c)))
            .filter(|&(r, c)| chol[r][c] != 0.0)
            .collect();
        let mut lg = vec![0.0; n_obs * n];
        for (j, out) in lg.chunks_exact_mut(n.max(1)).enumerate() {
            l.iter().for_each(|&(r, c)| out[c] += chol[r][c] * g[j * n + r]);
        }
        let f0 = (0..n_obs).map(|j| at.f[j] - dot(&g[j * n..(j + 1) * n], at.eta)).collect();
        Linearised { f0, lg, l }
    }
}

/// Runs the objective's plan at `at` and reverses it: `F` alone, and with `grad_l` every
/// `(∇_η l)_o` too. `kind` keeps the callers' plans apart. `None` outside the objective's domain
/// (a variance or `H̃` that is not positive definite).
pub(super) fn objective_run(
    kind: u8, model: &CompiledModel, subject: &Subject, at: &ObjectiveAt<'_>, grad_l: bool,
) -> Option<ObjectiveRun> {
    let (n, n_rows, n_obs) = (at.eta.len(), at.f.len(), subject.observations.len());
    let ctx = at.ctx;
    let grad_l = grad_l && n > 0;
    let mut inp = kernel::Inputs::default();
    let f: Vec<Leaf> = at.f.iter().map(|&v| inp.leaf(v)).collect();
    let fpop: Option<Vec<Leaf>> = at.fpop.map(|v| v.iter().map(|&x| inp.leaf(x)).collect());
    let eta: Vec<Leaf> = at.eta.iter().map(|&v| inp.leaf(v)).collect();
    let (pr, om) = param_leaves(at.pv, at.so, &mut inp);
    // The non-Gaussian term's value, η-gradient and (symmetric, one input per k ≥ l) η-Hessian
    // as inputs; their θ-derivatives are contracted with the adjoints by the caller.
    let ng = at.ng.map(|j| ng_leaves(n, j, &mut inp));
    let mut run = ObjectiveRun {
        value: 0.0,
        grad_l: Vec::new(),
        f,
        fpop,
        eta,
        pr,
        om,
        ng,
        base: Vec::new(),
        g_bar: Vec::new(),
        s: Vec::new(),
    };
    #[cfg(any(test, feature = "test-support"))]
    let whole = WHOLE_KERNEL.with(|c| c.get());
    #[cfg(not(any(test, feature = "test-support")))]
    let whole = false;
    // FOCE integrates η out of the linearised model; beside a non-Gaussian term or a density
    // production scores the conditional form under either interaction setting.
    let marginal = !at.interaction && at.ng.is_none() && ctx.densities.is_empty();
    // The marginal keeps a coupling covariance also beside censored rows. Without random effects
    // there is no matrix step to take out.
    if whole || n == 0 || ctx.dense() || (marginal && ctx.cov.is_dense()) {
        return recorded_whole(kind, model, subject, at, grad_l, inp, run);
    }
    let mut g = vec![0.0; n_rows * n];
    for (j, row) in g.chunks_exact_mut(n.max(1)).enumerate() {
        match ctx.frem_row(j).filter(|_| j < n_obs) {
            // A FREM row's `G` enters neither form: its unit column does, FOCE's here.
            Some((_, e, _)) => row[e] = 1.0,
            None => row.iter_mut().enumerate().for_each(|(k, x)| *x = (at.g)(j, k)),
        }
    }
    let lin = marginal.then(|| Linearised::new(at, &g, n_obs));
    let lin_leaves = lin.as_ref().map(|l| {
        let f0: Vec<Leaf> = l.f0.iter().map(|&v| inp.leaf(v)).collect();
        let var: Vec<Leaf> = (0..n_obs)
            .map(|j| {
                let lg = &l.lg[j * n..(j + 1) * n];
                if ctx.marginal_censored(j) {
                    inp.leaf(dot(lg, lg))
                } else {
                    Leaf::c(0.0)
                }
            })
            .collect();
        (f0, var)
    });
    let entries = if marginal { Vec::new() } else { base_entries(at) };
    let quant: Vec<usize> = (0..n_obs).filter(|&j| !ctx.marginal_censored(j)).collect();
    let n_beta = if at.interaction && model.residual_error_eta.is_some() { n_obs } else { 0 };
    // The outputs: `F`'s scalar part, the matrix step's inputs, then `s` and `q`.
    let n_step = if marginal { 2 * quant.len() } else { n_obs + n_beta + entries.len() };
    let n_out = 1 + n_step + if grad_l { n_rows + n } else { 0 };
    let variant = kernel::variant_of(&(
        kind,
        at.interaction,
        n,
        run.fpop.is_some(),
        at.ng.map(|j| j.g.len()),
        &at.so.placed.iter().map(|p| &p.1).collect::<Vec<_>>(),
        grad_l,
    ));
    let f64l = crate::sens::num::vm::Layout::F64;
    let kr = kernel::kernel_run(model, subject, variant, f64l, &inp.vals, n_out, &|lv| {
        let trs = |v: &[Leaf]| -> Vec<Tr> { v.iter().map(|l| l.tr(lv)).collect() };
        let (f, e) = (trs(&run.f), trs(&run.eta));
        let p0 = run.fpop.as_deref().map(trs);
        let p = param_tr(model, subject, &run.pr, lv)?;
        let ng = run.ng.as_ref().map(|j| ng_tr(j, lv));
        let mut out = Vec::with_capacity(n_out);
        let conditional = match &lin_leaves {
            Some((f0, var)) => {
                let (f0, var) = (trs(f0), trs(var));
                let MarginalRows { half_logs, rdiag, res, .. } =
                    foce_rows(ctx, &f, &f0, &|j| var[j], p0.as_deref(), None, &e, &p)?;
                out.push(half_logs);
                out.extend(rdiag.into_iter().chain(res));
                None
            }
            None => {
                let RowParts { f0, base, alpha, beta, grad } =
                    focei_row_parts(ctx, &f, &e, &p, ng.as_ref(), at.interaction)?;
                // An entry outside `entries` would be lost: there is none.
                let listed = |a, b| entries.binary_search(&(a, b)).is_ok();
                let lost =
                    (0..n).any(|a| (0..=a).any(|b| base[a][b].recorded() != 0.0 && !listed(a, b)));
                debug_assert!(!lost, "`base_entries` misses an entry of `B`");
                if lost {
                    return None;
                }
                out.push(f0);
                out.extend(alpha.into_iter().chain(beta));
                out.extend(entries.iter().map(|&(a, b)| base[a][b]));
                Some(grad)
            }
        };
        if grad_l {
            let GradParts { s, q } = match (&p0, conditional) {
                // FOCE's EBE is the frozen-variance objective's stationary point (#1722).
                (Some(fz), _) => {
                    let mut gp = frozen_grad_parts(ctx, &f, &e, &p, fz)?;
                    if let Some(j) = &ng {
                        gp.q.iter_mut().zip(&j.g).for_each(|(q, &x)| *q = *q + x);
                    }
                    gp
                }
                (None, Some(grad)) => grad,
                (None, None) => focei_row_parts(ctx, &f, &e, &p, None, true)?.grad,
            };
            out.extend(s.into_iter().chain(q));
        }
        Some(out)
    })?;
    #[cfg(any(test, feature = "test-support"))]
    PLAN_INSTRUCTIONS.with(|c| c.set(kr.plan().n_insts()));
    let vals: Vec<f64> = (1..=n_step).map(|o| kr.value(o)).collect();
    let step = match &lin {
        Some(l) => {
            let rows: Vec<f64> =
                quant.iter().flat_map(|&j| l.lg[j * n..(j + 1) * n].iter().copied()).collect();
            marginal_step(&vals, &rows, n)?
        }
        None => conditional_step(&vals, &g, n, n_obs, model.residual_error_eta, &entries)?,
    };
    run.value = kr.value(0) + step.value;
    let keep: Vec<usize> = (0..=n_step).collect();
    let seed: Vec<f64> = std::iter::once(1.0).chain(step.seeds).collect();
    // With no other outputs the plan is its own cut.
    run.base =
        if grad_l { kr.reverse_values_of(&keep, &[seed])? } else { kr.reverse_values(&[seed])? };
    run.g_bar = step.g_bar;
    run.g_bar.resize(n_rows * n, 0.0);
    if let (Some(l), Some((f0, var))) = (&lin, &lin_leaves) {
        // Back through `f₀`, `G_jΩG_jᵀ` and `lg` to `f`, `η`, `G` and `L`.
        let bar = &mut run.base[0];
        let mut lg_bar = vec![0.0; n_obs * n];
        for (i, &j) in quant.iter().enumerate() {
            lg_bar[j * n..(j + 1) * n].copy_from_slice(&run.g_bar[i * n..(i + 1) * n]);
        }
        run.g_bar.fill(0.0);
        let chol = &at.pv.omega.chol;
        let mut l_bar = vec![0.0; n * n];
        for j in 0..n_obs {
            let (gj, lb) = (&g[j * n..(j + 1) * n], &mut lg_bar[j * n..(j + 1) * n]);
            let v = var[j].adj(bar);
            lb.iter_mut().zip(&l.lg[j * n..(j + 1) * n]).for_each(|(b, x)| *b += 2.0 * v * x);
            let gb = &mut run.g_bar[j * n..(j + 1) * n];
            for &(r, c) in &l.l {
                gb[r] += chol[r][c] * lb[c];
                l_bar[r * n + c] += gj[r] * lb[c];
            }
            let fb = f0[j].adj(bar);
            for k in 0..n {
                gb[k] -= fb * at.eta[k];
                add_adj(bar, run.eta[k], -fb * gj[k]);
            }
            add_adj(bar, run.f[j], fb);
            if ctx.frem_row(j).is_some() {
                gb.fill(0.0);
            }
        }
        // `L`'s zeros too: an entry at zero still has a derivative.
        for ((_, at_l, _), &leaf) in at.so.placed.iter().zip(&run.om) {
            for &(r, c) in at_l {
                let d = if chol[r][c] != 0.0 {
                    l_bar[r * n + c]
                } else {
                    (0..n_obs).map(|j| g[j * n + r] * lg_bar[j * n + c]).sum()
                };
                add_adj(bar, leaf, d);
            }
        }
    }
    if grad_l {
        let first = 1 + n_step;
        run.s = (0..n_rows).map(|j| kr.value(first + j)).collect();
        let q = |o: usize| kr.value(first + n_rows + o);
        // A FREM row's `s` is zero, so its unit column adds nothing.
        run.grad_l = (0..n)
            .map(|o| q(o) + (0..n_rows).map(|j| run.s[j] * g[j * n + o]).sum::<f64>())
            .collect();
        let keep: Vec<usize> = (first..n_out).collect();
        let seeds: Vec<Vec<f64>> = (0..n)
            .map(|o| {
                let q = (0..n).map(|k| if k == o { 1.0 } else { 0.0 });
                (0..n_rows).map(|j| g[j * n + o]).chain(q).collect()
            })
            .collect();
        run.base.extend(kr.reverse_values_of(&keep, &seeds)?);
    }
    Some(run)
}

fn add_adj(bar: &mut [f64], leaf: Leaf, d: f64) {
    if let Some(i) = leaf.i {
        bar[i as usize] += d;
    }
}

/// [`objective_run`] with everything on the plan, `G` its inputs: a residual covariance that
/// couples rows, and the tests' oracle.
fn recorded_whole(
    kind: u8, model: &CompiledModel, subject: &Subject, at: &ObjectiveAt<'_>, grad_l: bool,
    mut inp: kernel::Inputs, mut run: ObjectiveRun,
) -> Option<ObjectiveRun> {
    let (n, n_rows) = (at.eta.len(), at.f.len());
    let gr: Vec<Vec<Leaf>> =
        (0..n_rows).map(|j| (0..n).map(|k| inp.leaf((at.g)(j, k))).collect()).collect();
    let n_out = 1 + if grad_l { n } else { 0 };
    let variant = kernel::variant_of(&(
        kind,
        "whole",
        at.interaction,
        n,
        run.fpop.is_some(),
        at.ng.map(|j| j.g.len()),
        &at.so.placed.iter().map(|p| &p.1).collect::<Vec<_>>(),
        grad_l,
    ));
    let f64l = crate::sens::num::vm::Layout::F64;
    let kr = kernel::kernel_run(model, subject, variant, f64l, &inp.vals, n_out, &|lv| {
        let trs = |v: &[Leaf]| -> Vec<Tr> { v.iter().map(|l| l.tr(lv)).collect() };
        let (f, e) = (trs(&run.f), trs(&run.eta));
        let g: Vec<Vec<Tr>> = gr.iter().map(|r| trs(r)).collect();
        let p0 = run.fpop.as_deref().map(trs);
        let p = param_tr(model, subject, &run.pr, lv)?;
        let (fv, lg) = match run.ng.as_ref() {
            Some(j) => {
                objective_ng(at.ctx, at.interaction, &f, &g, &e, p0.as_deref(), &ng_tr(j, lv), &p)?
            }
            None => objective(at.ctx, at.interaction, &f, &g, &e, p0.as_deref(), &p)?,
        };
        Some(std::iter::once(fv).chain(lg.into_iter().take(n_out - 1)).collect())
    })?;
    #[cfg(any(test, feature = "test-support"))]
    PLAN_INSTRUCTIONS.with(|c| c.set(kr.plan().n_insts()));
    run.value = kr.value(0);
    // A reverse runs its whole program for every seed, so `F` and `∇_η l` are each reversed on
    // their own cut of the plan.
    run.base = kr.reverse_values_of(&[0], &[vec![1.0]])?;
    if grad_l {
        let keep: Vec<usize> = (1..=n).collect();
        let unit = |o: usize| (0..n).map(|c| if c == o { 1.0 } else { 0.0 }).collect();
        run.base.extend(kr.reverse_values_of(&keep, &(0..n).map(unit).collect::<Vec<_>>())?);
        run.grad_l = (0..n).map(|o| kr.value(1 + o)).collect();
        run.s = gr.iter().map(|r| r[0].adj(&run.base[1])).collect();
        debug_assert!(
            gr.iter().zip(&run.s).all(|(r, &s)| (0..n).all(|o| (0..n).all(|k| {
                let a = r[k].adj(&run.base[1 + o]);
                if k == o {
                    (a - s).abs() <= 1e-9 * s.abs().max(a.abs())
                } else {
                    a == 0.0
                }
            }))),
            "`(∇_η l)_o` reads a row's `G` as `s·G_o`"
        );
    }
    run.g_bar = gr.iter().flatten().map(|l| l.adj(&run.base[0])).collect();
    Some(run)
}

#[cfg(any(test, feature = "test-support"))]
thread_local! {
    /// Test switch: record the objective whole, matrix algebra and all — the closed forms' oracle.
    pub static WHOLE_KERNEL: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
    /// The instructions of the last objective plan this thread ran.
    pub static PLAN_INSTRUCTIONS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}
