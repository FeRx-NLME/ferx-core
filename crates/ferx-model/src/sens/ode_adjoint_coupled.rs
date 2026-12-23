//! A residual covariance `R` that couples rows (a `block_sigma` pair across observations, a
//! `correlation` line): its likelihood terms and their adjoints in closed form.
//!
//! Observation `m` moves only row and column `m` of `R`: with `U`'s row `m` holding `∂R_mk/∂f_m`
//! (`½·∂R_mm/∂f_m` on the diagonal), `∂R/∂f_m = e_m·u_mᵀ + u_m·e_mᵀ`. With `P = R⁻¹`,
//! `W = U·P`, `K = U·P·Uᵀ`, the trace FOCEI's `H̃` needs for every pair of random effects is one
//! quadratic form in `G`:
//!
//! ```text
//! ½·tr(P ∂_aR P ∂_bR) = [Gᵀ(W∘Wᵀ + P∘K)G]_ab  ⇒  H̃ = B + GᵀQG,  Q = P + W∘Wᵀ + P∘K
//! ```
//!
//! and `∂l/∂f = −z − z∘(Uz) + diag W`, `z = P·r`. A random effect `r` on the residual scale adds
//! `∂R/∂η_r = 2R`: `2n` at `H̃_rr`, `2·Σ_m W_mm·G_m` to its row and column, `n − rᵀz` to
//! `(∇_η l)_r`. For the adjoint `H̄` of `H̃`, with `S = G·H̄·Gᵀ`:
//!
//! ```text
//! Ḡ = 2QG·H̄,  W̄ = 2·S∘Wᵀ,  K̄ = S∘P,  Ū = 2K̄W + W̄P,  P̄ = S∘(1 + K) + UᵀK̄U + UᵀW̄,
//! R̄ = −P·P̄·P  (and ½(P − z·zᵀ) for ½(rᵀPr + log|R|))
//! ```
//!
//! So a plan records per row only its variance, its loadings `λ_js = c_js·σ_s` and their slopes.
//! `R` and `U` are sums of products `w(ρ)·λ_ja·λ_kb` of them, and pull their adjoints back entry
//! by entry. Everything is done per coupling block of `R`.
use super::objective_plan::marginal_step;
use super::*;
use crate::sens::focei_kernel::LikCtx;
use crate::stats::residual_error::{cross_terms, Coupling, RBlocks};

/// One product `w·λ·λ'` of `R_jk`: the positions of `j`, `k` in their block, of the loadings
/// among the row values, the correlation parameter `rho` and `w = w(ρ)`, `dw = w'(ρ)`.
struct Term {
    at: [usize; 2],
    load: [usize; 2],
    rho: usize,
    w: f64,
    dw: f64,
}

struct Block {
    rows: Vec<usize>,
    terms: Vec<Term>,
}

/// How a subject's rows are coupled, at the correlations' values. A row's values are its variance,
/// then its loadings; `at[j]..at[j + 1]` are row `j`'s among all rows'.
pub(super) struct Coupled {
    blocks: Vec<Block>,
    at: Vec<usize>,
    n_rho: usize,
}

/// Adjoints at the row values (then their slopes, where given), at the correlation parameters
/// (`block_sigma`'s, then the `correlation` line's) and at the residuals `y − f`.
pub(super) struct CoupledBar {
    pub x: Vec<f64>,
    pub rho: Vec<f64>,
    pub res: Vec<f64>,
}

impl Coupled {
    /// The coupling of the rows `keep` holds; a FREM row keeps its own variance alone.
    pub fn new(ctx: &LikCtx, pv: &ParT<f64>, keep: impl Fn(usize) -> bool) -> Option<Self> {
        let n = ctx.n();
        let slots: Vec<Vec<(usize, f64)>> = (0..n).map(|j| ctx.loading_slots(j)).collect();
        let couples = |j: usize| keep(j) && ctx.frem_row(j).is_none();
        let mut at = vec![0];
        for (j, s) in slots.iter().enumerate() {
            let len = if couples(j) { 1 + s.len() } else { usize::from(keep(j)) };
            at.push(at[j] + len);
        }
        let n_pairs = ctx.cov.pairs.len();
        let mut entries = ctx.coupled_entries()?.to_vec();
        entries.retain(|&(j, k, _)| couples(j) && couples(k));
        let mut rb = RBlocks::singletons(n);
        entries.iter().for_each(|&(j, k, _)| rb.join(j, k));
        let rb = rb.finish();
        let mut blocks = Vec::new();
        let mut of = vec![(0, 0); n];
        for j in (0..n).filter(|&j| keep(j) && rb.rows(j)[0] == j) {
            let rows = rb.rows(j).to_vec();
            rows.iter().enumerate().for_each(|(i, &m)| of[m] = (blocks.len(), i));
            blocks.push(Block { rows, terms: Vec::new() });
        }
        for (j, k, coupling) in entries {
            let ((b, jj), (_, kk)) = (of[j], of[k]);
            let mut push = |a: usize, c: usize, rho: usize, w: f64, dw: f64| {
                let load = [at[j] + 1 + a, at[k] + 1 + c];
                blocks[b].terms.push(Term { at: [jj, kk], load, rho, w, dw });
            };
            match coupling {
                Coupling::Sigma => cross_terms(&slots[j], &slots[k], ctx.cov.pairs)
                    .for_each(|(a, c, i)| push(a, c, i, pv.rho[i], 1.0)),
                Coupling::Serial(shape) => {
                    let (w, dw) = shape.coefficient_d1(pv.serial_rho?);
                    for (a, s) in slots[j].iter().enumerate() {
                        if let Some(c) = slots[k].iter().position(|t| t.0 == s.0) {
                            push(a, c, n_pairs, w, dw);
                        }
                    }
                }
            }
        }
        Some(Coupled { blocks, at, n_rho: n_pairs + 1 })
    }

    /// The number of row values.
    pub fn len(&self) -> usize {
        self.at[self.at.len() - 1]
    }

    /// `R` (and `U`, where `x` holds the slopes after the values) factored at the row values `x`
    /// and the residuals `res`; `None` where `R` is not positive definite.
    pub fn at<'a>(&'a self, x: &'a [f64], res: &'a [f64]) -> Option<CoupledAt<'a>> {
        let len = self.len();
        let slopes = x.len() > len;
        let mut half_log_det = 0.0;
        let blocks = self
            .blocks
            .iter()
            .map(|b| {
                let m = b.rows.len();
                let mut r = DMatrix::zeros(m, m);
                let mut u = DMatrix::zeros(m, if slopes { m } else { 0 });
                for (i, &j) in b.rows.iter().enumerate() {
                    r[(i, i)] = x[self.at[j]];
                    if slopes {
                        u[(i, i)] = 0.5 * x[len + self.at[j]];
                    }
                }
                for t in &b.terms {
                    let ([j, k], [a, c]) = (t.at, t.load);
                    let v = t.w * x[a] * x[c];
                    r[(j, k)] += v;
                    r[(k, j)] += v;
                    if slopes {
                        u[(j, k)] += t.w * x[len + a] * x[c];
                        u[(k, j)] += t.w * x[len + c] * x[a];
                    }
                }
                let chol = r.cholesky()?;
                half_log_det += (0..m).map(|i| chol.l_dirty()[(i, i)].ln()).sum::<f64>();
                let p = chol.inverse();
                let w = if slopes { &u * &p } else { DMatrix::zeros(0, 0) };
                Some(BlockAt { p, u, w, l: chol.unpack() })
            })
            .collect::<Option<_>>()?;
        let at = CoupledAt { c: self, blocks, x, res: &[], z: Vec::new(), half_log_det };
        half_log_det.is_finite().then(|| at.with_residuals(res))
    }
}

struct BlockAt {
    p: DMatrix<f64>,
    /// `U` and `W = U·P`, without columns where the slopes are not given.
    u: DMatrix<f64>,
    w: DMatrix<f64>,
    /// `R = L·Lᵀ`.
    l: DMatrix<f64>,
}

/// [`Coupled`] at one point.
pub(super) struct CoupledAt<'a> {
    c: &'a Coupled,
    blocks: Vec<BlockAt>,
    x: &'a [f64],
    res: &'a [f64],
    /// `P·r`.
    z: Vec<f64>,
    half_log_det: f64,
}

fn sym(m: &DMatrix<f64>) -> DMatrix<f64> {
    (m + m.transpose()) * 0.5
}

/// A block's rows of the `n`-column matrix `g`.
fn block_rows(g: &[f64], n: usize, rows: &[usize]) -> DMatrix<f64> {
    DMatrix::from_fn(rows.len(), n, |i, k| g[rows[i] * n + k])
}

impl<'a> CoupledAt<'a> {
    /// The same `R` at other residuals.
    pub fn with_residuals(mut self, res: &'a [f64]) -> Self {
        self.res = res;
        self.z = vec![0.0; res.len()];
        for (shape, b) in self.c.blocks.iter().zip(&self.blocks) {
            let r = DVector::from_fn(shape.rows.len(), |i, _| res[shape.rows[i]]);
            shape.rows.iter().zip((&b.p * r).iter()).for_each(|(&j, &v)| self.z[j] = v);
        }
        self
    }

    fn bar(&self) -> CoupledBar {
        CoupledBar {
            x: vec![0.0; self.x.len()],
            rho: vec![0.0; self.c.n_rho],
            res: vec![0.0; self.res.len()],
        }
    }

    fn quad(&self) -> f64 {
        self.res.iter().zip(&self.z).map(|(r, z)| r * z).sum()
    }

    /// `½·(rᵀPr + log|R|)`.
    pub fn data(&self) -> f64 {
        0.5 * self.quad() + self.half_log_det
    }

    /// Adds block `b`'s symmetric adjoint of `R`, and that of `U`, at the row values and `ρ`.
    fn pull(&self, b: usize, r: &DMatrix<f64>, u: Option<&DMatrix<f64>>, out: &mut CoupledBar) {
        let (len, x) = (self.c.len(), self.x);
        for (i, &j) in self.c.blocks[b].rows.iter().enumerate() {
            out.x[self.c.at[j]] += r[(i, i)];
            if let Some(u) = u {
                out.x[len + self.c.at[j]] += 0.5 * u[(i, i)];
            }
        }
        for t in &self.c.blocks[b].terms {
            let ([j, k], [a, c]) = (t.at, t.load);
            let rb = 2.0 * r[(j, k)];
            let (mut da, mut dc, mut dw) = (rb * x[c], rb * x[a], rb * x[a] * x[c]);
            if let Some(u) = u {
                let (sa, sc, ujk, ukj) = (x[len + a], x[len + c], u[(j, k)], u[(k, j)]);
                da += ukj * sc;
                dc += ujk * sa;
                dw += ujk * sa * x[c] + ukj * sc * x[a];
                out.x[len + a] += t.w * ujk * x[c];
                out.x[len + c] += t.w * ukj * x[a];
            }
            out.x[a] += t.w * da;
            out.x[c] += t.w * dc;
            out.rho[t.rho] += t.dw * dw;
        }
    }

    /// Block `b`'s `Q` (`P` alone without the slopes).
    fn q(&self, b: &BlockAt) -> DMatrix<f64> {
        if b.w.is_empty() {
            return b.p.clone();
        }
        let k = &b.w * b.u.transpose();
        &b.p + b.w.component_mul(&b.w.transpose()) + b.p.component_mul(&k)
    }

    /// `H̃` without `B`, `rr` the random effect on the residual scale. The slopes given are
    /// FOCEI's (`½·tr` in); without them this is `GᵀPG`.
    pub fn curvature(&self, g: &[f64], n: usize, rr: Option<usize>) -> DMatrix<f64> {
        let mut h = DMatrix::zeros(n, n);
        for (shape, b) in self.c.blocks.iter().zip(&self.blocks) {
            let gb = block_rows(g, n, &shape.rows);
            h.gemm_tr(1.0, &gb, &(self.q(b) * &gb), 1.0);
            if let (Some(r), false) = (rr, b.w.is_empty()) {
                h[(r, r)] += 2.0 * shape.rows.len() as f64;
                for (i, row) in gb.row_iter().enumerate() {
                    for (k, &gk) in row.iter().enumerate() {
                        h[(r, k)] += 2.0 * b.w[(i, i)] * gk;
                        h[(k, r)] += 2.0 * b.w[(i, i)] * gk;
                    }
                }
            }
        }
        h
    }

    /// The adjoints of `data·[Self::data] + ⟨h_bar, [Self::curvature]⟩`, and `G`'s.
    pub fn curvature_bar(
        &self, h_bar: &DMatrix<f64>, data: f64, g: &[f64], rr: Option<usize>,
    ) -> (CoupledBar, Vec<f64>) {
        let n = h_bar.nrows();
        let (mut out, mut g_bar) = (self.bar(), vec![0.0; g.len()]);
        for (i, (shape, b)) in self.c.blocks.iter().zip(&self.blocks).enumerate() {
            let rows = &shape.rows;
            let gb = block_rows(g, n, rows);
            let gh = &gb * h_bar;
            let s = &gh * gb.transpose();
            let mut gb_bar = self.q(b) * &gh * 2.0;
            let mut p_bar = s.clone();
            let mut u_bar = None;
            if !b.w.is_empty() {
                let mut w_bar = s.component_mul(&b.w.transpose()) * 2.0;
                if let Some(r) = rr {
                    for m in 0..rows.len() {
                        w_bar[(m, m)] += 4.0 * gh[(m, r)];
                        for k in 0..n {
                            gb_bar[(m, k)] += 4.0 * b.w[(m, m)] * h_bar[(r, k)];
                        }
                    }
                }
                let k_bar = s.component_mul(&b.p);
                p_bar += s.component_mul(&(&b.w * b.u.transpose()));
                p_bar += b.u.tr_mul(&(&k_bar * &b.u + &w_bar));
                u_bar = Some(&k_bar * &b.w * 2.0 + &w_bar * &b.p);
            }
            let z = DVector::from_fn(rows.len(), |m, _| self.z[rows[m]]);
            let r_bar = (&b.p - &z * z.transpose()) * (0.5 * data) - &b.p * sym(&p_bar) * &b.p;
            self.pull(i, &r_bar, u_bar.as_ref(), &mut out);
            for (m, &j) in rows.iter().enumerate() {
                out.res[j] = data * z[m];
                (0..n).for_each(|k| g_bar[j * n + k] = gb_bar[(m, k)]);
            }
        }
        (out, g_bar)
    }

    /// `∂l/∂f_j`, and `∂l/∂η_r` through the residual scale (`n − rᵀz`, zero without the slopes:
    /// FOCE's frozen variance reads no random effect).
    pub fn grad_l(&self) -> (Vec<f64>, f64) {
        let mut s: Vec<f64> = self.z.iter().map(|z| -z).collect();
        let mut live = false;
        for (shape, b) in self.c.blocks.iter().zip(&self.blocks).filter(|(_, b)| !b.w.is_empty()) {
            live = true;
            for (i, &j) in shape.rows.iter().enumerate() {
                let uz: f64 =
                    shape.rows.iter().zip(b.u.row(i).iter()).map(|(&k, u)| u * self.z[k]).sum();
                s[j] += b.w[(i, i)] - self.z[j] * uz;
            }
        }
        (s, if live { self.res.len() as f64 - self.quad() } else { 0.0 })
    }

    /// The adjoints of `Σ_j g_j·∂l/∂f_j`, plus `scale` times [`Self::grad_l`]'s `n − rᵀz`.
    pub fn grad_l_bar(&self, g: impl Fn(usize) -> f64, scale: f64) -> CoupledBar {
        let mut out = self.bar();
        for (i, (shape, b)) in self.c.blocks.iter().zip(&self.blocks).enumerate() {
            let rows = &shape.rows;
            let z = DVector::from_fn(rows.len(), |m, _| self.z[rows[m]]);
            let g = DVector::from_fn(rows.len(), |m, _| g(rows[m]));
            let mut z_bar = -&g;
            let mut r_bar = &z * z.transpose() * scale;
            let mut u_bar = None;
            if !b.w.is_empty() {
                z_bar -= g.component_mul(&(&b.u * &z)) + b.u.tr_mul(&g.component_mul(&z));
                // `diag(g)·M`.
                let rows_by_g = |mut m: DMatrix<f64>| {
                    m.column_iter_mut().for_each(|mut c| c.component_mul_assign(&g));
                    m
                };
                r_bar -= sym(&(&b.p * rows_by_g(b.w.clone())));
                u_bar = Some(rows_by_g(&b.p - &z * z.transpose()));
            }
            let pz = &b.p * z_bar;
            r_bar -= sym(&(&pz * z.transpose()));
            self.pull(i, &r_bar, u_bar.as_ref(), &mut out);
            for (m, &j) in rows.iter().enumerate() {
                out.res[j] = pz[m] - 2.0 * scale * z[m];
            }
        }
        out
    }

    /// FOCE's marginal `½·(rᵀR̃⁻¹r + log|R̃|)`, `R̃ = R + lg·lgᵀ`, with its adjoints and `lg`'s: the
    /// rows whitened by `R`'s factor `V` (`V⁻¹lg`, `V⁻¹r`, unit variances) are
    /// [`marginal_step`]'s. It reads `X = [lg r]` through `XᵀPX`, so with `X̄` the adjoint of `X`,
    /// `R̄ = ½P − ½·X̄(PX)ᵀ`.
    pub fn marginal(&self, lg: &[f64], n: usize) -> Option<(f64, CoupledBar, Vec<f64>)> {
        let white: Vec<DMatrix<f64>> = (self.c.blocks.iter().zip(&self.blocks))
            .map(|(shape, b)| {
                let rows = &shape.rows;
                let at = |i: usize, k: usize| {
                    let j = rows[i];
                    if k < n {
                        lg[j * n + k]
                    } else {
                        self.res[j]
                    }
                };
                b.l.solve_lower_triangular(&DMatrix::from_fn(rows.len(), n + 1, at))
            })
            .collect::<Option<_>>()?;
        let nq: usize = white.iter().map(|x| x.nrows()).sum();
        let mut vals = vec![1.0; nq];
        vals.extend(white.iter().flat_map(|x| x.column(n).iter().copied().collect::<Vec<_>>()));
        let rows: Vec<f64> = white
            .iter()
            .flat_map(|x| {
                x.row_iter()
                    .flat_map(|r| r.iter().take(n).copied().collect::<Vec<_>>())
                    .collect::<Vec<_>>()
            })
            .collect();
        let step = marginal_step(&vals, &rows, n)?;
        let (mut out, mut lg_bar) = (self.bar(), vec![0.0; lg.len()]);
        let mut first = 0;
        for (i, (x, b)) in white.iter().zip(&self.blocks).enumerate() {
            let m = x.nrows();
            let at = |j: usize, k: usize| {
                if k < n {
                    step.g_bar[(first + j) * n + k]
                } else {
                    step.seeds[nq + first + j]
                }
            };
            let x_bar = b.l.tr_solve_lower_triangular(&DMatrix::from_fn(m, n + 1, at))?;
            let px = b.l.tr_solve_lower_triangular(x)?;
            let r_bar = (&b.p - sym(&(&x_bar * px.transpose()))) * 0.5;
            self.pull(i, &r_bar, None, &mut out);
            for (r, &j) in self.c.blocks[i].rows.iter().enumerate() {
                out.res[j] = x_bar[(r, n)];
                (0..n).for_each(|k| lg_bar[j * n + k] = x_bar[(r, k)]);
            }
            first += m;
        }
        Some((step.value + self.half_log_det, out, lg_bar))
    }
}
