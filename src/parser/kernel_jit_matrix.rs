//! Matrix products and solves as calls of a compiled plan (#2980).
//!
//! A recording inlines whatever its generic code computes. For the linear-ODE path that is the
//! degree-13 Padé approximant of a matrix exponential (`ode::linear`): six `n×n` products and a
//! solve with a matrix right-hand side, each written out lane by lane — kernels of tens of
//! thousands of straight-line instructions that stream through the instruction cache on every
//! call (on `transit_2cpt` they were 78% of an ordinary fit's cycles at a tenth of the rest's
//! instructions per cycle). As calls, the same products and solves run here: compact loops,
//! the plan's kernel only the glue around them.
//!
//! **Lanes.** A slot holds a layout's lanes (`sens::num::vm::Layout`): the value, the η-jet and
//! its second-order payload, then `tan` tangent blocks. The lane arithmetic of a product is
//! bilinear: lane `L` of `a·b` is `Σ κ_{L,p,q}·a_p·b_q` over a fixed table κ — the lowering's
//! own rule (`rhs_ir`'s `mul`: `g_k = a_k b + a b_k`, `h_t = a_h b + a b_h + a_k b_l + a_l b_k`;
//! a tangent block by the product rule). So a matrix product's lane `L` is `Σ κ_{L,p,q}·A_p·B_q`
//! and its reverse `Ā_p += κ·C̄_L·B_qᵀ`, `B̄_q += κ·A_pᵀ·C̄_L` — both bilinear again. A solve
//! `Q·X = P` holds lane by lane: `Σ κ_{L,p,q}·Q_p·X_q = P_L`, where `X_L` enters only through
//! `Q₀·X_L` and every other `X_q` has a lower lane index, so the lanes solve in order against
//! the one factorization of `Q₀`; its reverse is the transposed system in the opposite order.
//!
//! **Forward over reverse** (`Sweep::TangentReverse`): the base layout's reverse differentiated
//! along the tangent blocks — the same bilinear forms with the product rule over the blocks.
//!
//! The value lane is the value path's own arithmetic: the products accumulate in its order and
//! the solve calls its LU (`sens::linsolve`), so a plan's value agrees with the `f64` run bit
//! for bit.

use super::*;

/// What a matrix call computes, over `n×n` row-major matrices.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum MatOp {
    /// `C = A·B`: inputs `A`, `B`.
    Mul,
    /// `X = Q⁻¹·P`: inputs `Q`, `P`.
    Solve,
}

/// A matrix call: its operation and size.
pub(crate) struct MatSpec {
    pub(super) op: MatOp,
    pub(super) n: usize,
}

/// The lane of base lane `i` in tangent block `t` (`0`: the base lane itself): a slot holds its
/// base lanes, then per base lane its `tan` tangents (`rhs_ir::tangent_packed`).
#[inline(always)]
fn tl(lb: usize, tan: usize, t: usize, i: usize) -> usize {
    if t == 0 {
        i
    } else {
        lb + i * tan + (t - 1)
    }
}

/// The bilinear lane table of `layout`: `(L, p, q, κ)` with lane `L` of a product
/// `Σ κ·a_p·b_q`.
pub(super) fn kappa(layout: Layout) -> Vec<(usize, usize, usize, f64)> {
    let base = kappa_base(layout);
    let lb = layout.base_lanes();
    let tan = layout.tan as usize;
    let mut out = base.clone();
    for t in 1..=tan {
        for &(l, p, q, c) in &base {
            out.push((tl(lb, tan, t, l), tl(lb, tan, t, p), q, c));
            out.push((tl(lb, tan, t, l), p, tl(lb, tan, t, q), c));
        }
    }
    out
}

/// [`kappa`] of the base layout (no tangent blocks).
fn kappa_base(layout: Layout) -> Vec<(usize, usize, usize, f64)> {
    let n = layout.n as usize;
    let mut out = vec![(0, 0, 0, 1.0)];
    for k in 0..n {
        out.push((1 + k, 1 + k, 0, 1.0));
        out.push((1 + k, 0, 1 + k, 1.0));
    }
    for k in 0..n {
        for (l, t) in super::ir::pairs(&layout, k) {
            let h = 1 + n + t;
            out.push((h, h, 0, 1.0));
            out.push((h, 0, h, 1.0));
            out.push((h, 1 + k, 1 + l, 1.0));
            out.push((h, 1 + l, 1 + k, 1.0));
        }
    }
    out
}

/// Lane `p` of entry `(i, j)` of a matrix stored entry by entry, `l` lanes each.
#[inline(always)]
fn at(n: usize, l: usize, i: usize, j: usize, p: usize) -> usize {
    (i * n + j) * l + p
}

#[cfg(test)]
thread_local! {
    /// The multiply-adds this thread's products and their reverses ran, and the ones the dense
    /// kernels they replaced ran for the same calls (#3003: a non-wall-clock check that the
    /// supports' skips stay in force).
    pub(super) static MAT_TERMS: std::cell::Cell<(u64, u64)> = const { std::cell::Cell::new((0, 0)) };
    /// The lane tables this thread built ([`tables`] builds each layout's once).
    pub(super) static TABLE_BUILDS: std::cell::Cell<u64> = const { std::cell::Cell::new(0) };
}

/// Count `run` multiply-adds against `dense` ([`MAT_TERMS`]).
#[cfg(test)]
fn count_terms(run: u64, dense: u64) {
    MAT_TERMS.with(|c| {
        let (r, d) = c.get();
        c.set((r + run, d + dense));
    });
}

/// The lane tables of one layout, built once per thread: rebuilt on every call they cost more
/// than a small product (#3003).
struct Tables {
    /// [`kappa`]: every lane's entries.
    kap: Vec<(usize, usize, usize, f64)>,
    /// [`kappa_base`]: the base layout's.
    base: Vec<(usize, usize, usize, f64)>,
}

thread_local! {
    static TABLES: std::cell::RefCell<Vec<(Layout, std::rc::Rc<Tables>)>> =
        const { std::cell::RefCell::new(Vec::new()) };
}

/// This thread's [`Tables`] of `layout`.
fn tables(layout: Layout) -> std::rc::Rc<Tables> {
    TABLES.with(|t| {
        let mut t = t.borrow_mut();
        if let Some((_, x)) = t.iter().find(|(l, _)| *l == layout) {
            return x.clone();
        }
        #[cfg(test)]
        TABLE_BUILDS.with(|c| c.set(c.get() + 1));
        let x = std::rc::Rc::new(Tables { kap: kappa(layout), base: kappa_base(layout) });
        t.push((layout, x.clone()));
        x
    })
}

/// Free this thread's lane tables (`kernel_jit::release_thread_caches`, #3077): one per layout
/// the thread ever served, so a long-lived worker would otherwise keep every derivative width
/// of every fit. A call running right now keeps its own (`Rc`); the next builds anew.
pub(super) fn release_thread_tables() {
    let _ = TABLES.try_with(|t| t.try_borrow_mut().map(|mut t| *t = Vec::new()));
}

/// How many lane tables this thread holds (test seam).
#[cfg(test)]
pub(super) fn cached_tables() -> usize {
    TABLES.with(|t| t.borrow().len())
}

/// Build this thread's lane tables of `layout` (test seam).
#[cfg(test)]
pub(super) fn cache_tables(layout: Layout) {
    let _ = tables(layout);
}

/// The entries of a lane-stacked `n×n` matrix that are nonzero in some lane, row by row and
/// column by column (an entry zero in every lane is left out of both).
///
/// **Why a product may skip the others, bit for bit** (#3003). An accumulator that starts at
/// `+0` never holds `−0`: `x + y` is `−0` only when both are, and an exact cancellation rounds
/// to `+0`. Adding `±0` to anything but `−0` returns it unchanged — `NaN` and `±∞` included —
/// and `s·0` is `±0` for every finite `s`. So for a finite factor, the terms an all-zero entry
/// contributes change no accumulator that started at `+0`, and leaving them out returns the
/// same bits. A compartmental generator's powers are supported on its reachability (a chain's
/// are triangular), so on a parent–metabolite model most of a Padé product's terms are such
/// zeros.
struct Support {
    /// Bit `j` of `rows[i]`: entry `(i, j)` has a nonzero lane.
    rows: [u64; SUPPORT_MAX],
    /// Bit `i` of `cols[j]`: entry `(i, j)` has a nonzero lane.
    cols: [u64; SUPPORT_MAX],
    /// Bit `i`: row `i` has a non-finite entry in some lane.
    nonfinite: u64,
}

/// The largest matrix [`Support`] describes; past it a call skips only what the value path
/// does.
const SUPPORT_MAX: usize = 64;

impl Support {
    /// The supports of `m` (`n×n`, `l` lanes per entry), in one pass; empty past
    /// [`SUPPORT_MAX`] (see [`Self::known`]).
    fn of(m: &[f64], n: usize, l: usize) -> Self {
        let mut s = Support { rows: [0; SUPPORT_MAX], cols: [0; SUPPORT_MAX], nonfinite: 0 };
        if !Self::known(n) {
            return s;
        }
        // Branch-free on the bits: a value is nonzero when any bit but the sign is set, and
        // non-finite when its exponent is all ones.
        const EXP: u64 = 0x7ff << 52;
        let mut lanes = m[..n * n * l].chunks_exact(l);
        for i in 0..n {
            for j in 0..n {
                let (mut nonzero, mut nonfinite) = (0u64, 0u64);
                for &v in lanes.next().expect("n·n entries") {
                    let b = v.to_bits();
                    nonzero |= b << 1;
                    nonfinite |= ((b & EXP) == EXP) as u64;
                }
                let nonzero = (nonzero != 0) as u64;
                s.rows[i] |= nonzero << j;
                s.cols[j] |= nonzero << i;
                s.nonfinite |= nonfinite << i;
            }
        }
        s
    }
    /// Whether an `n×n` matrix's supports are described (`n ≤ SUPPORT_MAX`).
    fn known(n: usize) -> bool {
        n <= SUPPORT_MAX
    }
    /// Row `i`'s mask ([`each`] reads none past `SUPPORT_MAX`).
    #[inline(always)]
    fn row(&self, i: usize) -> u64 {
        self.rows.get(i).copied().unwrap_or(0)
    }
    /// Column `j`'s mask ([`each`] reads none past `SUPPORT_MAX`).
    #[inline(always)]
    fn col(&self, j: usize) -> u64 {
        self.cols.get(j).copied().unwrap_or(0)
    }
}

/// The set bits of `mask`, in increasing order.
#[inline(always)]
fn bits(mut mask: u64) -> impl Iterator<Item = usize> {
    std::iter::from_fn(move || {
        (mask != 0).then(|| {
            let b = mask.trailing_zeros() as usize;
            mask &= mask - 1;
            b
        })
    })
}

/// `f` over the set bits of `mask` below `n` in increasing order — or over `0..n` when an
/// `n×n` matrix's supports are unknown ([`Support::known`]).
#[inline(always)]
fn each(n: usize, mask: u64, mut f: impl FnMut(usize)) {
    if Support::known(n) {
        let below = if n == SUPPORT_MAX { u64::MAX } else { (1 << n) - 1 };
        bits(mask & below).for_each(&mut f);
    } else {
        (0..n).for_each(f);
    }
}

/// `C[L] += κ·A[p]·B[q]` for every table entry: a product of lane-stacked matrices, `c`
/// starting at `+0`. The value lane (`(0, 0, 0)`, first) accumulates in the value path's order
/// (`ode::linear`'s `accumulate`: `i`, then `k`, then `j`), and skips a zero factor only where
/// it does — when the row of `B` it multiplies is finite, so `0·∞ = NaN` reaches the result as
/// it does there. The terms of entries zero in every lane are skipped too ([`Support`]: the
/// same bits) — an `A` entry's where that row of `B` is finite, a `B` entry's under a finite
/// factor.
fn mul_lanes(
    n: usize, l: usize, kap: &[(usize, usize, usize, f64)], a: &[f64], b: &[f64], c: &mut [f64],
) {
    debug_assert!(c[..n * n * l].iter().all(|v| v.to_bits() == 0), "accumulates from +0");
    let sparse = Support::known(n);
    let (sa, sb) = (Support::of(a, n, l), Support::of(b, n, l));
    // Per lane `q` and row `m` of `B`: whether every entry is finite — every row, unless a
    // row has a non-finite lane (or the supports are unknown).
    let row_finite = (!sparse || sb.nonfinite != 0).then(|| {
        let mut f = Buf::new(l * n);
        for (e, f) in f.iter_mut().enumerate() {
            let (q, m) = (e / n, e % n);
            *f = if (0..n).all(|j| b[at(n, l, m, j, q)].is_finite()) { 1.0 } else { 0.0 };
        }
        f
    });
    let row_finite = |q: usize, m: usize| row_finite.as_ref().is_none_or(|f| f[q * n + m] == 1.0);
    for &(ll, p, q, k) in kap {
        for i in 0..n {
            let mut term = |m: usize| {
                let aik = a[at(n, l, i, m, p)];
                if aik == 0.0 && row_finite(q, m) {
                    return;
                }
                // `k·aik` is `aik` itself at `k = 1`, so one form serves every entry.
                let s = k * aik;
                // The dense kernel ran the whole row here.
                #[cfg(test)]
                count_terms(0, n as u64);
                // A non-finite factor meets every entry of its row (`∞·0` is a `NaN` term).
                let row = if s.is_finite() { sb.row(m) } else { u64::MAX };
                each(n, row, |j| {
                    #[cfg(test)]
                    count_terms(1, 0);
                    c[at(n, l, i, j, ll)] += s * b[at(n, l, m, j, q)];
                });
            };
            // An all-zero `A` entry is a term only on a non-finite row of `B`.
            each(n, sa.row(i) | sb.nonfinite, &mut term);
        }
    }
}

impl MatSpec {
    pub(super) fn n_in(&self) -> usize {
        2 * self.n * self.n
    }
    pub(super) fn n_out(&self) -> usize {
        self.n * self.n
    }

    /// The call over `layout`: `inputs` the two matrices' lanes, entry by entry; `out` the
    /// result's.
    pub(super) fn run(&self, layout: Layout, inputs: &[f64], out: &mut [f64]) -> bool {
        let nn = self.n * self.n;
        let l = layout.lanes();
        out[..nn * l].fill(0.0);
        let (a, b) = inputs.split_at(nn * l);
        self.forward(layout, a, b, out) && finite_or_noted(&out[..nn * l])
    }

    /// [`Self::run`] without the finite check on its result: `false` for a singular solve.
    fn forward(&self, layout: Layout, a: &[f64], b: &[f64], out: &mut [f64]) -> bool {
        let (n, l) = (self.n, layout.lanes());
        let nn = n * n;
        let kap = &tables(layout).kap;
        match self.op {
            MatOp::Mul => mul_lanes(n, l, kap, a, b, out),
            MatOp::Solve => {
                let Some(lu) = Lu::of(a, n, l, false) else {
                    return false;
                };
                // Lane by lane, in order: `Q₀·X_L = P_L − Σ_{(p,q)≠(0,L)} κ·Q_p·X_q`.
                let mut rhs = Buf::new(nn);
                for ll in 0..l {
                    for i in 0..n {
                        for j in 0..n {
                            rhs[i * n + j] = b[at(n, l, i, j, ll)];
                        }
                    }
                    for &(lt, p, q, k) in kap {
                        if lt != ll || (p == 0 && q == ll) {
                            continue;
                        }
                        for i in 0..n {
                            for m in 0..n {
                                let qim = a[at(n, l, i, m, p)];
                                if qim == 0.0 {
                                    continue;
                                }
                                for j in 0..n {
                                    rhs[i * n + j] -= k * qim * out[at(n, l, m, j, q)];
                                }
                            }
                        }
                    }
                    lu.solve_cols(&mut rhs);
                    for i in 0..n {
                        for j in 0..n {
                            out[at(n, l, i, j, ll)] = rhs[i * n + j];
                        }
                    }
                }
            }
        }
        true
    }

    /// The reverse: `out_adj` the result's adjoints per seed, into `in_adj` per seed the two
    /// inputs' (zeroed by the caller). Under [`Sweep::Reverse`] the adjoint of every lane of
    /// `layout`; under [`Sweep::TangentReverse`] (one seed) the base layout's reverse with its
    /// tangents along `layout`'s blocks.
    pub(super) fn run_rev(
        &self, layout: Layout, sweep: Sweep, inputs: &[f64], seeds: usize, out_adj: &[f64],
        in_adj: &mut [f64],
    ) -> bool {
        let (n, l) = (self.n, layout.lanes());
        let nn = n * n;
        let mut fwd = Buf::new(if self.op == MatOp::Solve { nn * l } else { 0 });
        if self.op == MatOp::Solve && !self.run(layout, inputs, &mut fwd) {
            return false;
        }
        let (a, b) = inputs.split_at(nn * l);
        // The table the reverse transposes: every lane's (`Reverse`), or the base layout's with
        // the product rule over the tangent blocks (`TangentReverse`: the adjoint's block `t`
        // is its tangent `t`, so `Ā_{t,p}` gains `κ·(C̄_{t,L}·B_{0,q} + C̄_{0,L}·B_{t,q})`,
        // exactly `kappa(layout)` read with the adjoint in the tangent's place).
        let tb = match sweep {
            Sweep::Reverse | Sweep::TangentReverse => tables(layout),
            // Forwards (a tangent-rows forward runs a matrix call at one tangent per seed).
            Sweep::Forward | Sweep::TangentRows | Sweep::TangentReverseRows => return false,
        };
        debug_assert!(in_adj.iter().all(|v| v.to_bits() == 0), "accumulates from +0");
        let lb = layout.base_lanes();
        // A product's supports, for the reverse's skips (as [`mul_lanes`]'s).
        let supports = (self.op == MatOp::Mul && sweep == Sweep::Reverse)
            .then(|| (Support::of(a, n, l), Support::of(b, n, l)));
        for sd in 0..seeds {
            let cb = &out_adj[sd * nn * l..(sd + 1) * nn * l];
            let ia = &mut in_adj[sd * 2 * nn * l..(sd + 1) * 2 * nn * l];
            let (abar, bbar) = ia.split_at_mut(nn * l);
            match self.op {
                MatOp::Mul => match &supports {
                    Some((sa, sb)) => mul_rev(n, l, &tb.kap, a, b, sa, sb, cb, abar, bbar),
                    None => mul_rev_tangent(n, l, lb, &tb.base, a, b, cb, abar, bbar),
                },
                MatOp::Solve => {
                    let ok = match sweep {
                        Sweep::TangentReverse => {
                            solve_rev_tangent(n, l, lb, &tb.base, a, &fwd, cb, abar, bbar)
                        }
                        _ => solve_rev(n, l, &tb.kap, a, &fwd, cb, abar, bbar),
                    };
                    if !ok {
                        return false;
                    }
                }
            }
        }
        in_adj.iter().all(|v| v.is_finite())
    }
}

/// Whether every entry of a call's result is finite. An overflowed result is a point the value
/// path cannot score either; a recording this call runs inside (a repeat body's record-time
/// run) is told, so a failure it causes is repelled, while a singular solve stays the point's.
fn finite_or_noted(out: &[f64]) -> bool {
    if out.iter().all(|v| v.is_finite()) {
        return true;
    }
    if super::recording_open() {
        super::note_nonfinite();
    }
    false
}

/// `Ā_p += κ·C̄_L·B_qᵀ`, `B̄_q += κ·A_pᵀ·C̄_L` over `kap`: the reverse of [`mul_lanes`],
/// `abar` and `bbar` starting at `+0`. A finite `κ·C̄` skips the entries of `B`'s column and
/// `A`'s row that are zero in every lane (`sa`, `sb`: the same bits, see [`Support`]).
#[allow(clippy::too_many_arguments)]
fn mul_rev(
    n: usize, l: usize, kap: &[(usize, usize, usize, f64)], a: &[f64], b: &[f64], sa: &Support,
    sb: &Support, cb: &[f64], abar: &mut [f64], bbar: &mut [f64],
) {
    for &(ll, p, q, k) in kap {
        for i in 0..n {
            for j in 0..n {
                let c = k * cb[at(n, l, i, j, ll)];
                if c == 0.0 {
                    continue;
                }
                // The dense kernel ran the whole column and row here.
                #[cfg(test)]
                count_terms(0, 2 * n as u64);
                // A non-finite `κ·C̄` meets every entry (`∞·0` is a `NaN` term).
                let (col, row) =
                    if c.is_finite() { (sb.col(j), sa.row(i)) } else { (u64::MAX, u64::MAX) };
                each(n, col, |m| {
                    #[cfg(test)]
                    count_terms(1, 0);
                    abar[at(n, l, i, m, p)] += c * b[at(n, l, m, j, q)];
                });
                each(n, row, |m| {
                    #[cfg(test)]
                    count_terms(1, 0);
                    bbar[at(n, l, m, j, q)] += c * a[at(n, l, i, m, p)];
                });
            }
        }
    }
}

/// The forward over reverse of a product: the base layout's [`mul_rev`] with its tangents.
/// Block `t` of an adjoint is its tangent along direction `t`; `Ā_{0,p} += κ·C̄_{0,L}·B_{0,q}`
/// and `Ā_{t,p} += κ·(C̄_{t,L}·B_{0,q} + C̄_{0,L}·B_{t,q})`, `B̄` alike.
#[allow(clippy::too_many_arguments)]
fn mul_rev_tangent(
    n: usize, l: usize, lb: usize, base: &[(usize, usize, usize, f64)], a: &[f64], b: &[f64],
    cb: &[f64], abar: &mut [f64], bbar: &mut [f64],
) {
    let tan = l / lb - 1;
    for &(ll, p, q, k) in base {
        for i in 0..n {
            for j in 0..n {
                for m in 0..n {
                    let (cv, av, bv) =
                        (cb[at(n, l, i, j, ll)], a[at(n, l, i, m, p)], b[at(n, l, m, j, q)]);
                    abar[at(n, l, i, m, p)] += k * cv * bv;
                    bbar[at(n, l, m, j, q)] += k * av * cv;
                    for t in 1..=tan {
                        let (tll, tp, tq) =
                            (tl(lb, tan, t, ll), tl(lb, tan, t, p), tl(lb, tan, t, q));
                        let (ct, at_, bt) =
                            (cb[at(n, l, i, j, tll)], a[at(n, l, i, m, tp)], b[at(n, l, m, j, tq)]);
                        abar[at(n, l, i, m, tp)] += k * (ct * bv + cv * bt);
                        bbar[at(n, l, m, j, tq)] += k * (at_ * cv + av * ct);
                    }
                }
            }
        }
    }
}

/// A dense LU (partial pivoting) of lane 0 of a lane-stacked matrix, or of its transpose,
/// through the value path's own routine, for solves against every column of a matrix
/// right-hand side.
struct Lu {
    n: usize,
    f: Buf,
    piv: Buf,
}

impl Lu {
    /// The factorization of lane 0 of `m` (`l` lanes per entry), transposed when `transpose`
    /// (the reverse's solves), or `None` when it is singular.
    fn of(m: &[f64], n: usize, l: usize, transpose: bool) -> Option<Self> {
        let mut f = Buf::new(n * n);
        for i in 0..n {
            for j in 0..n {
                f[i * n + j] = if transpose { m[at(n, l, j, i, 0)] } else { m[at(n, l, i, j, 0)] };
            }
        }
        let mut piv = Buf::new(crate::sens::linsolve::lu_piv_len::<f64>(n));
        crate::sens::linsolve::lu_factor_in_place_g(&mut f, &mut piv, n).then_some(Lu { n, f, piv })
    }

    /// `R ← Q⁻¹·R` in place for an `n×n` row-major `R`, column by column through the value
    /// path's own solve (its order, so the value lane is its bits).
    fn solve_cols(&self, x: &mut [f64]) {
        let n = self.n;
        let mut col = Buf::new(n);
        for j in 0..n {
            for i in 0..n {
                col[i] = x[i * n + j];
            }
            crate::sens::linsolve::lu_solve_in_place_g(&self.f, &self.piv, n, &mut col);
            for i in 0..n {
                x[i * n + j] = col[i];
            }
        }
    }
}

/// The reverse of [`MatOp::Solve`]: with `X` known, the multipliers `Λ_L` of `Σ κ·Q_p·X_q = P_L`
/// solve the transposed system in decreasing lane order (`Q₀ᵀ·Λ_L = X̄_L − Σ κ·Q_pᵀ·Λ_{L'}`
/// over the equations `L' ≠ L` reading `X_L`), then `P̄_L = Λ_L` and `Q̄_p −= κ·Λ_{L'}·X_qᵀ`.
///
/// The sums skip the entries of `Q` and `X` that are zero in every lane ([`Support`]). A term
/// they leave out is `0·Λ`: exactly nothing for a finite `Λ`, and a non-finite one reaches
/// `P̄ = Λ` and fails the call either way, so every call that succeeds has the same bits.
#[allow(clippy::too_many_arguments)]
fn solve_rev(
    n: usize, l: usize, kap: &[(usize, usize, usize, f64)], q: &[f64], x: &[f64], xb: &[f64],
    qbar: &mut [f64], pbar: &mut [f64],
) -> bool {
    let nn = n * n;
    let Some(lu) = Lu::of(q, n, l, true) else {
        return false;
    };
    let mut lam = Buf::new(nn * l);
    let mut rhs = Buf::new(nn);
    let (sq, sx) = (Support::of(q, n, l), Support::of(x, n, l));
    for ll in (0..l).rev() {
        for i in 0..n {
            for j in 0..n {
                rhs[i * n + j] = xb[at(n, l, i, j, ll)];
            }
        }
        for &(lt, p, qq, k) in kap {
            if qq != ll || (p == 0 && lt == ll) {
                continue;
            }
            // `X_ll` read by equation `lt` through `Q_p`: subtract `κ·Q_pᵀ·Λ_lt`.
            for i in 0..n {
                for j in 0..n {
                    let mut s = 0.0;
                    each(n, sq.col(i), |m| s += q[at(n, l, m, i, p)] * lam[at(n, l, m, j, lt)]);
                    rhs[i * n + j] -= k * s;
                }
            }
        }
        lu.solve_cols(&mut rhs);
        for i in 0..n {
            for j in 0..n {
                lam[at(n, l, i, j, ll)] = rhs[i * n + j];
            }
        }
    }
    for e in 0..nn * l {
        pbar[e] += lam[e];
    }
    for &(lt, p, qq, k) in kap {
        for i in 0..n {
            for m in 0..n {
                let mut s = 0.0;
                each(n, sx.row(m), |j| s += lam[at(n, l, i, j, lt)] * x[at(n, l, m, j, qq)]);
                qbar[at(n, l, i, m, p)] -= k * s;
            }
        }
    }
    true
}

/// The forward over reverse of a solve: [`solve_rev`] on the base layout with its tangents
/// along `layout`'s blocks. `Λ` solves block by block: block 0 the base reverse, block `t`
/// `Q₀ᵀ·Λ_t = X̄_t − (Q_{t,0})ᵀ·Λ₀ − Σ κ·(Q_{t,p}ᵀ·Λ_{0,L'} + Q_{0,p}ᵀ·Λ_{t,L'})` lane by lane;
/// then `P̄`, `Q̄` by the product rule.
#[allow(clippy::too_many_arguments)]
fn solve_rev_tangent(
    n: usize, l: usize, lb: usize, base: &[(usize, usize, usize, f64)], q: &[f64], x: &[f64],
    xb: &[f64], qbar: &mut [f64], pbar: &mut [f64],
) -> bool {
    let nn = n * n;
    let tan = l / lb - 1;
    let Some(lu) = Lu::of(q, n, l, true) else {
        return false;
    };
    let mut lam = Buf::new(nn * l);
    let mut rhs = Buf::new(nn);
    // `Σ_m Q[m][i]·Λ[m][j]` of two lanes.
    let qt_lam = |qo: usize, lo: usize, lam: &[f64], i: usize, j: usize| -> f64 {
        (0..n).map(|m| q[at(n, l, m, i, qo)] * lam[at(n, l, m, j, lo)]).sum()
    };
    let lt_ = |blk: usize, i: usize| tl(lb, tan, blk, i);
    for blk in 0..=tan {
        for ll in (0..lb).rev() {
            for i in 0..n {
                for j in 0..n {
                    rhs[i * n + j] = xb[at(n, l, i, j, lt_(blk, ll))];
                }
            }
            for &(lt, p, qq, k) in base {
                if qq != ll {
                    continue;
                }
                let diag = p == 0 && lt == ll;
                for i in 0..n {
                    for j in 0..n {
                        let mut s = 0.0;
                        if blk == 0 {
                            if !diag {
                                s += qt_lam(p, lt, &lam, i, j);
                            }
                        } else {
                            // The tangent of `Q_pᵀ·Λ_lt`: `Q_{t,p}ᵀ·Λ_{0,lt} + Q_{0,p}ᵀ·Λ_{t,lt}`,
                            // the diagonal term's second half being the unknown itself.
                            s += qt_lam(lt_(blk, p), lt, &lam, i, j);
                            if !diag {
                                s += qt_lam(p, lt_(blk, lt), &lam, i, j);
                            }
                        }
                        rhs[i * n + j] -= k * s;
                    }
                }
            }
            lu.solve_cols(&mut rhs);
            for i in 0..n {
                for j in 0..n {
                    lam[at(n, l, i, j, lt_(blk, ll))] = rhs[i * n + j];
                }
            }
        }
    }
    for e in 0..nn * l {
        pbar[e] += lam[e];
    }
    for &(lt, p, qq, k) in base {
        for i in 0..n {
            for m in 0..n {
                let mut s0 = 0.0;
                for j in 0..n {
                    s0 += lam[at(n, l, i, j, lt)] * x[at(n, l, m, j, qq)];
                }
                qbar[at(n, l, i, m, p)] -= k * s0;
                for t in 1..=tan {
                    let mut st = 0.0;
                    for j in 0..n {
                        st += lam[at(n, l, i, j, lt_(t, lt))] * x[at(n, l, m, j, qq)]
                            + lam[at(n, l, i, j, lt)] * x[at(n, l, m, j, lt_(t, qq))];
                    }
                    qbar[at(n, l, i, m, lt_(t, p))] -= k * st;
                }
            }
        }
    }
    true
}

/// Record `op` of two `n×n` row-major matrices as one call (see [`MatSpec`]): the inputs' registers
/// as the call's arguments, the result as its outputs.
pub(crate) fn record_mat(op: MatOp, a: &[Tr], b: &[Tr], n: usize) -> Option<Vec<Tr>> {
    let spec = Arc::new(MatSpec { op, n });
    let inputs: Vec<f64> = a.iter().chain(b).map(|v| v.v).collect();
    let mut out = vec![0.0; n * n];
    // Only a singular solve fails here (the product always runs). The value path's Padé then
    // declines, but a recording cannot follow it: that decline depends on the values with no
    // guard, so the plan would replay it where the factorization is regular. Failing the
    // recording costs this subject the FD fallback at a singular point, never a wrong answer.
    if !spec.run(Layout::F64, &inputs, &mut out) {
        fail_here("a matrix call's record-time run failed");
        return None;
    }
    let id = rec(|r| {
        r.loops.push(CallKind::Mat(spec));
        (r.loops.len() - 1) as u32
    });
    for v in a.iter().chain(b) {
        let a = v.r as u32;
        rec(|r| r.code.push(Flat::LoopArg { a }));
    }
    rec(|r| r.code.push(Flat::Loop { id }));
    Some(
        out.iter()
            .enumerate()
            .map(|(k, &v)| {
                let r = node(None, |d| Flat::LoopOut { d, k: k as u32 });
                Tr::mk(v, r, true)
            })
            .collect(),
    )
}

#[cfg(test)]
#[path = "kernel_jit_matrix_tests.rs"]
mod tests;
