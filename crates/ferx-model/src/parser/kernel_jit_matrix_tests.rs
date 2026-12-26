//! The matrix calls against the dense entry-by-entry kernels they replaced (#3003), on those
//! kernels' own lane table: the supports' skips, the lanes and column solves run together and
//! the cached tables must change no bit of any result, at any layout, sweep or special value.
//! The one exception is a layout with both derivative lanes and tangent blocks, whose tangent
//! lanes sum the same terms in another order: those agree to round-off.

use super::*;

/// A matrix call as the dense kernels ran it before #3003 (the reference).
struct RefSpec {
    op: MatOp,
    n: usize,
}

/// The lane table of those kernels, in the order they summed it: the base layout's, then per
/// tangent block every base entry's `(t, 0)` and `(0, t)` halves.
fn ref_kappa(layout: Layout) -> Vec<(usize, usize, usize, f64)> {
    let base = kappa_base(layout);
    let (lb, tan) = (layout.base_lanes(), layout.tan as usize);
    let mut out = base.clone();
    for t in 1..=tan {
        for &(l, p, q, c) in &base {
            out.push((tl(lb, tan, t, l), tl(lb, tan, t, p), q, c));
            out.push((tl(lb, tan, t, l), p, tl(lb, tan, t, q), c));
        }
    }
    out
}

/// Lane `p` of entry `(i, j)` of a matrix stored entry by entry, `l` lanes each.
fn ref_at(n: usize, l: usize, i: usize, j: usize, p: usize) -> usize {
    (i * n + j) * l + p
}

/// `C[L] += κ·A[p]·B[q]` for every table entry: a product of lane-stacked matrices. The value
/// lane (`(0, 0, 0)`, first) accumulates in the value path's order (`ode::linear`'s
/// `accumulate`: `i`, then `k`, then `j`), and skips a zero factor only where it does — when
/// the row of `B` it multiplies is finite, so `0·∞ = NaN` reaches the result as it does there.
fn ref_mul_lanes(
    n: usize, l: usize, kap: &[(usize, usize, usize, f64)], a: &[f64], b: &[f64], c: &mut [f64],
) {
    // Per lane `q` and row `m` of `B`: whether every entry is finite.
    let row_finite: Vec<bool> = (0..l * n)
        .map(|e| {
            let (q, m) = (e / n, e % n);
            (0..n).all(|j| b[ref_at(n, l, m, j, q)].is_finite())
        })
        .collect();
    for &(ll, p, q, k) in kap {
        for i in 0..n {
            for m in 0..n {
                let aik = a[ref_at(n, l, i, m, p)];
                if aik == 0.0 && row_finite[q * n + m] {
                    continue;
                }
                // `k·aik` is `aik` itself at `k = 1`, so one form serves every entry.
                let s = k * aik;
                for j in 0..n {
                    c[ref_at(n, l, i, j, ll)] += s * b[ref_at(n, l, m, j, q)];
                }
            }
        }
    }
}

impl RefSpec {
    /// The call over `layout`: `inputs` the two matrices' lanes, entry by entry; `out` the
    /// result's.
    fn run(&self, layout: Layout, inputs: &[f64], out: &mut [f64]) -> bool {
        let (n, l) = (self.n, layout.lanes());
        let nn = n * n;
        let (a, b) = inputs.split_at(nn * l);
        out[..nn * l].fill(0.0);
        let kap = ref_kappa(layout);
        match self.op {
            MatOp::Mul => ref_mul_lanes(n, l, &kap, a, b, out),
            MatOp::Solve => {
                let Some(lu) = RefLu::of(a, n, l, 0) else {
                    return false;
                };
                // Lane by lane, in order: `Q₀·X_L = P_L − Σ_{(p,q)≠(0,L)} κ·Q_p·X_q`.
                let mut rhs = vec![0.0; nn];
                for ll in 0..l {
                    for i in 0..n {
                        for j in 0..n {
                            rhs[i * n + j] = b[ref_at(n, l, i, j, ll)];
                        }
                    }
                    for &(lt, p, q, k) in &kap {
                        if lt != ll || (p == 0 && q == ll) {
                            continue;
                        }
                        for i in 0..n {
                            for m in 0..n {
                                let qim = a[ref_at(n, l, i, m, p)];
                                if qim == 0.0 {
                                    continue;
                                }
                                for j in 0..n {
                                    rhs[i * n + j] -= k * qim * out[ref_at(n, l, m, j, q)];
                                }
                            }
                        }
                    }
                    let x = lu.solve_cols(&rhs);
                    for i in 0..n {
                        for j in 0..n {
                            out[ref_at(n, l, i, j, ll)] = x[i * n + j];
                        }
                    }
                }
            }
        }
        out[..nn * l].iter().all(|v| v.is_finite())
    }

    /// The reverse: `out_adj` the result's adjoints per seed, into `in_adj` per seed the two
    /// inputs'. Under [`Sweep::Reverse`] the adjoint of every lane of `layout`; under
    /// [`Sweep::TangentReverse`] (one seed) the base layout's reverse with its tangents along
    /// `layout`'s blocks.
    fn run_rev(
        &self, layout: Layout, sweep: Sweep, inputs: &[f64], seeds: usize, out_adj: &[f64],
        in_adj: &mut [f64],
    ) -> bool {
        // The curvature sweep of a first-order layout is the value layout's forward over reverse
        // along as many tangents: the same lanes.
        let (layout, sweep) = if sweep == Sweep::Curvature {
            (Layout { tan: layout.n as u8, ..Layout::F64 }, Sweep::TangentReverse)
        } else {
            (layout, sweep)
        };
        let (n, l) = (self.n, layout.lanes());
        let nn = n * n;
        let mut fwd = vec![0.0; nn * l];
        if self.op == MatOp::Solve && !self.run(layout, inputs, &mut fwd) {
            return false;
        }
        let (a, b) = inputs.split_at(nn * l);
        // The table the reverse transposes: every lane's (`Reverse`), or the base layout's with
        // the product rule over the tangent blocks (`TangentReverse`: the adjoint's block `t`
        // is its tangent `t`, so `Ā_{t,p}` gains `κ·(C̄_{t,L}·B_{0,q} + C̄_{0,L}·B_{t,q})`,
        // exactly `kappa(layout)` read with the adjoint in the tangent's place).
        let kap = match sweep {
            Sweep::Reverse | Sweep::TangentReverse => ref_kappa(layout),
            // Forwards (a tangent-rows forward runs a matrix call at one tangent per seed).
            // `Gradient` calls a matrix once per half, never as itself.
            Sweep::Forward
            | Sweep::TangentRows
            | Sweep::TangentReverseRows
            | Sweep::Curvature
            | Sweep::Gradient
            | Sweep::Taped
            | Sweep::FromTape(..)
            | Sweep::TapedRows
            | Sweep::FromTapeRows => return false,
        };
        let lb = layout.base_lanes();
        for sd in 0..seeds {
            let cb = &out_adj[sd * nn * l..(sd + 1) * nn * l];
            let ia = &mut in_adj[sd * 2 * nn * l..(sd + 1) * 2 * nn * l];
            let (abar, bbar) = ia.split_at_mut(nn * l);
            match self.op {
                MatOp::Mul => match sweep {
                    Sweep::TangentReverse => {
                        ref_mul_rev_tangent(n, l, lb, &kap, a, b, cb, abar, bbar)
                    }
                    _ => ref_mul_rev(n, l, &kap, a, b, cb, abar, bbar),
                },
                MatOp::Solve => {
                    let ok = match sweep {
                        Sweep::TangentReverse => {
                            ref_solve_rev_tangent(n, l, lb, layout, a, &fwd, cb, abar, bbar)
                        }
                        _ => ref_solve_rev(n, l, &kap, a, &fwd, cb, abar, bbar),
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

/// `Ā_p += κ·C̄_L·B_qᵀ`, `B̄_q += κ·A_pᵀ·C̄_L` over `kap`: the reverse of [`mul_lanes`].
#[allow(clippy::too_many_arguments)]
fn ref_mul_rev(
    n: usize, l: usize, kap: &[(usize, usize, usize, f64)], a: &[f64], b: &[f64], cb: &[f64],
    abar: &mut [f64], bbar: &mut [f64],
) {
    for &(ll, p, q, k) in kap {
        for i in 0..n {
            for j in 0..n {
                let c = k * cb[ref_at(n, l, i, j, ll)];
                if c == 0.0 {
                    continue;
                }
                for m in 0..n {
                    abar[ref_at(n, l, i, m, p)] += c * b[ref_at(n, l, m, j, q)];
                    bbar[ref_at(n, l, m, j, q)] += c * a[ref_at(n, l, i, m, p)];
                }
            }
        }
    }
}

/// The forward over reverse of a product: the base layout's [`mul_rev`] with its tangents.
/// Block `t` of an adjoint is its tangent along direction `t`; `Ā_{0,p} += κ·C̄_{0,L}·B_{0,q}`
/// and `Ā_{t,p} += κ·(C̄_{t,L}·B_{0,q} + C̄_{0,L}·B_{t,q})`, `B̄` alike.
#[allow(clippy::too_many_arguments)]
fn ref_mul_rev_tangent(
    n: usize, l: usize, lb: usize, kap: &[(usize, usize, usize, f64)], a: &[f64], b: &[f64],
    cb: &[f64], abar: &mut [f64], bbar: &mut [f64],
) {
    let tan = l / lb - 1;
    // The base table: the entries of `kap` inside block 0.
    let base: Vec<_> = kap.iter().copied().filter(|e| e.0 < lb).collect();
    for &(ll, p, q, k) in &base {
        for i in 0..n {
            for j in 0..n {
                for m in 0..n {
                    let (cv, av, bv) = (
                        cb[ref_at(n, l, i, j, ll)],
                        a[ref_at(n, l, i, m, p)],
                        b[ref_at(n, l, m, j, q)],
                    );
                    abar[ref_at(n, l, i, m, p)] += k * cv * bv;
                    bbar[ref_at(n, l, m, j, q)] += k * av * cv;
                    for t in 1..=tan {
                        let (tll, tp, tq) =
                            (tl(lb, tan, t, ll), tl(lb, tan, t, p), tl(lb, tan, t, q));
                        let (ct, at_, bt) = (
                            cb[ref_at(n, l, i, j, tll)],
                            a[ref_at(n, l, i, m, tp)],
                            b[ref_at(n, l, m, j, tq)],
                        );
                        abar[ref_at(n, l, i, m, tp)] += k * (ct * bv + cv * bt);
                        bbar[ref_at(n, l, m, j, tq)] += k * (at_ * cv + av * ct);
                    }
                }
            }
        }
    }
}

/// A dense LU (partial pivoting) of one lane of a lane-stacked matrix, through the value path's
/// own routines, for column solves and transposed ones.
struct RefLu {
    n: usize,
    f: Vec<f64>,
    piv: Vec<f64>,
}

impl RefLu {
    fn of(m: &[f64], n: usize, l: usize, lane: usize) -> Option<Self> {
        let mut f: Vec<f64> = (0..n * n).map(|e| m[e * l + lane]).collect();
        let mut piv = vec![0.0; crate::sens::linsolve::lu_piv_len::<f64>(n)];
        crate::sens::linsolve::lu_factor_in_place_g(&mut f, &mut piv, n).then_some(RefLu {
            n,
            f,
            piv,
        })
    }
    /// `Q⁻¹·R` for an `n×n` row-major `R`, column by column (the value path's order).
    fn solve_cols(&self, r: &[f64]) -> Vec<f64> {
        let n = self.n;
        let mut x = vec![0.0; n * n];
        let mut col = vec![0.0; n];
        for j in 0..n {
            for i in 0..n {
                col[i] = r[i * n + j];
            }
            crate::sens::linsolve::lu_solve_in_place_g(&self.f, &self.piv, n, &mut col);
            for i in 0..n {
                x[i * n + j] = col[i];
            }
        }
        x
    }
}

/// `Q⁻ᵀ·R` from a factorization of `Qᵀ` (the transposed solves of the reverse).
fn ref_transpose_lu(m: &[f64], n: usize, l: usize, lane: usize) -> Option<RefLu> {
    let t: Vec<f64> = (0..n * n)
        .map(|e| {
            let (i, j) = (e / n, e % n);
            m[(j * n + i) * l + lane]
        })
        .collect();
    let mut piv = vec![0.0; crate::sens::linsolve::lu_piv_len::<f64>(n)];
    let mut f = t;
    crate::sens::linsolve::lu_factor_in_place_g(&mut f, &mut piv, n).then_some(RefLu { n, f, piv })
}

/// The reverse of [`MatOp::Solve`]: with `X` known, the multipliers `Λ_L` of `Σ κ·Q_p·X_q = P_L`
/// solve the transposed system in decreasing lane order (`Q₀ᵀ·Λ_L = X̄_L − Σ κ·Q_pᵀ·Λ_{L'}`
/// over the equations `L' ≠ L` reading `X_L`), then `P̄_L = Λ_L` and `Q̄_p −= κ·Λ_{L'}·X_qᵀ`.
#[allow(clippy::too_many_arguments)]
fn ref_solve_rev(
    n: usize, l: usize, kap: &[(usize, usize, usize, f64)], q: &[f64], x: &[f64], xb: &[f64],
    qbar: &mut [f64], pbar: &mut [f64],
) -> bool {
    let nn = n * n;
    let Some(lu) = ref_transpose_lu(q, n, l, 0) else {
        return false;
    };
    let mut lam = vec![0.0; nn * l];
    let mut rhs = vec![0.0; nn];
    for ll in (0..l).rev() {
        for i in 0..n {
            for j in 0..n {
                rhs[i * n + j] = xb[ref_at(n, l, i, j, ll)];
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
                    for m in 0..n {
                        s += q[ref_at(n, l, m, i, p)] * lam[ref_at(n, l, m, j, lt)];
                    }
                    rhs[i * n + j] -= k * s;
                }
            }
        }
        let y = lu.solve_cols(&rhs);
        for i in 0..n {
            for j in 0..n {
                lam[ref_at(n, l, i, j, ll)] = y[i * n + j];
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
                for j in 0..n {
                    s += lam[ref_at(n, l, i, j, lt)] * x[ref_at(n, l, m, j, qq)];
                }
                qbar[ref_at(n, l, i, m, p)] -= k * s;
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
fn ref_solve_rev_tangent(
    n: usize, l: usize, lb: usize, layout: Layout, q: &[f64], x: &[f64], xb: &[f64],
    qbar: &mut [f64], pbar: &mut [f64],
) -> bool {
    let nn = n * n;
    let tan = l / lb - 1;
    let base = kappa_base(layout);
    let Some(lu) = ref_transpose_lu(q, n, l, 0) else {
        return false;
    };
    let mut lam = vec![0.0; nn * l];
    let mut rhs = vec![0.0; nn];
    // `Σ_m Q[m][i]·Λ[m][j]` of two lanes.
    let qt_lam = |qo: usize, lo: usize, lam: &[f64], i: usize, j: usize| -> f64 {
        (0..n).map(|m| q[ref_at(n, l, m, i, qo)] * lam[ref_at(n, l, m, j, lo)]).sum()
    };
    let lt_ = |blk: usize, i: usize| tl(lb, tan, blk, i);
    for blk in 0..=tan {
        for ll in (0..lb).rev() {
            for i in 0..n {
                for j in 0..n {
                    rhs[i * n + j] = xb[ref_at(n, l, i, j, lt_(blk, ll))];
                }
            }
            for &(lt, p, qq, k) in &base {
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
            let y = lu.solve_cols(&rhs);
            for i in 0..n {
                for j in 0..n {
                    lam[ref_at(n, l, i, j, lt_(blk, ll))] = y[i * n + j];
                }
            }
        }
    }
    for e in 0..nn * l {
        pbar[e] += lam[e];
    }
    for &(lt, p, qq, k) in &base {
        for i in 0..n {
            for m in 0..n {
                let mut s0 = 0.0;
                for j in 0..n {
                    s0 += lam[ref_at(n, l, i, j, lt)] * x[ref_at(n, l, m, j, qq)];
                }
                qbar[ref_at(n, l, i, m, p)] -= k * s0;
                for t in 1..=tan {
                    let mut st = 0.0;
                    for j in 0..n {
                        st += lam[ref_at(n, l, i, j, lt_(t, lt))] * x[ref_at(n, l, m, j, qq)]
                            + lam[ref_at(n, l, i, j, lt)] * x[ref_at(n, l, m, j, lt_(t, qq))];
                    }
                    qbar[ref_at(n, l, i, m, lt_(t, p))] -= k * st;
                }
            }
        }
    }
    true
}

/// A deterministic stream in `[-1, 1)`.
struct Lcg(u64);

impl Lcg {
    fn next(&mut self) -> f64 {
        self.0 = self.0.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        ((self.0 >> 11) as f64 / (1u64 << 53) as f64) * 2.0 - 1.0
    }
}

/// What a test matrix holds besides ordinary values.
#[derive(Clone, Copy, Debug, PartialEq)]
enum Special {
    None,
    /// `+∞` in one lane of an entry (a product's factor that is not finite).
    Inf,
    /// `NaN` in one lane of an entry (a row of `B` that is not finite).
    Nan,
}

/// A lane-stacked `n×n` matrix: on a compartmental (lower-triangular) support when
/// `triangular`, else dense, with entries zero in every lane, lanes zero, `−0`s, and the
/// diagonal's value lane moved by `boost` (a regular solve).
fn matrix(
    rng: &mut Lcg, n: usize, l: usize, triangular: bool, boost: f64, sp: Special,
) -> Vec<f64> {
    let mut m = vec![0.0; n * n * l];
    for i in 0..n {
        for j in 0..n {
            let off = (j > i && triangular) || (i != j && rng.next() < -0.4);
            for p in 0..l {
                let r = rng.next();
                let v = if off {
                    if r < 0.0 {
                        -0.0
                    } else {
                        0.0
                    }
                } else if r < -0.8 {
                    -0.0
                } else if r < -0.6 {
                    0.0
                } else {
                    rng.next()
                };
                m[(i * n + j) * l + p] = v + if i == j && p == 0 { boost } else { 0.0 };
            }
        }
    }
    let e = ((n / 2) * n + n / 3) * l + (l - 1);
    match sp {
        Special::None => {}
        Special::Inf => m[e] = f64::INFINITY,
        Special::Nan => m[e] = f64::NAN,
    }
    m
}

fn layouts() -> Vec<Layout> {
    let lay = |n, m, th, tan| Layout { n, m, th, wide: false, tan };
    vec![
        Layout::F64,
        lay(2, 0, false, 0),
        lay(4, 0, false, 0),
        // Past the literal lane counts.
        lay(11, 0, false, 0),
        lay(2, 3, false, 0),
        lay(2, 2, true, 0),
        lay(2, 3, false, 1),
        lay(1, 1, false, 2),
    ]
}

/// `a` and `b` compared bit for bit (a `NaN` must be the same `NaN`).
fn same_bits(a: &[f64], b: &[f64]) -> bool {
    a.len() == b.len() && a.iter().zip(b).all(|(x, y)| x.to_bits() == y.to_bits())
}

/// The largest difference of two finite results over their largest entry.
fn gap(a: &[f64], b: &[f64]) -> f64 {
    assert!(a.iter().chain(b).all(|v| v.is_finite()));
    let scale = b.iter().fold(0.0, |m: f64, v| m.max(v.abs())); // nan-ok: asserted finite above
    let diff = a.iter().zip(b).fold(0.0, |m: f64, (x, y)| m.max((x - y).abs())); // nan-ok: as above
    diff / scale.max(f64::MIN_POSITIVE)
}

/// Success and result of every call against the reference: the same bits, except that a layout
/// with both derivative lanes and tangent blocks agrees to round-off (worst measured
/// 3.3e-16 of the largest entry; the bound is 1e-13).
#[test]
fn matrix_calls_are_the_dense_kernels_bit_for_bit() {
    let mut rng = Lcg(3003);
    let (mut cases, mut bad) = (0, Vec::new());
    let (mut worst, mut reordered) = (0.0_f64, 0);
    for layout in layouts() {
        let l = layout.lanes();
        let exact = layout.tan == 0 || layout.n == 0;
        let mut same = |new: &[f64], old: &[f64]| {
            if exact || same_bits(new, old) {
                return same_bits(new, old);
            }
            reordered += 1;
            worst = worst.max(gap(new, old)); // nan-ok: `gap` asserts finite
            gap(new, old) < 1e-13
        };
        for n in [1, 3, 7, 65] {
            // Past one mask word only the plainest layouts (the cost is `n³`).
            if n > 64 && l > 3 {
                continue;
            }
            let nn = n * n;
            for op in [MatOp::Mul, MatOp::Solve] {
                for triangular in [true, false] {
                    for (sa, sb, sc) in [
                        (Special::None, Special::None, Special::None),
                        (Special::Inf, Special::None, Special::None),
                        (Special::None, Special::Nan, Special::None),
                        (Special::None, Special::None, Special::Inf),
                    ] {
                        let boost = if op == MatOp::Solve { 4.0 } else { 0.0 };
                        let mut inputs = matrix(&mut rng, n, l, triangular, boost, sa);
                        inputs.extend(matrix(&mut rng, n, l, triangular, 0.0, sb));
                        let (new, old) = (MatSpec { op, n, pattern: None }, RefSpec { op, n });
                        let tag = format!(
                            "{op:?} n={n} {layout:?} tri={triangular} {sa:?}/{sb:?}/{sc:?}"
                        );
                        let (mut o_new, mut o_old) = (vec![0.0; nn * l], vec![0.0; nn * l]);
                        let (r_new, r_old) = (
                            new.run(layout, two(&inputs), &mut o_new),
                            old.run(layout, &inputs, &mut o_old),
                        );
                        cases += 1;
                        // (A failed call's result is never read.)
                        if r_new != r_old || r_new && !same(&o_new, &o_old) {
                            bad.push(format!("forward {tag}: {r_new} vs {r_old}"));
                        }
                        // A plan reverses only a call whose forward ran.
                        if !r_new {
                            continue;
                        }
                        // Lists of more than this run's nonzeros, as another point's recording
                        // leaves them.
                        let mut wider = |m: &[f64]| -> Vec<f64> {
                            m.chunks_exact(l)
                                .map(|e| f64::from(e.iter().any(|v| *v != 0.0) || rng.next() < 0.3))
                                .collect()
                        };
                        let [a, b] = two(&inputs);
                        let (a, b) = (wider(a), wider(if op == MatOp::Mul { b } else { &o_new }));
                        let wide = MatSpec { op, n, pattern: Some(Pattern::of(&a, &b, n)) };
                        let mut o_wide = vec![0.0; nn * l];
                        assert!(wide.run(layout, two(&inputs), &mut o_wide));
                        if !same_bits(&o_wide, &o_new) {
                            bad.push(format!("forward {tag}: wider lists"));
                        }
                        let sweeps: &[(Sweep, usize)] = if layout.tan > 0 {
                            &[(Sweep::Reverse, 2), (Sweep::TangentReverse, 1)]
                        } else if layout.n > 0 && layout.m == 0 {
                            &[(Sweep::Reverse, 2), (Sweep::Curvature, 1)]
                        } else {
                            &[(Sweep::Reverse, 2)]
                        };
                        for &(sweep, seeds) in sweeps {
                            let mut out_adj = Vec::new();
                            for _ in 0..seeds {
                                out_adj.extend(matrix(&mut rng, n, l, false, 0.0, sc));
                            }
                            let (mut i_new, mut i_old) =
                                (vec![0.0; seeds * 2 * nn * l], vec![0.0; seeds * 2 * nn * l]);
                            let r_new = new.run_rev(
                                layout,
                                sweep,
                                two(&inputs),
                                &o_new,
                                seeds,
                                &out_adj,
                                &mut i_new,
                            );
                            let mut i_wide = vec![0.0; seeds * 2 * nn * l];
                            let r_wide = wide.run_rev(
                                layout,
                                sweep,
                                two(&inputs),
                                &o_new,
                                seeds,
                                &out_adj,
                                &mut i_wide,
                            );
                            if r_wide != r_new || r_new && !same_bits(&i_wide, &i_new) {
                                bad.push(format!("{sweep:?} {tag}: wider lists, {r_wide}"));
                            }
                            let r_old =
                                old.run_rev(layout, sweep, &inputs, seeds, &out_adj, &mut i_old);
                            cases += 1;
                            if r_new != r_old || r_new && !same(&i_new, &i_old) {
                                bad.push(format!("{sweep:?} {tag}: {r_new} vs {r_old}"));
                            }
                        }
                    }
                }
            }
        }
    }
    eprintln!("{reordered} reordered results, worst relative gap {worst:e}");
    assert!(reordered > 0, "no layout with derivative lanes and tangents was reached");
    assert!(bad.is_empty(), "{} of {cases} cases differ:\n{}", bad.len(), bad.join("\n"));
}

/// Zero entries are skipped at any size: a bidiagonal 65-state product and its reverse run the
/// multiply-adds of their supports, not the dense kernels'.
#[test]
fn a_matrix_past_one_mask_word_skips_its_zeros() {
    let n = 65;
    let chain: Vec<f64> =
        (0..n * n).map(|k| if k / n == k % n || k / n == k % n + 1 { 0.5 } else { 0.0 }).collect();
    let spec = MatSpec { op: MatOp::Mul, n, pattern: None };
    let inputs = [chain.clone(), chain.clone()].concat();
    let (mut out, mut adj) = (vec![0.0; n * n], vec![0.0; 2 * n * n]);
    MAT_TERMS.with(|c| c.set((0, 0)));
    assert!(spec.run(Layout::F64, two(&inputs), &mut out));
    assert!(spec.run_rev(Layout::F64, Sweep::Reverse, two(&inputs), &out, 1, &chain, &mut adj));
    let (run, dense) = MAT_TERMS.with(|c| c.get());
    // Rows and columns hold two entries, but the first row and the last column one. Forward,
    // column `m` of `A` meets row `m` of `B`: 2·1 + 63·2·2 + 1·2. Reverse, an adjoint entry
    // `(i, j)` meets column `j` and row `i`: 64·2² + 1² each.
    assert_eq!(run, 256 + 2 * 257, "of {dense}");
    assert_eq!(dense, 3 * (2 * n as u64 - 1) * n as u64);
}

/// A forward product meets the zeros it would skip when a factor is not finite: `A`'s `∞`
/// against an all-zero row of `B` is `NaN` and fails the call, as the dense kernel's does.
#[test]
fn a_nonfinite_factor_reaches_the_zeros_a_product_skips() {
    let (new, old) =
        (MatSpec { op: MatOp::Mul, n: 2, pattern: None }, RefSpec { op: MatOp::Mul, n: 2 });
    let inputs = [f64::INFINITY, 1.0, 0.0, 1.0, 0.0, 0.0, 1.0, 1.0];
    for swapped in [false, true] {
        let (a, b) = inputs.split_at(4);
        // The transposed product, whose `B` holds the `∞`.
        let t = |m: &[f64]| [m[0], m[2], m[1], m[3]];
        let inputs = if swapped { [t(b), t(a)].concat() } else { inputs.to_vec() };
        let (mut o_new, mut o_old) = ([0.0; 4], [0.0; 4]);
        assert!(!old.run(Layout::F64, &inputs, &mut o_old), "the dense kernel meets ∞·0");
        assert!(!new.run(Layout::F64, two(&inputs), &mut o_new), "swapped {swapped}: {o_new:?}");
    }
}

/// A non-finite adjoint reaches the entries a product's supports leave out: `∞·0` is `NaN`,
/// so with `C̄₀₁ = ∞`, `B`'s column 1 and `A`'s row 0 all zero, the reverse fails as the dense
/// kernel does. Skipping those zeros under a non-finite factor would return finite adjoints.
#[test]
fn a_nonfinite_adjoint_reaches_the_zeros_a_product_skips() {
    let (new, old) =
        (MatSpec { op: MatOp::Mul, n: 2, pattern: None }, RefSpec { op: MatOp::Mul, n: 2 });
    let inputs = [0.0, 0.0, 1.0, 1.0, /* B */ 1.0, 0.0, 1.0, 0.0];
    let out_adj = [0.0, f64::INFINITY, 0.0, 0.0];
    let (mut i_new, mut i_old) = ([0.0; 8], [0.0; 8]);
    let r_old = old.run_rev(Layout::F64, Sweep::Reverse, &inputs, 1, &out_adj, &mut i_old);
    let r_new =
        new.run_rev(Layout::F64, Sweep::Reverse, two(&inputs), &[], 1, &out_adj, &mut i_new);
    assert!(!r_old, "the dense kernel meets ∞·0");
    assert_eq!(r_new, r_old);
}

/// A recorded pattern decides only the time. A run whose factors hold the recording's zeros
/// takes the listed entries without looking for them; one with a nonzero the recording did not
/// see (in the value or only in a derivative lane) or a non-finite entry looks again. All
/// give the bits of the call without a pattern.
#[test]
fn a_recorded_pattern_is_checked_on_every_run_and_changes_no_bit() {
    let n = 5;
    let nn = n * n;
    // A chain's generator: the diagonal and the subdiagonal.
    let held = |k: usize| k / n == k % n || k / n == k % n + 1;
    let layout = Layout { n: 2, m: 0, th: false, wide: false, tan: 0 };
    let l = layout.lanes();
    let mut rng = Lcg(77);
    let mut factor = |boost: f64| {
        let mut m = vec![0.0; nn * l];
        for k in (0..nn).filter(|&k| held(k)) {
            m[k * l..(k + 1) * l].iter_mut().for_each(|v| *v = 0.5 + 0.4 * rng.next());
            m[k * l] += if k / n == k % n { boost } else { 0.0 };
        }
        m
    };
    for op in [MatOp::Mul, MatOp::Solve] {
        let boost = if op == MatOp::Solve { 4.0 } else { 0.0 };
        let base = [factor(boost), factor(0.0)].concat();
        let plain = MatSpec { op, n, pattern: None };
        let mut out = vec![0.0; nn * l];
        assert!(plain.run(layout, two(&base), &mut out));
        let values = |m: &[f64]| m.iter().step_by(l).copied().collect::<Vec<f64>>();
        let other = match op {
            MatOp::Mul => values(&base[nn * l..]),
            MatOp::Solve => values(&out),
        };
        let pattern = Some(Pattern::of(&values(&base[..nn * l]), &other, n));
        let listed = MatSpec { op, n, pattern };
        let adj = matrix(&mut Lcg(78), n, l, false, 0.0, Special::None);
        // Entry (0, n-1) of the first factor, which the recording saw as zero.
        let hole = (n - 1) * l;
        for (what, at, v) in [
            ("the recorded zeros", 0, base[0]),
            ("a value outside them", hole, 0.5),
            ("a derivative outside them", hole + 1, 0.5),
            ("an infinite entry", 0, f64::INFINITY),
        ] {
            let mut inputs = base.clone();
            inputs[at] = v;
            let (mut o_p, mut o_l) = (vec![0.0; nn * l], vec![0.0; nn * l]);
            let ok = plain.run(layout, two(&inputs), &mut o_p);
            SUPPORTS.with(|c| c.set(0));
            assert_eq!(listed.run(layout, two(&inputs), &mut o_l), ok, "{op:?}, {what}");
            let looked = SUPPORTS.with(|c| c.get());
            // A solve's forward reads no entries to skip.
            let admitted = op == MatOp::Solve || what == "the recorded zeros";
            assert_eq!(looked == 0, admitted, "{op:?}, {what}: {looked}");
            if !ok {
                continue;
            }
            assert!(same_bits(&o_l, &o_p), "{op:?}, {what}: forward");
            let (mut i_p, mut i_l) = (vec![0.0; 2 * nn * l], vec![0.0; 2 * nn * l]);
            let ok = plain.run_rev(layout, Sweep::Reverse, two(&inputs), &o_p, 1, &adj, &mut i_p);
            SUPPORTS.with(|c| c.set(0));
            let listed_ok =
                listed.run_rev(layout, Sweep::Reverse, two(&inputs), &o_l, 1, &adj, &mut i_l);
            assert_eq!(listed_ok, ok, "{op:?}, {what}");
            assert!(same_bits(&i_l, &i_p), "{op:?}, {what}: reverse");
            // A solve's solution fills in below the subdiagonal; its listed entries are the
            // recording's, so the reverse takes them too.
            let looked = SUPPORTS.with(|c| c.get());
            assert_eq!(looked == 0, what == "the recorded zeros", "{op:?}, {what}: {looked}");
        }
    }
}
