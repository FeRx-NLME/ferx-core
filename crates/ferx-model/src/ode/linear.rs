//! Exact propagation of a **linear time-invariant** `[odes]` segment (#852) — the ADVAN5
//! analogue.
//!
//! Inside one integration segment a certified-linear right-hand side is `du/dt = A·u + b`
//! with `A` and `b` constant: every PK parameter, infusion rate and zero-order input is fixed
//! between two break times, and the parser has proved the equations affine in the states
//! (`OdeSpec::linear_eligible`). Then
//!
//! ```text
//!   ⎡u(t+h)⎤          ⎛⎡A  b⎤  ⎞ ⎡u(t)⎤
//!   ⎣  1   ⎦  =  exp  ⎜⎣0  0⎦·h⎟ ⎣ 1  ⎦
//! ```
//!
//! exactly — the augmented form carries the constant input without ever inverting `A`, which
//! is singular whenever a compartment has no drain. So instead of stepping, the segment costs
//! one matrix exponential per distinct observation gap, with no stability limit (the stiff
//! eigenvalue of a fast liver compartment costs nothing) and an error at roundoff rather than
//! at `ode_reltol`.
//!
//! **Padé, never eigendecomposition.** `kernel_jit::linear` is Higham's (2005) scaling-and-squaring
//! with the degree-13 diagonal Padé approximant. A transit chain at one rate `KTR` is a
//! *defective* matrix — one Jordan block, whose `t·e^{−kt}` / `t²·e^{−kt}` terms are what makes
//! the absorption Erlang-shaped — and an eigendecomposition is singular or catastrophically
//! ill-conditioned there. Padé never diagonalizes, so a repeated eigenvalue is a non-event.
//!
//! **One implementation for the value and the gradient.** Both functions are generic over
//! [`PkNum`]: at `T = f64` they are the prediction, at `T = Dual2`/`Dual2` the exact `∂/∂(θ,η)`
//! and its second order, by the same `*_g<T: PkNum>` rule the closed forms follow. Every
//! branch — the squaring count, LU pivoting, the self-checks below — reads `PkNum::val`
//! only, so the dual run differentiates the very computation the `f64` run reports.

use super::solver::SolPointG;
use crate::math::PortableMath;
use crate::sens::num::NonRecRead;
use crate::sens::num::PkNum;

/// Degree-13 Padé numerator coefficients `b_0..b_13` (Higham 2005, Table 10.4 / eq. 10.33).
pub const PADE13: [f64; 14] = [
    64_764_752_532_480_000.0,
    32_382_376_266_240_000.0,
    7_771_770_303_897_600.0,
    1_187_353_796_428_800.0,
    129_060_195_264_000.0,
    10_559_470_521_600.0,
    670_442_572_800.0,
    33_522_128_640.0,
    1_323_241_920.0,
    40_840_800.0,
    960_960.0,
    16_380.0,
    182.0,
    1.0,
];

/// `θ_13`: the largest `‖A‖₁` for which the degree-13 approximant meets unit roundoff in IEEE
/// double without scaling (Higham 2005, Table 2.3).
const THETA13: f64 = 5.371_920_351_148_152;

/// Upper bound on the number of squarings. `‖A‖₁ = θ₁₃·2⁶⁴` is far beyond any segment a PK
/// timeline produces (a rate of 1e6/h over 1e9 h); past it the input is treated as diverged
/// rather than looping on an `inf` norm — the same hang the markov `expm` guards against.
const MAX_SQUARINGS: u32 = 64;

/// The halvings that bring a norm under `θ₁₃`; `None` when it is not finite or needs more than
/// [`MAX_SQUARINGS`].
pub fn squarings(norm: f64) -> Option<usize> {
    // `⌈log₂ x⌉` off the exponent of `x > 1`, one more unless `x` is that power of two.
    let bits = (norm / THETA13).max(1.0).to_bits();
    let s = (bits >> 52) as usize - 1023 + usize::from(bits << 12 != 0);
    (norm.is_finite() && s <= MAX_SQUARINGS as usize).then_some(s)
}

/// Matrix exponential `exp(A)` of the row-major `n×n` matrix `a`: [`RecHooks::linear_flow`]
/// from every unit vector over one unit of time.
///
/// [`RecHooks::linear_flow`]: crate::sens::num::RecHooks::linear_flow
pub fn expm_g<T: PkNum>(a: &[T], n: usize) -> Option<Vec<T>> {
    debug_assert_eq!(a.len(), n * n, "expm_g: matrix must be n×n row-major");
    let k = |x: bool| T::from_f64(f64::from(u8::from(x)));
    let units: Vec<T> = (0..n * n).map(|x| k(x / n == x % n)).collect();
    let from: Vec<_> = (0..n).map(|i| Some(i as u16)).collect();
    // State `i` from start `j` is entry `(i, j)`.
    let cols = T::linear_flow(a, &vec![k(false); n], &units, &from, &vec![k(true); n])?;
    Some((0..n * n).map(|x| cols[x % n * n + x / n]).collect())
}

/// Relative tolerance of the per-segment self-checks in [`linear_segment_g`].
///
/// The checks compare the right-hand side evaluated directly against `A·u + b` reassembled
/// from the extracted columns. For an affine RHS the two differ only by the rounding of an
/// `n`-term sum — measured below 1e-15 relative on every fixture in this module's tests — so
/// `1e-9` sits six orders above the honest discrepancy and far below any real nonlinearity
/// or time dependence (a forcing switching on, a saturable term), which moves the RHS by
/// O(1) relative.
const SELF_CHECK_RTOL: f64 = 1e-9;

/// Propagate one segment `(t_span.0, t_span.1]` of a **linear time-invariant** RHS exactly,
/// returning the state at every `saveat` time and every `interp_at` time — the same
/// `(hard, soft)` contract as the stepping drivers, so a caller cannot tell which produced it.
///
/// `A` and `b` are read off the RHS itself at the segment midpoint: `b = f(0)` and column `j`
/// of `A` is `(f(s·e_j) − b)/s`, with `s` a power of two 2^20 above the forcing and the entry
/// state (values and derivative components). That keeps the dynamics in one place — the parser-built RHS, with
/// its infusion and zero-order wrapping — instead of a second symbolic copy of the model that
/// could drift from it.
///
/// Returns `None` — and the caller integrates the segment instead — when the extracted system
/// fails to reproduce the RHS at the entry state at two interior times, or at any state the
/// propagation reaches. That catches a segment whose forcing switches inside the span, or an
/// RHS that is not actually affine (an `OdeMethod::Linear` handed to a public `solve_ode*`
/// entry point with a closure the parser never saw). It is a backstop, not the certification:
/// the parser's structural classifier is what decides a model is linear, because a saturable
/// term whose `Km` is far above every state it reaches is affine to rounding at every checked
/// point — and then the exact answer is the right one to that same precision.
pub fn linear_segment_g<T: PkNum>(
    rhs: &crate::ode::solver::RhsG<'_, T>, u0: &[T], t_span: (f64, f64), params: &[T],
    saveat: &[f64], interp_at: &[f64],
) -> Option<(Vec<SolPointG<T>>, Vec<SolPointG<T>>)> {
    with_workspace(|ws: &mut LinWs<T>| segment_in(ws, rhs, u0, t_span, params, saveat, interp_at))
}

/// The spectral form of a segment's generator `A` (n×n, row-major): its eigenvalues `λ_i`
/// and Sylvester projectors `P_i = Π_{j≠i} (A − λ_j I)/(λ_i − λ_j)`, so that
/// `exp(A·h) = Σ_i e^{λ_i h} P_i` and `∫_0^h exp(A·s) ds = Σ_i φ(λ_i, h) P_i` with
/// `φ(λ, h) = (e^{λh} − 1)/λ`. Exact for a diagonalisable `A` with distinct eigenvalues,
/// in every number type: each eigenvalue holds the eigensolver's value (an acyclic
/// compartment's diagonal, exactly) and the exact implicit derivatives of its eigenpair
/// ([`spectral_of`]).
pub(super) struct Spectral<T> {
    pub(super) lambda: Vec<T>,
    /// `P_i` row-major, `n·n` each, concatenated.
    pub(super) proj: Vec<T>,
}

/// Relative eigenvalue separation below which the projectors' `1/(λ_i − λ_j)` amplifies
/// rounding past what Padé would deliver: a repeated or near-repeated eigenvalue (a
/// transit chain at one rate, `KA = CL/V`) takes the Padé path, which needs no
/// diagonalisation. A numerical-validity bound, checked again on the result below.
const SPECTRAL_MIN_REL_GAP: f64 = 1e-4;

/// Largest projector entry the spectral path accepts (see `spectral_of`).
const SPECTRAL_MAX_KAPPA: f64 = 32.0;
/// The projectors must reproduce `I = Σ P_i` and `A = Σ λ_i P_i` to this relative accuracy
/// (values and jets), or the segment takes Padé.
const SPECTRAL_CHECK_RTOL: f64 = 1e-11;
/// Chord steps for an eigenvalue's jets ([`spectral_of`]): each makes one more derivative
/// order exact, and the crate's deepest number type (the covariance step's nested dual)
/// carries four.
const SPECTRAL_JET_STEPS: usize = 5;

#[cfg(any(test, feature = "test-support"))]
thread_local! {
    /// Test switch: propagate every segment by Padé, as before the spectral path.
    pub static SPECTRAL_OFF: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
    /// Segments the spectral path propagated on this thread.
    pub static SPECTRAL_HITS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
    /// The coupling graph each `spectral` call on this thread built, as its reachability
    /// `downstream(present, n)`, tagged `true` for a plan recording
    /// (`parser::kernel_jit::Tr`) and `false` for `f64`; other number types are not
    /// recorded. Reachability is what `spectral_of` reads `A`'s structural zeros through
    /// (its blocks, its acyclic compartments and its projectors' support), so equal entries
    /// mean the recording and the `f64` objective built the same construction (#2761 row 5).
    pub static SPECTRAL_GRAPHS: std::cell::RefCell<Vec<(bool, [u8; 6])>> =
        const { std::cell::RefCell::new(Vec::new()) };
}

#[inline]
fn spectral_enabled() -> bool {
    #[cfg(any(test, feature = "test-support"))]
    {
        !SPECTRAL_OFF.with(|c| c.get())
    }
    #[cfg(not(any(test, feature = "test-support")))]
    {
        true
    }
}

/// The coupling graph as `spectral` reads it: entry `r·n + c` is an edge unless it is a
/// structural zero — value 0 and no derivative
/// ([`crate::sens::linsolve::structural_zero`], the convention the Padé kernels skip on). A
/// rate whose value sits at 0 while it carries a jet is an edge: its derivative couples the
/// compartments even where its value does not.
fn coupling<T: PkNum>(a: &[T]) -> u64 {
    a.iter().enumerate().fold(0u64, |m, (i, x)| {
        if crate::sens::linsolve::structural_zero(*x) {
            m
        } else {
            m | (1 << i)
        }
    })
}

/// Test seam ([`SPECTRAL_GRAPHS`]): the graph of every matrix put to the spectral form, a
/// kept analysis's included.
#[cfg(any(test, feature = "test-support"))]
fn note_graph<T: PkNum>(a: &[T], n: usize) {
    if n == 0 || n > 6 {
        return;
    }
    let ty = std::any::type_name::<T>();
    let recorded = ty.ends_with("kernel_jit::Tr");
    if recorded || ty == "f64" {
        let down = downstream(coupling(a), n);
        SPECTRAL_GRAPHS.with(|g| g.borrow_mut().push((recorded, down)));
    }
}

pub(super) fn spectral<T: PkNum>(a: &[T], n: usize) -> Option<Spectral<T>> {
    if n == 0 || n > 6 {
        return None;
    }
    let present = coupling(a);
    // The analysis runs on `A`'s values ([`spectral_analysis`]), as a host call: a recording
    // type (#2786) runs it again on every evaluation and re-checks its decisions there.
    let mut args: Vec<T> = a[..n * n].to_vec();
    args.push(T::from_f64(n as f64));
    args.push(T::from_f64(present as f64));
    let out = T::host(crate::sens::num::HostFn::Spectral, &args);
    if out[0].br_value() != 1.0 {
        return None;
    }
    spectral_of(a, n, &out)
}

/// The `f64` half of the spectral form — every decision and every quantity read off `A`'s
/// values (`args = [A (n·n), n, present]`) — into `out`, laid out as `SpectralLayout`: `ok`
/// (`1` when the spectral path applies, else `0` and nothing more), the eigenvalues, each one's
/// diagonal compartment (`−1` when it is not a diagonal), each projector's support masks, the
/// `f64` projectors, and per non-diagonal eigenvalue the chord system's `v₀` and `J₀⁻¹`.
pub fn spectral_analysis(args: &[f64], out: &mut Vec<f64>) {
    out.clear();
    let n = args[args.len() - 2] as usize;
    let present = args[args.len() - 1] as u64;
    let vals = &args[..n * n];
    match spectral_f64(vals, n, present) {
        None => out.push(0.0),
        Some(an) => {
            out.push(1.0);
            out.extend_from_slice(&an.lam);
            out.extend(an.exact.iter().map(|e| e.map_or(-1.0, |i| i as f64)));
            out.extend(an.masks.iter().flat_map(|&(r, c)| [r as f64, c as f64]));
            out.extend_from_slice(&an.pf);
            out.extend_from_slice(&an.v0);
            out.extend_from_slice(&an.jinv);
        }
    }
}

/// Where [`spectral_analysis`]'s outputs sit for an `n`-state generator.
struct SpectralLayout {
    n: usize,
}

impl SpectralLayout {
    fn lam(&self, k: usize) -> usize {
        1 + k
    }
    fn exact(&self, k: usize) -> usize {
        1 + self.n + k
    }
    fn mask(&self, k: usize) -> (usize, usize) {
        (1 + 2 * self.n + 2 * k, 2 + 2 * self.n + 2 * k)
    }
    fn pf(&self, i: usize) -> usize {
        1 + 4 * self.n + i
    }
    fn v0(&self, k: usize, r: usize) -> usize {
        1 + 4 * self.n + self.n * self.n * self.n + k * self.n + r
    }
    fn jinv(&self, k: usize, r: usize, c: usize) -> usize {
        let m = self.n + 1;
        1 + 4 * self.n + self.n * self.n * self.n + self.n * self.n + k * m * m + r * m + c
    }
}

/// [`spectral_analysis`]'s result.
struct SpectralF64 {
    lam: Vec<f64>,
    exact: Vec<Option<usize>>,
    masks: Vec<(u8, u8)>,
    pf: Vec<f64>,
    /// `v₀` per eigenvalue (`n` each; zeros for a diagonal one).
    v0: Vec<f64>,
    /// `J₀⁻¹` per eigenvalue (`(n+1)²` each, row-major; zeros for a diagonal one).
    jinv: Vec<f64>,
}

/// The eigenvalues of `[[a, b], [c, d]]`, when real, in a fixed order (the larger first when the
/// trace is positive, else the smaller): the larger-magnitude root from the stable sum
/// `m ± √disc`, the other from the determinant over it, so neither cancels. `None` for a
/// complex pair or a non-finite result.
fn eigenvalues_2x2(a: f64, b: f64, c: f64, d: f64) -> Option<(f64, f64)> {
    let m = 0.5 * (a + d);
    let h = 0.5 * (a - d);
    let disc = h * h + b * c;
    if !(disc > 0.0) {
        return None;
    }
    let s = disc.sqrt();
    let q = if m >= 0.0 { m + s } else { m - s };
    let det = a * d - b * c;
    let r = if q != 0.0 { det / q } else { return None };
    (q.is_finite() && r.is_finite()).then_some((q, r))
}

/// Whether two compartments that sit on no cycle of `A`'s coupling graph have (nearly) the same
/// diagonal. Such a compartment is a 1×1 diagonal block of `A`'s block-triangular form, so its
/// diagonal *is* an eigenvalue, exactly: a transit chain at one rate shows its repeated
/// eigenvalue here, without the eigensolve [`spectral_of`] would run only to decline it
/// (measured: that eigensolve made an all-declined transit fit 3% slower than Padé alone). The
/// gap is relative to the larger of the two diagonals, at most the spectral radius
/// `spectral_of` measures against, so this declines nothing `spectral_of` would accept.
fn repeated_singleton_eigenvalue(vals: &[f64], present: u64, n: usize) -> bool {
    let close = |x: f64, y: f64| (x - y).abs() <= SPECTRAL_MIN_REL_GAP * x.abs().max(y.abs());
    // Only a pair of close diagonals can decline, so the coupling graph is walked only for one.
    if !(0..n).any(|i| (i + 1..n).any(|j| close(vals[i * n + i], vals[j * n + j]))) {
        return false;
    }
    let acyclic = acyclic_mask(present, n);
    let mut diag = [0.0_f64; 6];
    let mut m = 0;
    for i in (0..n).filter(|&i| acyclic & (1 << i) != 0) {
        diag[m] = vals[i * n + i];
        m += 1;
    }
    (0..m).any(|i| (i + 1..m).any(|j| close(diag[i], diag[j])))
}

/// `down[i]`: the compartments `i` reaches along `A`'s nonzero couplings, itself included
/// (Warshall over row bitmasks, `n ≤ 6`). Amount flows from column `c` to row `r` where
/// `A_rc ≠ 0`, so `r ∈ down[c]` is the reachability every power of `A` — and every function of
/// it, `exp(A·t)` and each projector included — is supported on.
fn downstream(present: u64, n: usize) -> [u8; 6] {
    let mut reach = [0u8; 6];
    for r in 0..n {
        for c in 0..n {
            if r != c && present & (1 << (r * n + c)) != 0 {
                reach[c] |= 1 << r;
            }
        }
    }
    for k in 0..n {
        for i in 0..n {
            if reach[i] & (1 << k) != 0 {
                reach[i] |= reach[k];
            }
        }
    }
    for (i, r) in reach.iter_mut().enumerate().take(n) {
        *r |= 1 << i;
    }
    reach
}

/// Bit `i` set when compartment `i` sits on no cycle of `A`'s coupling graph: a 1×1 block of
/// `A`'s block-triangular form, whose diagonal is therefore an eigenvalue, exactly.
fn acyclic_mask(present: u64, n: usize) -> u8 {
    let down = downstream(present, n);
    (0..n).fold(0u8, |m, i| {
        let cyclic = (0..n).any(|j| j != i && down[i] & (1 << j) != 0 && down[j] & (1 << i) != 0);
        if cyclic {
            m
        } else {
            m | (1 << i)
        }
    })
}

/// The Sylvester projectors `P_i = Π_{j≠i} (A − λ_j I)/(λ_i − λ_j)`, row-major and
/// concatenated. One body for the `f64` decision and the `T` result, so the `T` projectors'
/// values are the `f64` ones bit for bit: the same operations on the same values.
fn projectors<U: PkNum>(a: &[U], lambda: &[U], masks: &[(u8, u8)], n: usize) -> Vec<U> {
    let zero = U::from_f64(0.0);
    let one = U::from_f64(1.0);
    let mut proj = vec![zero; n * n * n];
    let mut tmp = vec![zero; n * n];
    for i in 0..n {
        let p = &mut proj[i * n * n..(i + 1) * n * n];
        for d in 0..n {
            p[d * n + d] = one;
        }
        for j in 0..n {
            if j == i {
                continue;
            }
            let inv = one / (lambda[i] - lambda[j]);
            // p ← p·(A − λ_j I)·inv
            for r in 0..n {
                for col in 0..n {
                    let mut s = zero;
                    for l in 0..n {
                        let alc =
                            if l == col { a[l * n + col] - lambda[j] } else { a[l * n + col] };
                        s = s + p[r * n + l] * alc;
                    }
                    tmp[r * n + col] = s * inv;
                }
            }
            p.copy_from_slice(&tmp);
        }
        // Exact structural zeros, which the products above leave as rounding residue.
        let (rows, cols) = masks[i];
        for r in 0..n {
            for c in 0..n {
                if rows & (1 << r) == 0 || cols & (1 << c) == 0 {
                    p[r * n + c] = zero;
                }
            }
        }
    }
    proj
}

/// `A`'s spectral form, or `None` (the segment takes Padé). Decided in `f64` on `A`'s values
/// and its coupling graph (`present`: every entry but a structural zero): the eigenvalues,
/// the projectors' size and the identities they must reproduce never read a jet, so a
/// declined segment records nothing on a tape, and `f64` and every dual or tape type take the
/// same decision — unless an entry's value is 0 while it carries a derivative, which is an
/// edge for the dual run and not for the `f64` one.
fn spectral_f64(vals: &[f64], n: usize, present: u64) -> Option<SpectralF64> {
    // A host analysis runs before a compiled plan's guards are read, so it must end on any
    // input: nalgebra's Schur iteration has no cap and never converges on a `NaN`/`inf`.
    if vals.iter().any(|x| !x.is_finite()) {
        return None;
    }
    if repeated_singleton_eigenvalue(vals, present, n) {
        return None;
    }
    let scale = vals.iter().fold(0.0_f64, |s, x| s.max(x.abs())).max(1e-300);
    // Each eigenvalue belongs to one diagonal block of `A`'s block-triangular form: a strongly
    // connected set of compartments, and `A`'s spectrum is the union of the blocks' — so the
    // blocks are solved alone, never `A` whole. An acyclic compartment is a 1×1 block, its
    // diagonal an eigenvalue exactly: using the exact bits makes `A − λI` zero that
    // compartment's row (measured: a depot decayed to 1e-6 of its dose otherwise read 5.5e-10
    // off, the other modes leaking `ε·‖x‖` into it). A 2×2 block has a closed form
    // ([`eigenvalues_2x2`]); a larger one goes to the eigensolver, which sees a block and not
    // the whole matrix. The block fixes the projector's support — rows downstream of it,
    // columns upstream — which the products then keep as exact zeros rather than rounding
    // residue. (Entries a projector's support does include can still carry the modes'
    // algebraic cancellation: a stiff chain's `∂²u₁/∂k₂²`, exactly 0, reads ~1e-12 through
    // mode 0's `(A − λ₂I)/(λ₀ − λ₂)`.) `exact[k]`: the compartment eigenvalue `k` is the
    // diagonal of.
    //
    // The eigenvalues come in block order — the coupling graph's, fixed by the model — rather
    // than by value: two that cross as the parameters move keep their indices, so every
    // per-mode decision (`exact`, the masks) is the same at both points and a compiled plan's
    // checks on them hold (#2786).
    let down = downstream(present, n);
    let mut lam_f: Vec<f64> = Vec::with_capacity(n);
    let mut exact: Vec<Option<usize>> = Vec::with_capacity(n);
    let mut block: Vec<u8> = Vec::with_capacity(n);
    let mut done = 0u8;
    for i in 0..n {
        if done & (1 << i) != 0 {
            continue;
        }
        let scc = (0..n).fold(0u8, |m, j| {
            if down[i] & (1 << j) != 0 && down[j] & (1 << i) != 0 {
                m | (1 << j)
            } else {
                m
            }
        });
        done |= scc;
        let members: Vec<usize> = (0..n).filter(|&j| scc & (1 << j) != 0).collect();
        match members.len() {
            1 => {
                lam_f.push(vals[i * n + i]);
                exact.push(Some(i));
                block.push(scc);
            }
            2 => {
                let (p, q) = (members[0], members[1]);
                let (l0, l1) = eigenvalues_2x2(
                    vals[p * n + p],
                    vals[p * n + q],
                    vals[q * n + p],
                    vals[q * n + q],
                )?;
                for l in [l0, l1] {
                    lam_f.push(l);
                    exact.push(None);
                    block.push(scc);
                }
            }
            _ => {
                let sub =
                    nalgebra::DMatrix::<f64>::from_fn(members.len(), members.len(), |r, c| {
                        vals[members[r] * n + members[c]]
                    });
                for z in sub.complex_eigenvalues().iter() {
                    if !(z.re.is_finite() && z.im.is_finite()) || z.im.abs() > 1e-12 * scale {
                        return None;
                    }
                    lam_f.push(z.re);
                    exact.push(None);
                    block.push(scc);
                }
            }
        }
    }
    if lam_f.len() != n || !lam_f.iter().all(|l| l.is_finite()) {
        return None;
    }
    let lmax = lam_f.iter().fold(0.0_f64, |s, x| s.max(x.abs())).max(scale * 1e-12);
    let mut sorted = lam_f.clone();
    sorted.sort_by(|x, y| x.total_cmp(y));
    for w in sorted.windows(2) {
        if (w[1] - w[0]).abs() < SPECTRAL_MIN_REL_GAP * lmax {
            return None;
        }
    }
    let masks: Vec<(u8, u8)> = (0..n)
        .map(|k| {
            let b = block[k];
            let rows = (0..n).filter(|&s| b & (1 << s) != 0).fold(0u8, |m, s| m | down[s]);
            let cols = (0..n).fold(0u8, |m, c| if down[c] & b != 0 { m | (1 << c) } else { m });
            (rows, cols)
        })
        .collect();
    let pf = projectors(vals, &lam_f, &masks, n);
    // The projectors' size bounds how much they amplify rounding (×κ in values, ×κ² in a
    // second-order jet); Padé's error does not depend on it. A compartmental generator has
    // κ ≈ 1 (measured 0.88–1.27 on 2- and 3-state models); a transit chain is strongly
    // non-normal (94 to 1.9e5 on a 5-state one, whose order-2 jets then sat 1.2e-10 off
    // Padé's against 6.8e-12), so past `SPECTRAL_MAX_KAPPA` the segment takes Padé. A
    // non-finite entry declines too (`f64::max` would drop a NaN).
    if !pf.iter().all(|x| x.is_finite()) {
        return None;
    }
    let kappa = pf.iter().fold(0.0_f64, |m, x| m.max(x.abs()));
    if !(kappa <= SPECTRAL_MAX_KAPPA) {
        return None;
    }
    // Validity: Σ P_i = I and Σ λ_i P_i = A.
    for r in 0..n {
        for col in 0..n {
            let (mut sp, mut sa) = (0.0, 0.0);
            for i in 0..n {
                let pij = pf[i * n * n + r * n + col];
                sp += pij;
                sa += lam_f[i] * pij;
            }
            let id = if r == col { 1.0 } else { 0.0 };
            if !((sp - id).abs() <= SPECTRAL_CHECK_RTOL
                && (sa - vals[r * n + col]).abs() <= SPECTRAL_CHECK_RTOL * scale)
            {
                return None;
            }
        }
    }
    let m = n + 1;
    let mut v0s = vec![0.0; n * n];
    let mut jinvs = vec![0.0; n * m * m];
    for (k, &l0) in lam_f.iter().enumerate() {
        if exact[k].is_some() {
            continue;
        }
        let pk = &pf[k * n * n..(k + 1) * n * n];
        let col = (0..n)
            .max_by(|&x, &y| {
                let nx: f64 = (0..n).map(|r| pk[r * n + x] * pk[r * n + x]).sum();
                let ny: f64 = (0..n).map(|r| pk[r * n + y] * pk[r * n + y]).sum();
                nx.total_cmp(&ny)
            })
            .unwrap_or(0);
        let norm = (0..n).map(|r| pk[r * n + col].powi(2)).sum::<f64>().sqrt();
        if !(norm > 0.0 && norm.is_finite()) {
            return None;
        }
        let v0: Vec<f64> = (0..n).map(|r| pk[r * n + col] / norm).collect();
        let jac = nalgebra::DMatrix::<f64>::from_fn(m, m, |r, c| match (r < n, c < n) {
            (true, true) => vals[r * n + c] - if r == c { l0 } else { 0.0 },
            (true, false) => -v0[r],
            (false, true) => v0[c],
            (false, false) => 0.0,
        });
        let jinv = jac.try_inverse()?;
        if !jinv.iter().all(|x| x.is_finite()) {
            return None;
        }
        v0s[k * n..(k + 1) * n].copy_from_slice(&v0);
        for r in 0..m {
            for c in 0..m {
                jinvs[k * m * m + r * m + c] = jinv[(r, c)];
            }
        }
    }
    Some(SpectralF64 { lam: lam_f, exact, masks, pf, v0: v0s, jinv: jinvs })
}

/// The spectral form in `T` from [`spectral_analysis`]'s outputs `out` (each a `T`: a
/// constant, or a recording type's host-call result). The eigenvalue of an acyclic
/// compartment is its diagonal, exact in value and in every jet; any other carries the
/// analysis's value and the exact implicit derivatives of its eigenpair: each eigenpair
/// `(λ, v)` solves `(A − λI)v = 0, v₀ᵀv = 1`, with `v₀` the `f64` eigenvector (`P_k`'s largest
/// column). A chord step `z ← z − J₀⁻¹F(z)`, with `J₀` that system's exact `f64` Jacobian at
/// the eigensolver's `(λ, v₀)`, makes one more derivative order exact; its value part is
/// dropped ([`PkNum::value_only`]), so `λ` keeps the eigensolver's value bit for bit. No
/// characteristic polynomial is formed: its coefficients cancel on a stiff spectrum (rates
/// 10, 0.5, 0.005 left the slowest eigenvalue's jets 4e-9 off Padé).
fn spectral_of<T: PkNum>(a: &[T], n: usize, out: &[T]) -> Option<Spectral<T>> {
    let lay = SpectralLayout { n };
    let exact: Vec<Option<usize>> = (0..n)
        .map(|k| {
            let e = out[lay.exact(k)].br_value();
            (e >= 0.0).then_some(e as usize)
        })
        .collect();
    let masks: Vec<(u8, u8)> = (0..n)
        .map(|k| {
            let (r, c) = lay.mask(k);
            (out[r].br_value() as u8, out[c].br_value() as u8)
        })
        .collect();
    if a.iter().all(|x| x.is_constant()) {
        return Some(Spectral {
            lambda: (0..n).map(|k| out[lay.lam(k)]).collect(),
            proj: (0..n * n * n).map(|i| out[lay.pf(i)]).collect(),
        });
    }
    let zero = T::from_f64(0.0);
    let one = T::from_f64(1.0);
    let m = n + 1;
    let mut lambda: Vec<T> = Vec::with_capacity(n);
    let mut v: Vec<T> = vec![zero; n];
    let mut fz: Vec<T> = vec![zero; m];
    for k in 0..n {
        if let Some(i) = exact[k] {
            // The diagonal itself: exact in value and in every jet.
            lambda.push(a[i * n + i]);
            continue;
        }
        for (r, vi) in v.iter_mut().enumerate() {
            *vi = out[lay.v0(k, r)];
        }
        let mut l = out[lay.lam(k)];
        // Step `s` is gated at order `s` (`RecHooks::order_gate`): a recording's compiled
        // variant runs the steps its order needs (a reverse one more), a value forward none.
        for step in 1..=SPECTRAL_JET_STEPS {
            for r in 0..n {
                let mut acc = zero - l * v[r];
                for c in 0..n {
                    acc = acc + a[r * n + c] * v[c];
                }
                fz[r] = acc;
            }
            let mut dot = zero - one;
            for c in 0..n {
                dot = dot + out[lay.v0(k, c)] * v[c];
            }
            fz[n] = dot;
            for r in 0..m {
                let mut d = zero;
                for c in 0..m {
                    d = d + out[lay.jinv(k, r, c)] * fz[c];
                }
                let d = d - d.value_only();
                let g = step as u8;
                if r < n {
                    v[r] = T::order_gate(g, v[r], v[r] - d);
                } else {
                    l = T::order_gate(g, l, l - d);
                }
            }
        }
        lambda.push(l);
    }
    let proj = projectors(a, &lambda, &masks, n);
    Some(Spectral { lambda, proj })
}

/// `1/j` for `j < 48`, so the series below divides by no runtime value.
const RECIP: [f64; 48] = {
    let mut r = [0.0; 48];
    let mut j = 1;
    while j < 48 {
        r[j] = 1.0 / j as f64;
        j += 1;
    }
    r
};

/// The order-`m` derivative of `g(z) = (e^z − 1)/z` alone (`m ≤ 4`): what a compiled plan's or a
/// recording's `ExpRel(m)` reads — one accumulator, where [`exprel_derivs`] carries five — and
/// the same bits as [`exprel_derivs`]`(z, 4)[m]`.
pub fn exprel_k(z: f64, m: usize) -> f64 {
    debug_assert!(m <= 4);
    // Order 0's closed form `expm1(z)/z` cancels nowhere (`expm1` is accurate at small `z`):
    // it is the whole function but its removable point `z = 0`, where the series' one term is
    // the limit `1`.
    if m == 0 && z != 0.0 {
        return z.pexp_m1() / z;
    }
    exprel_with(z, if z.abs() <= 2.0 { 0.0 } else { z.pexp() }, m)
}

/// [`exprel_k`] given `e = eᶻ`, which is read past `|z| = 2` (and at order 0 not at all: it is
/// [`exprel_k`]'s there but at `z = 0`).
pub fn exprel_with(z: f64, e: f64, m: usize) -> f64 {
    if z.abs() <= 2.0 {
        // `exprel_derivs`'s series for one order: the same terms, in the same order, with the
        // same stop (its `top = 4` bound), so the bits equal its entry `m`. Over a fixed range
        // with `m ≤ 4` known, so the loop carries no bounds check.
        let m = m.min(4);
        let (mut p, mut o) = (1.0, 0.0);
        for k in 0..43 {
            o += p * RECIP[k + m + 1];
            p *= z * RECIP[k + 1];
            if p.abs() < 1e-19 {
                break;
            }
        }
        return o;
    }
    exprel_closed(z, e, m)
}

/// `g(z) = (e^z − 1)/z` and its derivatives up to `orders` (≤ 4), the rest left 0, so
/// `φ(λ, Δ) = Δ·g(λΔ)` is lifted exactly through the jet orders a number type carries
/// ([`PkNum::lift4`]). Near `z = 0` the closed forms cancel (`g⁗` loses ~7 digits at `z = 0.1`),
/// so `|z| ≤ 2` sums `g⁽ᵐ⁾(z) = Σ_k (zᵏ/k!)/(k + m + 1)` in one pass over `k`; past it the
/// closed forms lose at most ~2. Each order accumulates on its own, so `g` is the same bits
/// whatever `orders` asks for: the `f64` run and a dual run read one value.
pub fn exprel_derivs(z: f64, orders: usize) -> [f64; 5] {
    let mut out = [0.0; 5];
    let top = orders.min(4);
    if z.abs() <= 2.0 {
        let mut p = 1.0; // zᵏ/k!
        let mut k = 0;
        loop {
            for (m, o) in out.iter_mut().enumerate().take(top + 1) {
                *o += p * RECIP[k + m + 1];
            }
            k += 1;
            p *= z * RECIP[k];
            // |z| ≤ 2: the next terms sum below 2·|p|, under an ulp of every order's value
            // (each is at least g⁽ᵐ⁾(−2) > 0.03).
            if p.abs() < 1e-19 || k + top + 1 >= RECIP.len() {
                break;
            }
        }
        if z != 0.0 {
            out[0] = z.pexp_m1() / z;
        }
        return out;
    }
    out[0] = z.pexp_m1() / z;
    let e = if top > 0 { z.pexp() } else { 0.0 };
    for (m, o) in out.iter_mut().enumerate().take(top + 1).skip(1) {
        *o = exprel_closed(z, e, m);
    }
    out
}

/// `exprel`'s order-`m` closed form at `|z| > 2` (`1 ≤ m ≤ 4`; order 0 is `expm1(z)/z`, which
/// needs no `e`), `e = eᶻ`. Past `z ≈ −745` the exponential is 0 and the polynomials it
/// multiplies may overflow (`0·inf = NaN`): the term is dropped, leaving each closed form's
/// constant over `zᵐ⁺¹`.
fn exprel_closed(z: f64, e: f64, m: usize) -> f64 {
    let (z2, z3, z4) = (z * z, z * z * z, z * z * z * z);
    let e_term = |poly: f64| if e == 0.0 { 0.0 } else { e * poly };
    match m {
        1 => (e_term(z - 1.0) + 1.0) / z2,
        2 => (e_term(z2 - 2.0 * z + 2.0) - 2.0) / z3,
        3 => (e_term(z3 - 3.0 * z2 + 6.0 * z - 6.0) + 6.0) / z4,
        _ => (e_term(z4 - 4.0 * z3 + 12.0 * z2 - 24.0 * z + 24.0) - 24.0) / (z4 * z),
    }
}

/// `A` and `b` of the affine right-hand side `f(x, t) = A·x + b` at time `t` (row-major
/// `n×n` into `a`, `n` into `b`), finite: off a recording type's recording exactly
/// ([`RecHooks::affine_parts`]), else probed at magnitudes set from the model's own (the
/// probe's scale is explained at its call in [`segment_span`]). `false` when the right-hand side is not affine in the state or a part is not
/// finite. `probe` (zeros, `n`) and `col` (`n`) are scratch. Shared by [`segment_span`] and
/// [`AffinePieces`].
#[allow(clippy::too_many_arguments)]
fn affine_generator<T: PkNum>(
    rhs: &crate::ode::solver::RhsG<'_, T>, params: &[T], t: f64, u0: &[T], probe: &mut [T],
    a: &mut [T], b: &mut [T], col: &mut [T],
) -> bool {
    let n = u0.len();
    let zero = T::from_f64(0.0);
    if !T::affine_parts(rhs, params, t, a, b) {
        // A recording that found the right-hand side not affine in the state declines the
        // segment (the recorder has undone what it tried): the caller integrates it. There
        // are no values to probe.
        if T::RECORDS_BRANCHES {
            return false;
        }
        rhs(probe, params, T::from_f64(t), b);
        let magnitude =
            b.iter().chain(u0).fold(1.0_f64, |m, x| m.max(x.plain().abs()).max(x.jet_max_abs()));
        if !magnitude.is_finite() {
            return false;
        }
        let scale = 2f64.powi(magnitude.plog2().ceil() as i32 + 20);
        if !scale.is_finite() {
            return false;
        }
        for j in 0..n {
            probe[j] = T::from_f64(scale);
            rhs(probe, params, T::from_f64(t), col);
            probe[j] = zero;
            for i in 0..n {
                a[i * n + j] = (col[i] - b[i]) * T::from_f64(1.0 / scale);
            }
        }
    }
    // `|x| < ∞`: the value finite (a `NaN` fails it too).
    if a.iter().chain(b.iter()).any(|x| !x.br_abs_lt(f64::INFINITY)) {
        return false;
    }
    true
}

/// `f(x, t) == A·x + b` to rounding — the affine claim at one state and time.
/// In the value and in the derivative components alike: a column whose jets were lost to
/// cancellation reproduces the RHS's value exactly and its gradient not at all.
fn reproduces_affine<T: PkNum>(
    rhs: &crate::ode::solver::RhsG<'_, T>, params: &[T], a: &[T], b: &[T], x: &[T], t: f64,
    direct: &mut [T],
) -> bool {
    let n = x.len();
    rhs(x, params, T::from_f64(t), direct);
    match n {
        2 => rows_reproduce(a, b, x, direct, 2),
        3 => rows_reproduce(a, b, x, direct, 3),
        4 => rows_reproduce(a, b, x, direct, 4),
        _ => rows_reproduce(a, b, x, direct, n),
    }
}

/// [`reproduces_affine`]'s row sums against the right-hand side's `direct`. Inlined into each
/// call so a literal `n` unrolls the loops.
#[inline(always)]
fn rows_reproduce<T: PkNum>(a: &[T], b: &[T], x: &[T], direct: &[T], n: usize) -> bool {
    let (a, b, x, direct) = (&a[..n * n], &b[..n], &x[..n], &direct[..n]);
    (0..n).all(|i| {
        // A recording type (#2786) checks the values through its branch API, as the same
        // sums: its `A` is exact, so there is no jet cancellation to catch.
        if T::RECORDS_BRANCHES {
            let mut assembled = b[i];
            let mut scale = b[i].abs();
            for j in 0..n {
                let (aij, xj) = (a[i * n + j], x[j]);
                assembled = assembled + aij * xj;
                scale = scale + (aij * xj).abs();
            }
            let tol = scale * T::from_f64(SELF_CHECK_RTOL) + T::from_f64(1e-300);
            return direct[i].br_abs_lt(f64::INFINITY)
                && (direct[i] - assembled).abs().br_cmp(crate::sens::num::BranchCmp::Le, tol);
        }
        let mut assembled = b[i];
        let mut scale = b[i].plain().abs();
        let mut jet_scale = b[i].jet_max_abs();
        for j in 0..n {
            let (aij, xj) = (a[i * n + j], x[j]);
            // A structural zero against a finite state adds exactly 0 to the sum and to
            // both scales (the same skip, and the same guard, as the propagation).
            if crate::sens::linsolve::structural_zero(aij) && crate::sens::linsolve::all_finite(xj)
            {
                continue;
            }
            assembled = assembled + aij * xj;
            scale += (aij.plain() * xj.plain()).abs();
            jet_scale += aij.jet_max_abs() * xj.plain().abs()
                + aij.plain().abs() * xj.jet_max_abs()
                + aij.jet_max_abs() * xj.jet_max_abs();
        }
        let diff = direct[i] - assembled;
        direct[i].plain().is_finite()
            && diff.plain().abs() <= SELF_CHECK_RTOL * scale + 1e-300
            && diff.jet_max_abs() <= SELF_CHECK_RTOL * jet_scale + 1e-300
    })
}

/// A segment's affine system `x' = A·x + b`, read once and flowed over pieces whose ends move
/// with the inputs — and may meet (#3010): [`Self::flow`] is exact at every length `h ≥ 0`,
/// zero included, with no decision on `h`'s value. A recording type (`RecHooks`) records
/// each flow as one piece of code exact at every length, where `segment_span` decides on
/// `h > 0` and on its step count (guards a piece that grows from zero would fail). With `h`
/// carrying derivatives, a flow is differentiated through its length: the pieces of a
/// segment cut at a moving point compose to the exact derivative in that point, to every
/// order, with no saltation to add.
///
/// The right-hand side must not read the clock: `A` and `b` are read once, at the caller's
/// `f64` time `t_ref`, and checked to reproduce `f` at `u0` there.
pub struct AffinePieces<T> {
    a: Vec<T>,
    b: Vec<T>,
    /// The spectral form, for a generator with real, distinct eigenvalues — every
    /// 1/2/3-compartment disposition with first-order absorption: straight-line code a
    /// recording keeps as chunks (the value pass serves only those), where the exponential's
    /// squarings are a run-time repeat call. Decided on `A`, which does not move with `h`.
    sp: Option<Spectral<T>>,
    jet_orders: usize,
}

impl<T: PkNum> AffinePieces<T> {
    /// `None` where the right-hand side is not affine or a part is not finite.
    pub fn new(
        rhs: &crate::ode::solver::RhsG<'_, T>, u0: &[T], t_ref: f64, params: &[T],
    ) -> Option<Self> {
        // The test seam every exact linear segment honours (`FORCE_LINEAR_DECLINE`): a decline a
        // model file cannot produce on finite values, for the caller's fallback to be seen.
        #[cfg(any(test, feature = "test-support"))]
        if crate::ode::solver::FORCE_LINEAR_DECLINE.get() {
            return None;
        }
        // A chunk of its own (#2786), as each of [`segment_span`]'s steps: every segment's
        // system is the same code, so a recording type shares one compiled kernel.
        T::chunk_mark();
        let n = u0.len();
        let zero = T::from_f64(0.0);
        let mut probe = vec![zero; n];
        let mut a = vec![zero; n * n];
        let mut b = vec![zero; n];
        let mut col = vec![zero; n];
        if !affine_generator(rhs, params, t_ref, u0, &mut probe, &mut a, &mut b, &mut col)
            || !reproduces_affine(rhs, params, &a, &b, u0, t_ref, &mut col)
        {
            return None;
        }
        let sp = if spectral_enabled() {
            #[cfg(any(test, feature = "test-support"))]
            note_graph(&a, n);
            spectral(&a, n)
        } else {
            None
        };
        // A length with derivatives needs every order the type carries, whatever `A`'s.
        let jet_orders = if T::JET_ORDER == 0 { 4 } else { T::JET_ORDER };
        Some(AffinePieces { a, b, sp, jet_orders })
    }

    /// The state `h ≥ 0` on from `u0`, with `extra` added to `b` (a rate into one compartment
    /// over this piece only): `exp(A·h)·u0 + ∫₀ʰ exp(A·s) ds · (b + extra)`. At `h = 0`, `u0`
    /// to rounding. `None` for `h < 0` or a non-finite result.
    pub fn flow(&self, u0: &[T], h: T, extra: Option<(usize, T)>) -> Option<Vec<T>> {
        use crate::sens::num::BranchCmp::Ge;
        if !h.br_cmp_c(Ge, 0.0) || !h.br_abs_lt(f64::INFINITY) {
            return None;
        }
        // One flow a chunk, likewise.
        T::chunk_mark();
        let n = u0.len();
        let zero = T::from_f64(0.0);
        let mut b = self.b.clone();
        if let Some((c, r)) = extra {
            if c < n {
                b[c] = b[c] + r;
            }
        }
        let out: Vec<T> = if let Some(sp) = &self.sp {
            // `Σ_k P_k (e^{λ_k h}·u0 + φ(λ_k, h)·b)`, as [`segment_span`]'s spectral step.
            let mut out = vec![zero; n];
            for k in 0..n {
                let z = sp.lambda[k] * h;
                let e = z.exp();
                let phi = h * z.exprel(self.jet_orders);
                let pk = &sp.proj[k * n * n..(k + 1) * n * n];
                for (r, o) in out.iter_mut().enumerate() {
                    let (mut px, mut pb) = (zero, zero);
                    for c in 0..n {
                        px = px + pk[r * n + c] * u0[c];
                        pb = pb + pk[r * n + c] * b[c];
                    }
                    *o = *o + e * px + phi * pb;
                }
            }
            out
        } else {
            T::linear_flow(&self.a, &b, u0, &[Some(0)], &[h])?
        };
        out.iter().all(|x| x.br_abs_lt(f64::INFINITY)).then_some(out)
    }
}

/// One step of the spectral propagation, `next = Σ_k (e^{λ_k Δ} P_k x + φ(λ_k, Δ) P_k b)`,
/// over `(λ, P, P·b, x)`. Inlined into each call so a literal `n` unrolls the loops.
#[inline(always)]
fn spectral_step<T: PkNum>(
    (lambda, proj, pb, x): (&[T], &[T], &[T], &[T]), dt: T, jet_orders: usize, n: usize,
    next: &mut [T],
) {
    let zero = T::from_f64(0.0);
    let (next, x) = (&mut next[..n], &x[..n]);
    let (lambda, proj, pb) = (&lambda[..n], &proj[..n * n * n], &pb[..n * n]);
    next.fill(zero);
    for k in 0..n {
        let lam = lambda[k];
        let z = lam * dt;
        let e = z.exp();
        // φ(λ, Δ) = (e^{λΔ} − 1)/λ = Δ·g(λΔ), lifted exactly ([`exprel_derivs`]).
        let phi = dt * z.exprel(jet_orders);
        let pk = &proj[k * n * n..(k + 1) * n * n];
        for r in 0..n {
            let mut px = zero;
            for col in 0..n {
                px = px + pk[r * n + col] * x[col];
            }
            next[r] = next[r] + e * px + phi * pb[k * n + r];
        }
    }
}

/// [`linear_segment_g`] on a reused workspace: every buffer a segment needs, so a fit's
/// thousands of segments allocate their outputs and nothing else.
fn segment_in<T: PkNum>(
    ws: &mut LinWs<T>, rhs: &crate::ode::solver::RhsG<'_, T>, u0: &[T], t_span: (f64, f64),
    params: &[T], saveat: &[f64], interp_at: &[f64],
) -> Option<(Vec<SolPointG<T>>, Vec<SolPointG<T>>)> {
    // The walk's moving span (`RecHooks::span_hint`), or the values; handed back on a decline,
    // so the integration the walk falls back to takes it.
    let span = T::take_span();
    let r = segment_span(ws, rhs, u0, t_span, span, params, saveat, interp_at);
    if r.is_none() {
        if let Some((a, b)) = span {
            T::span_hint(a, b);
        }
    }
    r
}

#[allow(clippy::too_many_arguments)]
fn segment_span<T: PkNum>(
    ws: &mut LinWs<T>, rhs: &crate::ode::solver::RhsG<'_, T>, u0: &[T], t_span: (f64, f64),
    span: Option<(T, T)>, params: &[T], saveat: &[f64], interp_at: &[f64],
) -> Option<(Vec<SolPointG<T>>, Vec<SolPointG<T>>)> {
    use crate::sens::num::BranchCmp::{Eq, Gt, Lt};
    let n = u0.len();
    let (t0, t1) = t_span;
    let h = t1 - t0;
    let (t0_t, t1_t) = span.unwrap_or((T::from_f64(t0), T::from_f64(t1)));
    let h_t = t1_t - t0_t;
    if !h_t.br_cmp_c(Gt, 0.0) || !h_t.br_abs_lt(f64::INFINITY) {
        return None;
    }
    let zero = T::from_f64(0.0);
    let t_mid = t0 + 0.5 * h;
    ws.size(n, zero);
    let LinWs {
        probe,
        b,
        a,
        col,
        direct,
        next,
        x,
        times,
        states,
        live,
        req,
        order,
        pos,
        sp_key,
        sp: sp_kept,
        pb,
    } = ws;

    // ── Extract A (row-major n×n) and b at the midpoint: b = f(0), column j = (f(s·e_j) − b)/s.
    //
    // The difference cancels b, so it carries rounding of order ε·|b_i| — in the value and,
    // separately, in every derivative component — i.e. ε·|b_i|/(s·|A_ij|) relative to the
    // entry. A unit probe loses every digit wherever the forcing dwarfs the coefficient: an
    // infusion of 1e9 into k = 1e-3 reads A to ~1e-7, `du/dt = 1e20 − u` reads A = 0, and a
    // forcing whose *sensitivity* is large (`C·p` with C = 1e20) zeroes ∂A/∂p while the value
    // is fine. So the probe is set from the model's own magnitudes — the forcing, the entry
    // state, and the derivative components of both — times 2^20, rounded up to a power of
    // two so the multiply and divide are exact: `s·A_ij` then dominates `b_i` in every
    // component wherever `|A_ij|` is not itself tiny, and `fl(s·A + b) − b` is `s·A·(1 + δ)`.
    // Tying it to those magnitudes, rather than to one huge constant, keeps the RHS evaluated
    // within 2^20 of values it already produces, so a benign intermediate cannot overflow.
    // Whatever cancellation remains is not trusted: the self-check below compares the
    // derivative components too, and a column read wrongly in any of them declines the
    // segment rather than returning a wrong gradient.
    //
    // A recording type (#2786) reads them off its recording instead, exactly
    // ([`RecHooks::affine_parts`]).
    if !affine_generator(rhs, params, t_mid, u0, probe, a, b, col) {
        return None;
    }

    // `f(x, t) == A·x + b` to rounding — the affine claim at one state and time
    // ([`reproduces_affine`]).
    let reproduces = |x: &[T], t: f64, direct: &mut [T]| -> bool {
        reproduces_affine(rhs, params, a, b, x, t, direct)
    };

    // ── Self-check at the entry state, a quarter and three quarters through the span: catches
    // forcing that switches inside the span. Every propagated state is checked too, below.
    for t_check in [t0 + 0.25 * h, t0 + 0.75 * h] {
        if !reproduces(u0, t_check, direct) {
            return None;
        }
    }

    // Every requested time, clamped into the span, visited once in ascending order; `pos`
    // maps each request (`saveat`, then `interp_at`) to its time. The last `saveat` time is
    // the span's end, which moves with it.
    let n_save = saveat.len();
    req.clear();
    req.extend(saveat.iter().chain(interp_at).enumerate().map(|(i, &t)| {
        let tt = if span.is_some() && i + 1 == n_save && t.to_bits() == t1.to_bits() {
            t1_t
        } else {
            T::from_f64(t)
        };
        if tt.br_cmp(Lt, t0_t) {
            t0_t
        } else if tt.br_cmp(Gt, t1_t) {
            t1_t
        } else {
            tt
        }
    }));
    order.clear();
    order.extend(0..req.len());
    if T::RECORDS_BRANCHES {
        order.sort_by(|&i, &j| {
            if req[i].br_cmp(Lt, req[j]) {
                std::cmp::Ordering::Less
            } else if req[j].br_cmp(Lt, req[i]) {
                std::cmp::Ordering::Greater
            } else {
                std::cmp::Ordering::Equal
            }
        });
    } else {
        order.sort_by(|&i, &j| req[i].plain().total_cmp(&req[j].plain()));
    }
    times.clear();
    pos.clear();
    pos.resize(req.len(), 0);
    for (k, &i) in order.iter().enumerate() {
        if k == 0 || !req[i].br_cmp(Eq, *times.last().expect("one pushed")) {
            times.push(req[i]);
        }
        pos[i] = times.len() - 1;
    }

    // ── Spectral fast path (#2706 follow-up): a diagonalisable `A` with real, distinct
    // eigenvalues — every 1/2/3-compartment disposition with first-order absorption — is
    // propagated as `Σ_i P_i (e^{λ_i Δ} x + φ(λ_i, Δ) b)`: `n` exponentials per gap instead of
    // a degree-13 Padé and its squarings. A repeated, near-repeated or complex spectrum (a
    // transit chain at one rate) declines to Padé below. Whether to take it is decided on
    // `A`'s values and coupling graph ([`spectral_of`]); each propagated state then passes the
    // same reproduction check as Padé's, which reads jets too, so a state that fails it
    // mid-segment sends that run (with the records it has made) to Padé, possibly on one
    // number type and not another — the two exact propagations agree to round-off.
    if spectral_enabled() {
        #[cfg(any(test, feature = "test-support"))]
        note_graph(a, n);
        // The form is a function of `A` alone, and a subject's segments mostly share `A`: the
        // last one is kept, keyed by every bit of its matrix. A taped type answers `None`
        // and analyses again, so its records are written.
        let kept = sp_key.len() == a.len()
            && a.iter().zip(sp_key.iter()).all(|(x, k)| x.same_bits_untaped(k) == Some(true));
        if !kept {
            *sp_kept = spectral(a, n);
            sp_key.clear();
            sp_key.extend_from_slice(a);
        }
        if let Some(sp) = sp_kept.as_ref() {
            // The derivative orders `φ` needs: none on a constant generator; else the type's
            // (every type in the crate carries at most 4; one that reports none gets all).
            let jet_orders = if a.iter().all(|v| v.is_constant()) {
                0
            } else if T::JET_ORDER == 0 {
                4
            } else {
                T::JET_ORDER
            };
            // `P_i b`, once per segment.
            pb.clear();
            pb.resize(n * n, zero);
            for k in 0..n {
                let pk = &sp.proj[k * n * n..(k + 1) * n * n];
                for r in 0..n {
                    let mut acc = zero;
                    for col in 0..n {
                        acc = acc + pk[r * n + col] * b[col];
                    }
                    pb[k * n + r] = acc;
                }
            }
            states.clear();
            x.clear();
            x.extend_from_slice(u0);
            let mut t_prev = t0_t;
            let mut ok = true;
            for &t in times.iter() {
                // One step a chunk (#2786): every step of every segment is the same code, so
                // a recording type shares one compiled step whatever the sampling design.
                T::chunk_mark();
                let dt_t = t - t_prev;
                if dt_t.br_cmp_c(Gt, 0.0) {
                    // The common compartment counts as literals, so the step unrolls at each
                    // size ([`matmul_into`]'s device); the same operations in the same order.
                    let step = (&sp.lambda[..], &sp.proj[..], &pb[..], &x[..]);
                    match n {
                        2 => spectral_step(step, dt_t, jet_orders, 2, next),
                        3 => spectral_step(step, dt_t, jet_orders, 3, next),
                        4 => spectral_step(step, dt_t, jet_orders, 4, next),
                        _ => spectral_step(step, dt_t, jet_orders, n, next),
                    }
                    std::mem::swap(x, next);
                    t_prev = t;
                    // A recording type's generator is exact and its RHS proven affine
                    // ([`RecHooks::affine_parts`]): there is nothing for a propagated state to
                    // catch.
                    if !T::RECORDS_BRANCHES && !reproduces(x, t_mid, direct) {
                        ok = false;
                        break;
                    }
                }
                states.extend_from_slice(x);
            }
            if ok {
                #[cfg(any(test, feature = "test-support"))]
                SPECTRAL_HITS.with(|c| c.set(c.get() + 1));
                return Some(points(saveat, interp_at, pos, states, n));
            }
        }
    }

    // ── Dormant states: a state whose forcing, row and column of `A` are all structural zeros
    // (`structural_zero`: value 0, no jet, no tape node) neither moves nor moves anything over
    // the segment, so it is copied through and left out of the exponential. Its row and
    // column of the full exponential are exactly the identity's: every product that would
    // reach them is a structural zero, so leaving them out changes no other entry, and the
    // squaring count, set by ‖A‖₁, is the same. A gated accumulator
    // (`d/dt(u_k) = G_k·k·x` with `G_k = 0` in this segment) is such a state, and a model
    // with many of them is a large system of which a few states move (#2760).
    // Only structural zeros count: a value that is merely 0 (`θ − θ₀` at `θ = θ₀`) has a
    // derivative and keeps its state live.
    {
        use crate::sens::linsolve::structural_zero as sz;
        live.clear();
        live.extend(
            (0..n).filter(|&i| !sz(b[i]) || (0..n).any(|j| !sz(a[i * n + j]) || !sz(a[j * n + i]))),
        );
    }
    let nl = live.len();
    #[cfg(any(test, feature = "test-support"))]
    DORMANT_STATES.with(|c| c.set(c.get() + (n - nl)));
    // The live system over the gaps between distinct times, as one call: it shares one Padé
    // approximant between gaps whose lengths differ by powers of two.
    let part = |xs: &[T]| -> Vec<T> { live.iter().map(|&i| xs[i]).collect() };
    let al: Vec<T> = live
        .iter()
        .flat_map(|&i| live.iter().map(move |&j| (i, j)))
        .map(|(i, j)| a[i * n + j])
        .collect();
    let mut gaps = Vec::new();
    let mut t_prev = t0_t;
    let mut at = Vec::with_capacity(times.len());
    for &t in times.iter() {
        let dt = t - t_prev;
        if dt.br_cmp_c(Gt, 0.0) {
            gaps.push(dt);
            t_prev = t;
        }
        at.push(gaps.len());
    }
    let from: Vec<_> = (0..gaps.len()).map(|k| (k == 0).then_some(0)).collect();
    // With every state dormant nothing moves, and there is no system to propagate.
    let flowed = match nl {
        0 => Vec::new(),
        _ => T::linear_flow(&al, &part(b), &part(u0), &from, &gaps)?,
    };
    states.clear();
    for (k, &g) in at.iter().enumerate() {
        x.clear();
        x.extend_from_slice(u0);
        if g > 0 {
            for (&i, &v) in live.iter().zip(&flowed[(g - 1) * nl..]) {
                x[i] = v;
            }
        }
        // The affine claim along the trajectory, at the extraction time (an endpoint could read
        // the next segment's forcing). The probes and `u0` alone leave a nonlinear RHS
        // undetected whenever it agrees with its secant there — `du/dt = u²` from `u0 = 1` is
        // reproduced exactly at both — but not at the states it then reaches.
        let new = g > 0 && (k == 0 || at[k - 1] < g);
        if new && !T::RECORDS_BRANCHES && !reproduces(x, t_mid, direct) {
            return None;
        }
        states.extend_from_slice(x);
    }

    Some(points(saveat, interp_at, pos, states, n))
}

/// The save points of a propagation: request `i` (`saveat`, then `interp_at`) reads the state
/// at its time's position `pos[i]` in `states` (`n` per time).
fn points<T: PkNum>(
    saveat: &[f64], interp_at: &[f64], pos: &[usize], states: &[T], n: usize,
) -> (Vec<SolPointG<T>>, Vec<SolPointG<T>>) {
    let at = |ts: &[f64], base: usize| -> Vec<SolPointG<T>> {
        ts.iter()
            .enumerate()
            .map(|(k, &t)| {
                let i = pos[base + k];
                SolPointG { t, u: states[i * n..(i + 1) * n].to_vec() }
            })
            .collect()
    };
    (at(saveat, 0), at(interp_at, saveat.len()))
}

/// Every buffer [`segment_in`] reuses across segments, for one number type.
struct LinWs<T> {
    probe: Vec<T>,
    b: Vec<T>,
    a: Vec<T>,
    col: Vec<T>,
    direct: Vec<T>,
    next: Vec<T>,
    x: Vec<T>,
    times: Vec<T>,
    /// The state at each of `times`, `n` values each.
    states: Vec<T>,
    /// The segment's live states (not dormant), ascending.
    live: Vec<usize>,
    /// The requested times, their ascending order, and each request's place in `times`.
    req: Vec<T>,
    order: Vec<usize>,
    pos: Vec<usize>,
    /// The last matrix analysed and its spectral form (`None`: that matrix takes Padé).
    sp_key: Vec<T>,
    sp: Option<Spectral<T>>,
    /// `P_i b` of the segment.
    pb: Vec<T>,
}

impl<T: PkNum> LinWs<T> {
    pub fn new() -> Self {
        LinWs {
            probe: Vec::new(),
            b: Vec::new(),
            a: Vec::new(),
            col: Vec::new(),
            direct: Vec::new(),
            next: Vec::new(),
            x: Vec::new(),
            times: Vec::new(),
            states: Vec::new(),
            live: Vec::new(),
            req: Vec::new(),
            order: Vec::new(),
            pos: Vec::new(),
            sp_key: Vec::new(),
            sp: None,
            pb: Vec::new(),
        }
    }
    /// Every per-segment buffer at its size for `n` states, filled with `zero` (the values a
    /// fresh `vec![zero; …]` held).
    fn size(&mut self, n: usize, zero: T) {
        for (v, len) in [
            (&mut self.probe, n),
            (&mut self.b, n),
            (&mut self.a, n * n),
            (&mut self.col, n),
            (&mut self.direct, n),
            (&mut self.next, n),
        ] {
            v.clear();
            v.resize(len, zero);
        }
    }
}

#[cfg(any(test, feature = "test-support"))]
thread_local! {
    /// Dormant states left out of an exponential, summed over this thread's segments: what
    /// lets a test tell that the reduction ran, rather than a fixture with none to reduce.
    pub static DORMANT_STATES: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

thread_local! {
    /// One [`LinWs`] per number type the thread has propagated.
    static LIN_WS: std::cell::RefCell<Vec<Box<dyn std::any::Any>>> =
        const { std::cell::RefCell::new(Vec::new()) };
}

/// Run `f` on this thread's workspace for `T`, taken out of the pool for the call (so a
/// nested segment gets its own) and put back after.
fn with_workspace<T: PkNum, R>(f: impl FnOnce(&mut LinWs<T>) -> R) -> R {
    let taken = LIN_WS.with(|p| {
        let mut p = p.borrow_mut();
        p.iter().position(|w| w.is::<LinWs<T>>()).map(|i| p.swap_remove(i))
    });
    let mut ws: Box<LinWs<T>> =
        taken.and_then(|b| b.downcast::<LinWs<T>>().ok()).unwrap_or_else(|| Box::new(LinWs::new()));
    let r = f(&mut ws);
    LIN_WS.with(|p| p.borrow_mut().push(ws));
    r
}

#[cfg(test)]
#[path = "linear_tests.rs"]
pub mod tests;
