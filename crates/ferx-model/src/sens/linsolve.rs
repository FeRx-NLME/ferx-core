//! Dense linear solve over the sensitivity numeric type ([`PkNum`]).
//!
//! A single partial-pivoted Gaussian elimination, generic over `f64` (value-only) and the
//! dual types (`Dual2`/`Dual2`). Because every arithmetic step is a `PkNum` `+ − × ÷`, the
//! derivative jets ride through the elimination automatically: solving `A·x = b` over a dual
//! `A`, `b` yields the exact implicit-function derivative
//! `∂x/∂p = A⁻¹·(∂b/∂p − ∂A/∂p·x)` — and its 2nd order for the FOCEI outer Hessian — with no
//! hand-assembled `dA`/`db`. This is what carries `∂u_ss/∂(θ,η)` through the steady-state
//! absorption fixed point `u_ss = (I − M)⁻¹·b`: production instantiates it at `T = f64`
//! ([`crate::ode::predictions`]) and the analytic-sensitivity walk at `T = Dual2/Dual2`
//! ([`crate::sens::ode_provider`]) — one body, one source of truth (#835).

use crate::sens::num::NonRecRead;
use crate::sens::num::PkNum;

/// Solve the dense `n×n` system `A·x = b` (row-major `a`, length-`n` `b`) by partial-pivoted
/// Gaussian elimination, returning `x` (length `n`) or `None` when the value-part matrix is
/// singular to a scaled pivot tolerance.
///
/// Pivoting branches on the **value part** (`PkNum::val`) only, so the elimination sequence
/// is identical to the `f64` solve of `A.val()`; the dual jets then propagate through the same
/// `× ÷ −` operations, giving the exact derivative (and 2nd order) of the solution. On a
/// singular value-part matrix the caller falls back to the iterative equilibration, mirroring
/// how the `f64` fixed point declines a non-invertible `I − M`.
pub fn solve_linear_system_g<T: PkNum>(a: &[T], b: &[T], n: usize) -> Option<Vec<T>> {
    debug_assert_eq!(a.len(), n * n, "coefficient matrix must be n×n row-major");
    debug_assert_eq!(b.len(), n, "right-hand side must have length n");
    if n == 0 {
        return Some(Vec::new());
    }
    let mut m = a.to_vec();
    let mut piv = vec![T::from_f64(0.0); lu_piv_len::<T>(n)];
    if !lu_factor_in_place_g(&mut m, &mut piv, n) {
        return None;
    }
    let mut x = b.to_vec();
    lu_solve_in_place_g(&m, &piv, n, &mut x);
    Some(x)
}

/// A value that is exactly 0 and carries no derivative at all — no jet, no tape node
/// ([`PkNum::is_constant`]). Its products contribute exactly 0 to every component, so the
/// dense kernels here and in `ode::linear` skip them without changing a bit (up to the sign
/// of a zero). A value that is merely *numerically* 0 (`θ − θ₀` at `θ = θ₀`) has a
/// derivative and is not skipped; a type that cannot tell cheaply reports non-constant, so
/// nothing is skipped for it.
#[inline]
pub fn structural_zero<T: PkNum>(x: T) -> bool {
    #[cfg(any(test, feature = "test-support"))]
    if T::RECORDS_BRANCHES && RECORDED_ZEROS_KEPT.with(|c| c.get()) {
        return false;
    }
    x.is_constant() && x.nonrec_val() == Some(0.0)
}

#[cfg(any(test, feature = "test-support"))]
thread_local! {
    /// Test switch: a plan recording (#2786) reads no zero as a structural one, so `ode::linear`
    /// builds its generator with every entry an edge and keeps every state live — the
    /// construction the `f64` objective never takes. The straddle of the tests that pin the
    /// recording to the objective's construction (`sens::ode_adjoint_tests`).
    pub static RECORDED_ZEROS_KEPT: std::cell::Cell<bool> =
        const { std::cell::Cell::new(false) };
}

/// Value and every derivative component finite. A structural zero is skipped only against a
/// finite factor: `0·inf` and `0·NaN` are `NaN` in IEEE arithmetic, and dropping them would
/// turn a diverged solve that used to propagate `NaN` (and be rejected) into a finite one.
/// Against a finite factor the skipped product is exactly `±0`.
#[inline]
///
/// A recording type (#2786) never skips: [`skips_zeros`] is `false`, so it multiplies the zero,
/// which is exact, and needs no finiteness check (a guard) on the other factor.
pub fn all_finite<T: PkNum>(x: T) -> bool {
    // A recording type (#2786) decides on the value; its compiled jets are finite wherever the
    // generic ones are, and a non-finite one fails the plan's checks.
    if T::RECORDS_BRANCHES {
        return x.br_abs_lt(f64::INFINITY);
    }
    x.plain().is_finite() && x.jets_finite()
}

/// Whether `T`'s kernels skip structural-zero products at all: not for a recording type
/// (#2786), whose multiply by a literal zero is exact and whose skip would need a guard on the
/// other factor's finiteness.
#[inline(always)]
pub fn skips_zeros<T: PkNum>() -> bool {
    !T::RECORDS_BRANCHES
}

/// Partial-pivoted LU factorization of the row-major `n×n` matrix `m`, **in place**: the
/// unit-lower multipliers land in the strict lower triangle and `U` in the upper, with
/// `piv[col]` recording the row swapped into `col`. Returns `false` (leaving `m` partially
/// eliminated) when the value-part matrix is singular to the same scaled pivot tolerance
/// [`solve_linear_system_g`] uses.
///
/// Split out from [`solve_linear_system_g`] so a caller with **many right-hand sides against
/// one matrix** pays the `O(n³)` elimination once and only `O(n²)` per solve: the Rosenbrock
/// steppers ([`crate::ode::rosenbrock`]) factor `W = I/(γh) − J` once per step attempt and
/// back-solve it once per stage, which is the whole cost argument for a linearly-implicit
/// method over a Newton-iterating one.
///
/// Pivoting branches on `PkNum::val` only — see the module note; a dual-part comparison
/// would make the elimination order differ between the `f64` and `Dual2` runs and silently
/// desynchronise the sensitivities from the prediction.
// `col` indexes `m`, `piv` and the elimination bounds together; iterating `piv` would hide
// that. The `!(best > tol)` guard is deliberately a negated comparison, so NaN is rejected.
#[allow(clippy::needless_range_loop, clippy::neg_cmp_op_on_partial_ord)]
pub fn lu_factor_in_place_g<T: PkNum>(m: &mut [T], piv: &mut [T], n: usize) -> bool {
    if let (Some(m), Some(piv)) = (as_f64_mut(m), as_f64_mut(piv)) {
        return lu_factor_f64(m, piv, n);
    }
    lu_factor_body(m, piv, n)
}

/// `m` as `&mut [f64]` when `T` is `f64`.
#[inline(always)]
fn as_f64_mut<T: PkNum>(m: &mut [T]) -> Option<&mut [f64]> {
    (std::any::TypeId::of::<T>() == std::any::TypeId::of::<f64>())
        // SAFETY: `T` is `f64`, so the slice is the same type.
        .then(|| unsafe { &mut *(m as *mut [T] as *mut [f64]) })
}

/// `m` as `&[f64]` when `T` is `f64`.
#[inline(always)]
fn as_f64<T: PkNum>(m: &[T]) -> Option<&[f64]> {
    (std::any::TypeId::of::<T>() == std::any::TypeId::of::<f64>())
        // SAFETY: `T` is `f64`, so the slice is the same type.
        .then(|| unsafe { &*(m as *const [T] as *const [f64]) })
}

/// Up to this many states an `f64` system is factored and solved at a literal `n`.
const UNROLLED_N: usize = 12;

/// Dispatch `$body` at a literal `n` for `2..=UNROLLED_N` (bounds checks and loop
/// overhead folded away; the operations, and their order, unchanged), at run-time `n` past.
macro_rules! at_literal_n {
    ($n:expr, |$k:ident| $body:expr) => {
        match $n {
            2 => {
                let $k = 2;
                $body
            }
            3 => {
                let $k = 3;
                $body
            }
            4 => {
                let $k = 4;
                $body
            }
            5 => {
                let $k = 5;
                $body
            }
            6 => {
                let $k = 6;
                $body
            }
            7 => {
                let $k = 7;
                $body
            }
            8 => {
                let $k = 8;
                $body
            }
            9 => {
                let $k = 9;
                $body
            }
            10 => {
                let $k = 10;
                $body
            }
            11 => {
                let $k = 11;
                $body
            }
            12 => {
                let $k = 12;
                $body
            }
            k => {
                debug_assert!(k < 2 || k > UNROLLED_N);
                let $k = k;
                $body
            }
        }
    };
}

/// The `f64` factorization at a literal `n` for the systems an ODE stepper factors every
/// attempt ([`UNROLLED_N`]), so the compiler unrolls it: the operations, and their order,
/// are unchanged. One copy for `f64` only; a dual's body is dominated by its jets, so unrolling it would only multiply its code (#2454 review).
#[inline]
fn lu_factor_f64(m: &mut [f64], piv: &mut [f64], n: usize) -> bool {
    at_literal_n!(n, |k| {
        if m[..k * k].iter().all(|&x| x != 0.0) {
            piv[k] = FULL;
            lu_factor_body(m, piv, k)
        } else {
            lu_factor_masked(m, piv, k)
        }
    })
}

/// After the pivots where the factors have no zero to pass over, or a number that is not finite
/// beside one: the solve is [`lu_solve_body`].
const FULL: f64 = 1.0;

/// The columns of a row's mask, ascending, that lie in `cols`: of the entries that can be nonzero.
#[inline(always)]
fn set_columns(mask: &[f64], cols: std::ops::Range<usize>, mut f: impl FnMut(usize)) {
    for (w, bits) in mask.iter().enumerate() {
        let mut bits = bits.to_bits();
        if cols.start > w * 64 {
            bits &= u64::MAX.checked_shl((cols.start - w * 64) as u32).unwrap_or(0);
        }
        if cols.end < (w + 1) * 64 {
            bits &= (1u64 << cols.end.saturating_sub(w * 64)) - 1;
        }
        while bits != 0 {
            f(w * 64 + bits.trailing_zeros() as usize);
            bits &= bits - 1;
        }
    }
}

/// [`lu_factor_body`] at `f64` over the entries that can be nonzero, found with a mask of them per
/// row (64 columns to a number's bits); a mass balance's matrix is mostly zeros and so are its
/// factors. The same operations in the same order but for products with an exact zero, which add
/// `±0`; a zero multiplier beside a pivot row that is not finite is taken. `piv`
/// holds the pivots, then [`FULL`] or 0, per row where its entries end below and above the
/// diagonal, the entries (a column and a value each), all for [`lu_solve_listed`], and the masks.
#[inline(always)]
#[allow(clippy::needless_range_loop, clippy::neg_cmp_op_on_partial_ord)]
fn lu_factor_masked(m: &mut [f64], piv: &mut [f64], n: usize) -> bool {
    let words = n.div_ceil(64);
    let (piv, rest) = piv[..lu_piv_len::<f64>(n)].split_at_mut(n);
    let (listed, masks) = rest.split_at_mut(rest.len() - n * words);
    let m = &mut m[..n * n];
    let mut largest = 0.0_f64;
    for i in 0..n {
        for w in 0..words {
            let mut bits = 0u64;
            for c in w * 64..n.min((w + 1) * 64) {
                let v = m[i * n + c];
                largest = largest.max(v.abs());
                bits |= u64::from(v != 0.0) << (c - w * 64);
            }
            masks[i * words + w] = f64::from_bits(bits);
        }
    }
    let tol = 1e-12 * largest.max(1.0);
    for col in 0..n {
        let (mut p, mut best) = (col, m[col * n + col].abs());
        for r in (col + 1)..n {
            let v = m[r * n + col].abs();
            if v > best {
                (best, p) = (v, r);
            }
        }
        if !(best > tol) {
            return false;
        }
        piv[col] = p as f64;
        if p != col {
            for c in 0..n {
                m.swap(col * n + c, p * n + c);
            }
            for w in 0..words {
                masks.swap(col * words + w, p * words + w);
            }
        }
        let (top, below) = m.split_at_mut((col + 1) * n);
        let (upper, lower) = masks.split_at_mut((col + 1) * words);
        let (row, mask) = (&top[col * n..], &upper[col * words..]);
        let pivot = row[col];
        let mut finite = true;
        set_columns(mask, col + 1..n, |c| finite &= row[c].is_finite());
        for (y, of) in below.chunks_exact_mut(n).zip(lower.chunks_exact_mut(words)) {
            let zero = y[col] == 0.0;
            let factor = y[col] / pivot;
            y[col] = factor;
            if zero && finite {
                continue;
            }
            // At most 1 in size, or `NaN`: that makes the row `NaN` up to the last pivot, which is
            // refused.
            if factor.is_nan() {
                return false;
            }
            set_columns(mask, col + 1..n, |c| y[c] -= factor * row[c]);
            for (a, b) in of.iter_mut().zip(mask) {
                *a = f64::from_bits(a.to_bits() | b.to_bits());
            }
        }
    }
    list_entries(m, masks, listed, n);
    true
}

/// The factors' entries off the diagonal that are not zero, row by row, for the solves.
#[inline(always)]
fn list_entries(m: &[f64], masks: &[f64], listed: &mut [f64], n: usize) {
    let (full, listed) = listed.split_at_mut(1);
    let (ends, entries) = listed.split_at_mut(2 * n);
    let (words, mut at, mut finite) = (n.div_ceil(64), 0, true);
    for i in 0..n {
        let (row, mask) = (&m[i * n..][..n], &masks[i * words..][..words]);
        for (k, cols) in [0..i, i + 1..n].into_iter().enumerate() {
            set_columns(mask, cols, |c| {
                if row[c] != 0.0 {
                    entries[at] = f64::from_bits(c as u64);
                    entries[at + 1] = row[c];
                    finite &= row[c].is_finite();
                    at += 2;
                }
            });
            ends[2 * i + k] = f64::from_bits(at as u64);
        }
    }
    full[0] = if at == entries.len() || !finite { FULL } else { 0.0 };
}

/// [`lu_solve_body`] at `f64` over the entries [`lu_factor_masked`] listed, row by row: each
/// unknown sees the same subtractions in the same order. After one that is not finite every entry
/// of `m` counts, as a zero times it is `NaN`.
#[inline(always)]
fn lu_solve_listed(m: &[f64], piv: &[f64], n: usize, b: &mut [f64]) {
    let (piv, listed) = piv.split_at(n);
    let (ends, entries) = listed[1..].split_at(2 * n);
    let b = &mut b[..n];
    for col in 0..n {
        let p = piv[col] as usize;
        if p != col {
            b.swap(col, p);
        }
    }
    let end = |k: usize| if k == 0 { 0 } else { ends[k - 1].to_bits() as usize };
    let of = |k: usize| entries[end(k)..end(k + 1)].chunks_exact(2);
    let mut finite = true;
    for i in 0..n {
        let mut x = b[i];
        if finite {
            for e in of(2 * i) {
                // Past an unknown that is zero too: `−0 − (−0)` would be `+0`.
                let y = b[e[0].to_bits() as usize];
                if y != 0.0 {
                    x -= e[1] * y;
                }
            }
        } else {
            (0..i).for_each(|c| x -= m[i * n + c] * b[c]);
        }
        b[i] = x;
        finite &= x.is_finite();
    }
    finite = true;
    for i in (0..n).rev() {
        let mut x = b[i];
        if finite {
            of(2 * i + 1).for_each(|e| x -= e[1] * b[e[0].to_bits() as usize]);
        } else {
            (i + 1..n).for_each(|c| x -= m[i * n + c] * b[c]);
        }
        b[i] = x / m[i * n + i];
        finite &= b[i].is_finite();
    }
}

#[inline(always)]
fn lu_factor_body<T: PkNum>(m: &mut [T], piv: &mut [T], n: usize) -> bool {
    debug_assert_eq!(m.len(), n * n, "coefficient matrix must be n×n row-major");
    debug_assert_eq!(piv.len(), lu_piv_len::<T>(n), "pivot storage must be `lu_piv_len` long");
    if T::RECORDS_BRANCHES {
        return lu_factor_recorded(m, piv, n);
    }
    // Singular tolerance relative to the largest value-part magnitude, floored at 1.0 so a
    // uniformly small-entry system is not spuriously rejected.
    let tol = 1e-12 * m.iter().fold(0.0_f64, |s, x| s.max(x.plain().abs())).max(1.0);
    for col in 0..n {
        // Partial pivot: largest value-part magnitude in this column, at or below the
        // diagonal.
        let mut p = col;
        let mut best = m[col * n + col].plain().abs();
        for r in (col + 1)..n {
            let v = m[r * n + col].plain().abs();
            if v > best {
                best = v;
                p = r;
            }
        }
        // `!(best > tol)` rather than `best <= tol` so a NaN pivot (a diverged
        // Jacobian) is rejected instead of sliding through the comparison.
        if !(best > tol) {
            return false;
        }
        piv[col] = T::from_f64(p as f64);
        if p != col {
            for c in 0..n {
                m.swap(col * n + c, p * n + c);
            }
        }
        let pivot = m[col * n + col];
        // The pivot row to the right of the pivot, which every update below multiplies.
        let pivot_row_finite =
            skips_zeros::<T>() && ((col + 1)..n).all(|c| all_finite(m[col * n + c]));
        for r in (col + 1)..n {
            // A structural zero below the pivot (value 0, no jet, no tape) has multiplier
            // exactly 0 in every component, so its row update adds `±0`: skipped, against a
            // finite pivot row (see `all_finite`). The multiplier itself is still stored, so
            // its sign is the one the update would have written.
            if pivot_row_finite && structural_zero(m[r * n + col]) {
                m[r * n + col] = m[r * n + col] / pivot;
                continue;
            }
            let factor = m[r * n + col] / pivot;
            m[r * n + col] = factor;
            for c in (col + 1)..n {
                let sub = factor * m[col * n + c];
                m[r * n + c] = m[r * n + c] - sub;
            }
        }
    }
    true
}

/// `m` eliminated down its diagonal in place, whatever its entries' size: `false` at a pivot that
/// is zero or not finite. What a solve with these factors loses is the caller's to bound
/// ([`crate::ode::rosenbrock::weigh`]). `piv` as [`lu_solve_in_place_g`] reads it.
#[allow(clippy::needless_range_loop)]
pub(crate) fn lu_factor_diagonal_g<T: PkNum>(m: &mut [T], piv: &mut [T], n: usize) -> bool {
    for col in 0..n {
        let pivot = m[col * n + col];
        if pivot.plain() == 0.0 || !pivot.plain().is_finite() {
            return false;
        }
        piv[col] = T::from_f64(col as f64);
        for r in col + 1..n {
            let factor = m[r * n + col] / pivot;
            m[r * n + col] = factor;
            for c in col + 1..n {
                m[r * n + c] = m[r * n + c] - factor * m[col * n + c];
            }
        }
    }
    if let Some(piv) = as_f64_mut(piv) {
        piv[n] = FULL;
    }
    true
}

/// The pivot storage [`lu_factor_in_place_g`] needs for `T`: the pivot rows, for `f64` its
/// factors' entries besides (`lu_factor_masked`), and for a
/// recording type (#2786) also the values' LU and the matrix itself
/// (`[pivots (n) | LU (n²) | A (n²) | block LUs (n²) | block pivots (n)]`,
/// `lu_factor_recorded`; the last two are the structure-preserving solve's, `scc_blocks`).
pub fn lu_piv_len<T: PkNum>(n: usize) -> usize {
    if T::RECORDS_BRANCHES {
        2 * n + 3 * n * n
    } else if std::any::TypeId::of::<T>() == std::any::TypeId::of::<f64>() {
        1 + 3 * n + 2 * n * n.saturating_sub(1) + n * n.div_ceil(64)
    } else {
        n
    }
}

/// The [`HostFn::LuFactor`](crate::sens::num::HostFn) analysis: `args = [A (n·n), n]` →
/// `out = [ok, piv₀ … piv_{n−1}, LU (n·n)]`, [`lu_factor_in_place_g`] on these values.
///
/// Between `A` and `n` a stepper's call has what the step is weighed by where that refuses the
/// matrix (`ode::rosenbrock::weigh`'s `args`), and `ok` is then `LU_WEIGHED`; a block of a matrix
/// has whether the whole was (`block_host`).
pub fn lu_factor_host(args: &[f64], out: &mut Vec<f64>) {
    let n = args[args.len() - 1] as usize;
    let mut m = args[..n * n].to_vec();
    let mut piv = vec![0.0; lu_piv_len::<f64>(n)];
    let by = &args[n * n..args.len() - 1];
    let mut ok = 0.0;
    if by != [1.0] && lu_factor_in_place_g(&mut m, &mut piv, n) {
        ok = 1.0;
    } else if !by.is_empty() {
        m.copy_from_slice(&args[..n * n]);
        if lu_factor_diagonal_g(&mut m, &mut piv, n) {
            ok = match by.len() {
                1 => by[0],
                _ if crate::ode::rosenbrock::weigh(&m, n, by) => LU_WEIGHED,
                _ => 0.0,
            };
        }
    }
    out.clear();
    out.push(ok);
    out.extend_from_slice(&piv[..n]);
    out.extend_from_slice(&m);
}

/// A recording type's factorization (#2786): the values factored at run time by a host call —
/// pivoting and all, as [`lu_factor_body`] does, so the plan holds at every point but a
/// singular one — kept in `piv` with the matrix itself for [`lu_solve_recorded`].
fn lu_factor_recorded<T: PkNum>(m: &[T], piv: &mut [T], n: usize) -> bool {
    let mut args = m[..n * n].to_vec();
    args.push(T::from_f64(n as f64));
    let out = T::host(crate::sens::num::HostFn::LuFactor, &args);
    if !out[0].br_cmp_c(crate::sens::num::BranchCmp::Eq, 1.0) {
        return false;
    }
    piv[..n].copy_from_slice(&out[1..=n]);
    piv[n..n + n * n].copy_from_slice(&out[1 + n..1 + n + n * n]);
    piv[n + n * n..n + 2 * n * n].copy_from_slice(&m[..n * n]);
    let blocks = scc_blocks(&m[..n * n], n);
    if blocks.len() > 1 {
        for b in &blocks {
            let out = block_host(&m[..n * n], n, b, None);
            if !out[0].br_cmp_c(crate::sens::num::BranchCmp::Eq, 1.0) {
                return false;
            }
            store_block(piv, n, b, &out);
        }
    }
    true
}

/// The verdict of [`lu_factor_flag_g`] when partial pivoting would swap rows of a block the
/// recording eliminates down its diagonal: neither regular (`1`) nor singular (`0`).
pub const LU_SWAPS: f64 = -1.0;
/// The verdict of [`lu_factor_host`] on a matrix refused for the size of its entries whose step is
/// accurate all the same: factored down its diagonal.
pub(crate) const LU_WEIGHED: f64 = 2.0;

thread_local! {
    /// The structure of the matrix a recorded stepper factors (`W = I/(γh) − J`): which of its
    /// entries the right-hand side's Jacobian can make nonzero, as read off the recorded
    /// right-hand side. A stepper that carries its Jacobian between bodies reads it back as
    /// variables, which no longer say which entries are literal zeros; this does.
    static JAC_PATTERN: std::cell::RefCell<Option<Vec<bool>>> =
        const { std::cell::RefCell::new(None) };
    /// Whose row swaps the solves being recorded take ([`Pivoting`]).
    static PIVOTING: std::cell::Cell<Swaps> = const { std::cell::Cell::new(Swaps::None) };
}

#[cfg(any(test, feature = "test-support"))]
thread_local! {
    /// Test switch: the recorded solves are the dense elimination (one block), as before the
    /// structure-preserving solve.
    pub static DENSE_SOLVE: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// Holds a Jacobian pattern (`JAC_PATTERN`, row-major `n × n`) for the recorded solves of its
/// scope.
pub struct JacPattern(Option<Vec<bool>>);

impl JacPattern {
    pub fn set(pattern: Vec<bool>) -> JacPattern {
        JacPattern(JAC_PATTERN.with(|p| p.replace(Some(pattern))))
    }
}

impl Drop for JacPattern {
    fn drop(&mut self) {
        JAC_PATTERN.with(|p| *p.borrow_mut() = self.0.take());
    }
}

/// Whose row swaps a recorded solve takes. A step recorded under one level says [`LU_SWAPS`] where
/// it needs the next.
#[derive(Clone, Copy, PartialEq)]
pub enum Swaps {
    /// None: the value solve and the blocks' both down the diagonal, on the entries that can fill.
    None,
    /// The whole matrix's, which the value solve follows as the value path does; the derivatives'
    /// solves stay down the diagonal of each block, by whose factors alone they are decided.
    Value,
    /// The blocks' too.
    Blocks,
}

/// Records the solves of its scope with these row swaps.
pub struct Pivoting(());

impl Pivoting {
    pub fn set(swaps: Swaps) -> Pivoting {
        PIVOTING.with(|p| p.set(swaps));
        Pivoting(())
    }
}

impl Drop for Pivoting {
    fn drop(&mut self) {
        PIVOTING.with(|p| p.set(Swaps::None));
    }
}

/// Whether the recorded solves of an `n × n` stepper matrix eliminate each block down its
/// diagonal, in the order that fills in least ([`least_fill`]), and touch the entries that
/// order can make nonzero only: operations of the recording itself ([`factor_down`]).
///
/// `W = I/(γh) − J` of a mass balance needs no swap at any `h`, in any order and in any units
/// ([`factor_down`]), so the pattern of its factors is the model's structure. Where another
/// model's pivot would move the factorization says so
/// ([`LU_SWAPS`]) and the driver takes the step recorded with the swaps ([`Swaps::Blocks`]).
fn down_the_diagonal(n: usize) -> bool {
    #[cfg(any(test, feature = "test-support"))]
    if DENSE_SOLVE.with(|c| c.get()) {
        return false;
    }
    PIVOTING.with(|p| p.get()) != Swaps::Blocks
        && JAC_PATTERN.with(|p| p.borrow().as_ref().is_some_and(|p| p.len() == n * n))
}

/// Whether the value solve too runs down the diagonal, no row of the whole matrix swapped.
fn none_swapped(n: usize) -> bool {
    down_the_diagonal(n) && PIVOTING.with(|p| p.get()) == Swaps::None
}

/// Whether the held pattern couples states both ways: only a block of two or more can swap.
pub fn pattern_couples(n: usize) -> bool {
    scc_blocks(&vec![1.0; n * n], n).iter().any(|b| b.len() > 1)
}

/// Whether entry `(i, j)` of the recorded matrix `a` is an exact zero in every lane: a literal
/// zero, or an off-diagonal entry of the held Jacobian pattern ([`JacPattern`]) the right-hand
/// side has no path for.
fn zero_entry<T: PkNum>(a: &[T], n: usize, i: usize, j: usize) -> bool {
    #[cfg(any(test, feature = "test-support"))]
    if DENSE_SOLVE.with(|c| c.get()) {
        return false;
    }
    structural_zero(a[i * n + j])
        || (i != j
            && JAC_PATTERN
                .with(|p| p.borrow().as_ref().is_some_and(|p| p.len() == n * n && !p[i * n + j])))
}

/// The strongly connected components of the matrix's structure — row `i` depends on column
/// `j` unless `a[i][j]` is a literal zero (a Jacobian entry the recording found no path for) —
/// in dependency order: a component comes after every component its rows read. A matrix
/// whose structure is one component (a dense one, or a recording that keeps its zeros) gives
/// one block.
fn scc_blocks<T: PkNum>(a: &[T], n: usize) -> Vec<Vec<usize>> {
    #[cfg(any(test, feature = "test-support"))]
    if DENSE_SOLVE.with(|c| c.get()) {
        return vec![(0..n).collect()];
    }
    struct Tarjan<'a> {
        adj: &'a [Vec<usize>],
        index: Vec<usize>,
        low: Vec<usize>,
        on: Vec<bool>,
        stack: Vec<usize>,
        next: usize,
        out: Vec<Vec<usize>>,
    }
    impl Tarjan<'_> {
        fn visit(&mut self, v: usize) {
            self.index[v] = self.next;
            self.low[v] = self.next;
            self.next += 1;
            self.stack.push(v);
            self.on[v] = true;
            for k in 0..self.adj[v].len() {
                let w = self.adj[v][k];
                if self.index[w] == usize::MAX {
                    self.visit(w);
                    self.low[v] = self.low[v].min(self.low[w]);
                } else if self.on[w] {
                    self.low[v] = self.low[v].min(self.index[w]);
                }
            }
            if self.low[v] == self.index[v] {
                let mut comp = Vec::new();
                while let Some(w) = self.stack.pop() {
                    self.on[w] = false;
                    comp.push(w);
                    if w == v {
                        break;
                    }
                }
                comp.sort_unstable();
                self.out.push(comp);
            }
        }
    }
    let adj: Vec<Vec<usize>> =
        (0..n).map(|i| (0..n).filter(|&j| j != i && !zero_entry(a, n, i, j)).collect()).collect();
    let mut t = Tarjan {
        adj: &adj,
        index: vec![usize::MAX; n],
        low: vec![0; n],
        on: vec![false; n],
        stack: Vec::new(),
        next: 0,
        out: Vec::new(),
    };
    for v in 0..n {
        if t.index[v] == usize::MAX {
            t.visit(v);
        }
    }
    if down_the_diagonal(n) {
        return t.out.iter().map(|b| least_fill(a, n, b)).collect();
    }
    t.out
}

/// Which entries of block `b`'s factors an elimination down its diagonal, in `b`'s order, can
/// make nonzero.
fn filled<T: PkNum>(a: &[T], n: usize, b: &[usize]) -> Vec<Vec<bool>> {
    let mut f: Vec<Vec<bool>> =
        b.iter().map(|&i| b.iter().map(|&j| i == j || !zero_entry(a, n, i, j)).collect()).collect();
    for k in 0..b.len() {
        for i in k + 1..b.len() {
            if f[i][k] {
                for j in k + 1..b.len() {
                    f[i][j] |= f[k][j];
                }
            }
        }
    }
    f
}

/// Block `b` in the order that fills in least, chosen a state at a time by the entries its
/// elimination touches (Markowitz 1957).
fn least_fill<T: PkNum>(a: &[T], n: usize, b: &[usize]) -> Vec<usize> {
    let mut left = b.to_vec();
    let mut m: Vec<Vec<bool>> =
        (0..n).map(|i| (0..n).map(|j| i == j || !zero_entry(a, n, i, j)).collect()).collect();
    let mut out = Vec::with_capacity(b.len());
    while !left.is_empty() {
        let cost = |&k: &usize| {
            let col = left.iter().filter(|&&i| m[i][k]).count() - 1;
            let row = left.iter().filter(|&&j| m[k][j]).count() - 1;
            col * row
        };
        let at = (0..left.len()).min_by_key(|&x| cost(&left[x])).expect("not empty");
        let k = left.remove(at);
        for &i in &left {
            if m[i][k] {
                for &j in &left {
                    m[i][j] |= m[k][j];
                }
            }
        }
        out.push(k);
    }
    out
}

/// The factorization of block `b` of `a`, as values: `[ok, pivots (k), LU (k·k)]`. A block of one
/// entry is its own (every block of a feed-forward system), regular where the host's would be:
/// past its tolerance, `1e-12·max(|a|, 1)`. `weighed`: 1 where the whole matrix was
/// ([`LU_WEIGHED`]), whose blocks have passed with it.
fn block_host<T: PkNum>(a: &[T], n: usize, b: &[usize], weighed: Option<T>) -> Vec<T> {
    let k = b.len();
    if let [i] = *b {
        let (d, one, zero) = (a[i * n + i].value_only(), T::from_f64(1.0), T::from_f64(0.0));
        let tol = T::from_f64(1e-12);
        use crate::sens::num::BranchCmp::{Eq, Gt};
        let mut ok = T::select_if(Gt, d.abs(), tol, one, zero);
        if let Some(w) = weighed {
            ok = T::select_if(Eq, w, one, one, ok);
        }
        return vec![ok.value_only(), zero, d];
    }
    let mut args: Vec<T> = Vec::with_capacity(k * k + 2);
    for &i in b {
        args.extend(b.iter().map(|&j| a[i * n + j]));
    }
    args.extend(weighed);
    args.push(T::from_f64(k as f64));
    T::host(crate::sens::num::HostFn::LuFactor, &args)
}

/// The factors (`k·k`) of the rows and columns `b` of the recorded matrix `a`, as values, from an
/// elimination down the diagonal over the entries it can fill, and whether that is what partial
/// pivoting gives or as stable: `1`, or [`LU_SWAPS`] and the identity.
///
/// Partial pivoting stays on the diagonal where every pivot is past its tolerance and no entry
/// below it is larger. `signs` accepts a second case. Off-diagonal entries `≤ 0` and pivots `> 0`
/// make the matrix an M-matrix, and an elimination step keeps the signs (it takes products of two
/// entries `≤ 0` off them). Some positive weights of the rows then make every column's diagonal
/// outweigh the rest of it, so pivoting on the weighted rows swaps nothing. For a mass balance
/// those weights are the volumes that turn concentrations into amounts, whatever units the model
/// is written in.
fn factor_down<T: PkNum>(a: &[T], n: usize, b: &[usize], signs: bool) -> (T, Vec<T>) {
    use crate::sens::num::BranchCmp::{Eq, Gt, Le};
    let k = b.len();
    let (zero, one) = (T::from_f64(0.0), T::from_f64(1.0));
    let fill = filled(a, n, b);
    let entry = |(r, c): (usize, usize)| match fill[r][c] {
        true => a[b[r] * n + b[c]].value_only(),
        false => zero,
    };
    let every = || (0..k).flat_map(|r| (0..k).map(move |c| (r, c)));
    let mut m: Vec<T> = every().map(entry).collect();
    let live = || every().filter(|&(r, c)| fill[r][c]);
    let largest = live().fold(one, |s, (r, c)| {
        let x = m[r * k + c].abs();
        T::select_if(Gt, x, s, x, s)
    });
    let tol = T::from_f64(1e-12) * largest;
    // `x cc y` on top of what held so far.
    let and = |cc, x, y, held| T::select_if(cc, x, y, held, zero);
    let mut mass = if signs { one } else { zero };
    for (r, c) in live().filter(|&(r, c)| signs && r != c) {
        mass = and(Le, m[r * k + c], zero, mass);
    }
    let mut pivots = one;
    for c in 0..k {
        let (p, size) = (m[c * k + c], m[c * k + c].abs());
        mass = and(Gt, p, tol, mass);
        pivots = and(Gt, size, tol, pivots);
        for r in (c + 1..k).filter(|&r| fill[r][c]) {
            pivots = and(Le, m[r * k + c].abs(), size, pivots);
            let f = m[r * k + c] / p;
            m[r * k + c] = f;
            for j in (c + 1..k).filter(|&j| fill[c][j]) {
                m[r * k + j] = m[r * k + j] - f * m[c * k + j];
            }
        }
    }
    let ok = T::select_if(Eq, mass, one, one, pivots);
    for (r, c) in live() {
        let id = if r == c { one } else { zero };
        m[r * k + c] = T::select_if(Eq, ok, one, m[r * k + c], id).value_only();
    }
    (T::select_if(Eq, ok, one, one, T::from_f64(LU_SWAPS)).value_only(), m)
}

/// Keep block `b`'s factorization `out` ([`block_host`]) in `piv`'s block region: its LU at the
/// block's own entries, its pivots (rows within the block) at its own columns.
fn store_block<T: PkNum>(piv: &mut [T], n: usize, b: &[usize], out: &[T]) {
    let k = b.len();
    let (lu, pv) = (n + 2 * n * n, n + 3 * n * n);
    for (c, &j) in b.iter().enumerate() {
        piv[pv + j] = out[1 + c];
        for (r, &i) in b.iter().enumerate() {
            piv[lu + i * n + j] = out[1 + k + r * k + c];
        }
    }
}

/// `x` solved against `a` by its block structure (`scc_blocks`) and the block factorizations
/// in `piv`: each block, in dependency order, takes the blocks before it off its right-hand side
/// (by the matrix's values: the factorization is a constant of the computation, as in
/// [`lu_solve_recorded`]) and is solved against its own LU. The solve reads only what the
/// matrix's structure lets it, so a lane that no path of nonzero entries reaches stays an exact
/// zero. One block is the dense solve.
fn structured_substitute<T: PkNum>(piv: &[T], n: usize, blocks: &[Vec<usize>], x: &mut [T]) {
    let (pv, lu, a) = (&piv[..n], &piv[n..n + n * n], &piv[n + n * n..n + 2 * n * n]);
    if blocks.len() <= 1 && !down_the_diagonal(n) {
        return lu_substitute(lu, pv, n, x);
    }
    let (blu, bpv) = (&piv[n + 2 * n * n..n + 3 * n * n], &piv[n + 3 * n * n..2 * n + 3 * n * n]);
    let mut done = vec![false; n];
    for b in blocks {
        for &i in b {
            for j in (0..n).filter(|&j| done[j] && !zero_entry(a, n, i, j)) {
                let sub = a[i * n + j].value_only() * x[j];
                x[i] = x[i] - sub;
            }
        }
        let k = b.len();
        let mut lb = Vec::with_capacity(k * k);
        for &i in b {
            lb.extend(b.iter().map(|&j| blu[i * n + j]));
        }
        let pb: Vec<T> = b.iter().map(|&j| bpv[j]).collect();
        let mut xb: Vec<T> = b.iter().map(|&i| x[i]).collect();
        if down_the_diagonal(n) {
            substitute_filled(&lb, &filled(a, n, b), &mut xb);
        } else {
            lu_substitute(&lb, &pb, k, &mut xb);
        }
        for (&i, v) in b.iter().zip(xb) {
            x[i] = v;
        }
        for &i in b {
            done[i] = true;
        }
    }
}

/// [`lu_factor_in_place_g`] whose verdict is a value: `1` when `m` factors, `0` when it is
/// singular, [`LU_SWAPS`] when it factors only with rows swapped that the recording leaves in
/// place. A recording type (#2786) takes the verdict as data rather than a guard — the
/// caller decides on it at run time (a Rosenbrock attempt is then rejected, as the value path
/// rejects it) — and factors a singular matrix as the identity, so a rejected attempt
/// computes finite values whose reverse carries no `0 · ∞`. `by`: what a step over `m` is weighed
/// by (`ode::rosenbrock::weigh`).
pub fn lu_factor_flag_g<T: PkNum>(m: &mut [T], piv: &mut [T], n: usize, by: &[T]) -> T {
    if !T::RECORDS_BRANCHES {
        return T::from_f64(if lu_factor_in_place_g(m, piv, n) { 1.0 } else { 0.0 });
    }
    use crate::sens::num::BranchCmp::Eq;
    let (zero, one) = (T::from_f64(0.0), T::from_f64(1.0));
    let number = |i: usize| T::from_f64(i as f64);
    let id = |i: usize, n: usize| if i / n == i % n { one } else { zero };
    let a = m[..n * n].to_vec();
    piv[n + n * n..n + 2 * n * n].copy_from_slice(&a);
    let (mut ok, weighed);
    // What is refused without the swaps goes on to the host's call, which weighs the step.
    let refused = if none_swapped(n) { T::from_f64(LU_SWAPS) } else { zero };
    if none_swapped(n) {
        let lu;
        (ok, lu) = factor_down(&a, n, &(0..n).collect::<Vec<_>>(), false);
        weighed = None;
        (0..n).for_each(|i| piv[i] = number(i));
        piv[n..n + n * n].copy_from_slice(&lu);
    } else {
        let mut args = a.clone();
        args.extend_from_slice(by);
        args.push(number(n));
        let out = T::host(crate::sens::num::HostFn::LuFactor, &args);
        let w = T::select_if(Eq, out[0], T::from_f64(LU_WEIGHED), one, zero);
        ok = T::select_if(Eq, w, one, one, out[0]);
        weighed = Some(w);
        for i in 0..n {
            piv[i] = T::select_if(Eq, ok, one, out[1 + i], number(i));
        }
        for i in 0..n * n {
            piv[n + i] = T::select_if(Eq, ok, one, out[1 + n + i], id(i, n));
        }
    }
    let blocks = scc_blocks(&a, n);
    if blocks.len() <= 1 && !down_the_diagonal(n) {
        return ok;
    }
    // Each block's factorization, the identity where the block does not factor; the verdict is
    // the matrix's and every block's, a singular matrix first.
    for b in &blocks {
        let k = b.len();
        let mut out = vec![zero; 1 + k + k * k];
        (0..k).for_each(|c| out[1 + c] = number(c));
        if down_the_diagonal(n) && k > 1 {
            let (stands, lu) = factor_down(&a, n, b, true);
            out[1 + k..].copy_from_slice(&lu);
            ok = T::select_if(Eq, ok, one, stands, ok);
        } else {
            let host = block_host(&a, n, b, weighed);
            for i in 1..out.len() {
                let same = if i <= k { out[i] } else { id(i - 1 - k, k) };
                out[i] = T::select_if(Eq, host[0], one, host[i], same);
            }
            ok = T::select_if(Eq, host[0], one, ok, refused);
        }
        store_block(piv, n, b, &out);
    }
    ok
}

/// `x` solved against the values' LU (`lu`, pivots `pv`: constants of the computation), as
/// [`lu_solve_body`] on `f64`: the swaps as selects on the pivot values.
fn lu_substitute<T: PkNum>(lu: &[T], pv: &[T], n: usize, x: &mut [T]) {
    use crate::sens::num::BranchCmp::Eq;
    for col in 0..n {
        for r in (col + 1)..n {
            let rr = T::from_f64(r as f64);
            let (a, b) = (x[col], x[r]);
            x[col] = T::select_if(Eq, pv[col], rr, b, a);
            x[r] = T::select_if(Eq, pv[col], rr, a, b);
        }
    }
    for col in 0..n {
        for r in (col + 1)..n {
            let sub = lu[r * n + col] * x[col];
            x[r] = x[r] - sub;
        }
    }
    for i in (0..n).rev() {
        let mut s = x[i];
        for c in (i + 1)..n {
            s = s - lu[i * n + c] * x[c];
        }
        x[i] = s / lu[i * n + i];
    }
}

/// [`lu_substitute`] with no row swapped and only the entries `fill` leaves.
fn substitute_filled<T: PkNum>(lu: &[T], fill: &[Vec<bool>], x: &mut [T]) {
    let n = x.len();
    for i in 1..n {
        for c in (0..i).filter(|&c| fill[i][c]) {
            x[i] = x[i] - lu[i * n + c] * x[c];
        }
    }
    for i in (0..n).rev() {
        for c in (i + 1..n).filter(|&c| fill[i][c]) {
            x[i] = x[i] - lu[i * n + c] * x[c];
        }
        x[i] = x[i] / lu[i * n + i];
    }
}

/// The most refinement steps a recorded solve can take: a second-order payload, a tangent
/// block and a reverse pass (`kernel_jit`'s gate orders).
const REFINE_STEPS: usize = 4;

/// A recording type's solve (#2786): the value `x₀` from the values' LU — the value path's
/// solve — and the derivatives from refinement steps `x ← x + LU⁻¹(b − A·x)`. With the
/// values' LU the step's derivative in `x` is `I − LU⁻¹A`, which has no value part, so each
/// step makes one more derivative order exact; the value stays `x₀`'s.
fn lu_solve_recorded<T: PkNum>(piv: &[T], n: usize, b: &mut [T]) {
    let (pv, lu, a) = (&piv[..n], &piv[n..n + n * n], &piv[n + n * n..n + 2 * n * n]);
    let blocks = scc_blocks(a, n);
    let mut x0: Vec<T> = b.iter().map(|v| v.value_only()).collect();
    if none_swapped(n) {
        // No row was swapped ([`lu_factor_flag_g`]): the same operations on the entries the
        // elimination can fill, the others exact zeros.
        substitute_filled(lu, &filled(a, n, &(0..n).collect::<Vec<_>>()), &mut x0);
    } else {
        lu_substitute(lu, pv, n, &mut x0);
    }
    // Refinement against the value factorization makes one more derivative order exact per
    // step; the reverse holds that factorization fixed, so it needs one step past the
    // forward's order. Step `k` is gated at order `k` (`RecHooks::order_gate`): a compiled
    // variant runs exactly the steps its order needs, a value forward none.
    let mut x = x0.clone();
    for k in 1..=REFINE_STEPS {
        let mut r: Vec<T> = (0..n)
            .map(|i| {
                let mut s = b[i];
                for j in (0..n).filter(|&j| !zero_entry(a, n, i, j)) {
                    s = s - a[i * n + j] * x[j];
                }
                s
            })
            .collect();
        structured_substitute(piv, n, &blocks, &mut r);
        for (xi, ri) in x.iter_mut().zip(&r) {
            *xi = T::order_gate(k as u8, *xi, *xi + *ri);
        }
    }
    // `x₀`'s value with `x`'s derivatives; a non-finite `x₀` (`x − x` would be `NaN` there,
    // where the value path returns `±∞`) is taken as it is.
    for i in 0..n {
        let carried = x0[i] + (x[i] - x[i].value_only());
        b[i] = T::select_if(
            crate::sens::num::BranchCmp::Lt,
            x0[i].abs(),
            T::from_f64(f64::INFINITY),
            carried,
            x0[i],
        );
    }
}

/// Solve `A·x = b` in place given the [`lu_factor_in_place_g`] factorization of `A`: `b` is
/// overwritten with `x`. Applies the recorded row swaps, forward-substitutes through the
/// unit-lower multipliers, then back-substitutes through `U`.
///
/// The permutation is applied as a **complete pass before** any elimination (LAPACK's
/// `dgetrs` order), not interleaved column by column. `lu_factor_in_place_g` swaps whole
/// rows — the stored multipliers of earlier columns move with them — so `L` is expressed in
/// the fully permuted row order and `b` has to be brought into that order first. Interleaving
/// silently produces a wrong answer as soon as a swap happens at a column other than the
/// first (it is invisible at `n = 2`, and on the Rosenbrock `W = I/(γh) − J`, which is
/// diagonally dominant at small `h` and rarely pivots at all).
// `col` walks the permutation, the multiplier column and the right-hand side together.
#[allow(clippy::needless_range_loop)]
pub fn lu_solve_in_place_g<T: PkNum>(m: &[T], piv: &[T], n: usize, b: &mut [T]) {
    if let (Some(m), Some(piv), Some(b)) = (as_f64(m), as_f64(piv), as_f64_mut(b)) {
        return lu_solve_f64(m, piv, n, b);
    }
    lu_solve_body(m, piv, n, b)
}

/// As [`lu_factor_f64`]: the `f64` solve at a literal `n`, once per stage.
#[inline]
fn lu_solve_f64(m: &[f64], piv: &[f64], n: usize, b: &mut [f64]) {
    at_literal_n!(n, |k| {
        if piv[k] == FULL {
            lu_solve_body(m, piv, k, b)
        } else {
            lu_solve_listed(m, piv, k, b)
        }
    })
}

/// [`lu_solve_in_place_g`] at `f64` for `n` right-hand sides at once: `b` is `n×n` row-major, a
/// column per system. Each column sees that solve's operations in its order, zeros skipped where
/// it skips them, so under a finite factorization a finite solution has the same bits (one that
/// overflowed can differ in the sign of a zero); a non-finite one is non-finite here too.
pub fn lu_solve_rows(m: &[f64], piv: &[f64], n: usize, b: &mut [f64]) {
    debug_assert!(m.len() == n * n && b.len() == n * n, "n×n row-major");
    for col in 0..n {
        let p = piv[col] as usize;
        if p != col {
            let (lo, hi) = b.split_at_mut(p.max(col) * n);
            lo[p.min(col) * n..][..n].swap_with_slice(&mut hi[..n]);
        }
    }
    let finite = m.iter().all(|v| v.is_finite());
    for col in 0..n {
        let (done, below) = b.split_at_mut((col + 1) * n);
        let x = &done[col * n..];
        // Subtracting a zero could still turn a `−0` into `+0`.
        let skip = finite && x.contains(&0.0);
        for (r, y) in below.chunks_exact_mut(n).enumerate() {
            let k = m[(col + 1 + r) * n + col];
            if k == 0.0 {
                continue;
            }
            if skip {
                for j in (0..n).filter(|&j| x[j] != 0.0) {
                    y[j] -= k * x[j];
                }
            } else {
                for j in 0..n {
                    y[j] -= k * x[j];
                }
            }
        }
    }
    for i in (0..n).rev() {
        let (up, solved) = b.split_at_mut((i + 1) * n);
        let y = &mut up[i * n..];
        for (c, x) in solved.chunks_exact(n).enumerate() {
            let k = m[i * n + i + 1 + c];
            if k == 0.0 {
                continue;
            }
            for j in 0..n {
                y[j] -= k * x[j];
            }
        }
        let d = m[i * n + i];
        for y in y {
            *y /= d;
        }
    }
}

#[inline(always)]
#[allow(clippy::needless_range_loop)]
fn lu_solve_body<T: PkNum>(m: &[T], piv: &[T], n: usize, b: &mut [T]) {
    debug_assert_eq!(m.len(), n * n, "factorization must be n×n row-major");
    debug_assert_eq!(b.len(), n, "right-hand side must have length n");
    if T::RECORDS_BRANCHES {
        return lu_solve_recorded(piv, n, b);
    }
    for col in 0..n {
        let p = piv[col].plain() as usize;
        if p != col {
            b.swap(col, p);
        }
    }
    for col in 0..n {
        // `b[col]` a structural zero multiplies the whole multiplier column below it.
        if skips_zeros::<T>()
            && structural_zero(b[col])
            && ((col + 1)..n).all(|r| all_finite(m[r * n + col]))
        {
            continue;
        }
        let b_finite = skips_zeros::<T>() && all_finite(b[col]);
        for r in (col + 1)..n {
            if b_finite && structural_zero(m[r * n + col]) {
                continue;
            }
            let sub = m[r * n + col] * b[col];
            b[r] = b[r] - sub;
        }
    }
    for i in (0..n).rev() {
        let mut s = b[i];
        for c in (i + 1)..n {
            if skips_zeros::<T>() && structural_zero(m[i * n + c]) && all_finite(b[c]) {
                continue;
            }
            s = s - m[i * n + c] * b[c];
        }
        b[i] = s / m[i * n + i];
    }
}

#[cfg(test)]
pub mod tests {
    use super::*;
    use crate::sens::dual2::Dual2;

    /// The pre-skip factor and solve: every update taken, structural zeros included.
    fn lu_reference<T: PkNum>(m: &[T], n: usize, b: &[T]) -> Option<Vec<T>> {
        let mut m = m.to_vec();
        let mut piv = vec![0usize; n];
        let scale = m.iter().fold(0.0_f64, |s, x| s.max(x.plain().abs())).max(1.0);
        for col in 0..n {
            let mut p = col;
            let mut best = m[col * n + col].plain().abs();
            for r in (col + 1)..n {
                if m[r * n + col].plain().abs() > best {
                    best = m[r * n + col].plain().abs();
                    p = r;
                }
            }
            if !(best > 1e-12 * scale) {
                return None;
            }
            piv[col] = p;
            if p != col {
                for c in 0..n {
                    m.swap(col * n + c, p * n + c);
                }
            }
            let pivot = m[col * n + col];
            for r in (col + 1)..n {
                let factor = m[r * n + col] / pivot;
                m[r * n + col] = factor;
                for c in (col + 1)..n {
                    let sub = factor * m[col * n + c];
                    m[r * n + c] = m[r * n + c] - sub;
                }
            }
        }
        let mut x = b.to_vec();
        for col in 0..n {
            x.swap(col, piv[col]);
        }
        for col in 0..n {
            for r in (col + 1)..n {
                let sub = m[r * n + col] * x[col];
                x[r] = x[r] - sub;
            }
        }
        for i in (0..n).rev() {
            let mut s = x[i];
            for c in (i + 1)..n {
                s = s - m[i * n + c] * x[c];
            }
            x[i] = s / m[i * n + i];
        }
        Some(x)
    }

    /// The elimination order of an arrow matrix, its hub declared first: the hub goes last, and
    /// the factors are nonzero where the matrix is. In the declared order they fill in whole.
    #[test]
    fn the_least_fill_order_takes_a_hub_last() {
        const N: usize = 6;
        let _p = JacPattern::set((0..N * N).map(|x| x / N == 0 || x % N == 0).collect());
        let a = vec![1.0; N * N];
        let blocks = scc_blocks(&a, N);
        assert_eq!(blocks.len(), 1);
        let live = |b: &[usize]| filled(&a, N, b).iter().flatten().filter(|&&x| x).count();
        assert_eq!(live(&blocks[0]), 3 * N - 2);
        assert_eq!(live(&(0..N).collect::<Vec<_>>()), N * N);
        assert!(blocks[0].iter().position(|&s| s == 0) >= Some(N - 2));
    }

    /// A mass balance swaps nothing in amounts or in concentrations, though partial pivoting
    /// does swap in the latter; its factors solve it. Without the signs the verdict is partial
    /// pivoting's: its factors to the bit where it swaps nothing, and otherwise, or for a singular
    /// matrix, the step with swaps.
    ///
    /// Mutations: `mass` never accepted -> the concentrations' rows ask for swaps; the sign test
    /// left out -> the last matrix is taken down its diagonal.
    #[test]
    fn a_mass_balance_needs_no_swap_in_any_units() {
        // Three organs of volume 60, 0.5 and 4 exchanging with one another; `1/(γh) = 0.2`.
        let (v, q) = ([60.0, 0.5, 4.0], [[0.0, 9.0, 2.0], [7.0, 0.0, 3.0], [4.0, 5.0, 0.0]]);
        let w = |unit: [f64; 3]| -> Vec<f64> {
            let mut w = vec![0.0; 9];
            for i in 0..3 {
                w[i * 3 + i] += 0.2;
                for j in (0..3).filter(|&j| j != i) {
                    // `q[i][j]` flows from `j` to `i` at `j`'s concentration.
                    w[i * 3 + j] -= q[i][j] / v[j] * unit[j] / unit[i];
                    w[j * 3 + j] += q[i][j] / v[j];
                }
            }
            w
        };
        let run = |a: &[f64], f: fn(&[f64], &mut Vec<f64>)| {
            let mut out = Vec::new();
            f(&[a, &[3.0]].concat(), &mut out);
            out
        };
        let down = |a: &[f64], signs: bool| factor_down(a, 3, &[0, 1, 2], signs);
        for (unit, swaps) in [([1.0; 3], false), (v, true)] {
            let a = w(unit);
            let ((ok, got), pivoted) = (down(&a, true), run(&a, lu_factor_host));
            assert_eq!(ok, 1.0);
            assert_eq!(pivoted[1..4] != [0.0, 1.0, 2.0], swaps, "{unit:?}");
            let (ok, plain) = down(&a, false);
            assert_eq!(ok, if swaps { LU_SWAPS } else { 1.0 });
            assert!(swaps || plain == pivoted[4..]);
            for i in 0..3 {
                for j in 0..3 {
                    let at = |r: usize, c: usize| got[r * 3 + c];
                    let lu: f64 = (0..=i.min(j))
                        .map(|k| if k == i { at(k, j) } else { at(i, k) * at(k, j) })
                        .sum();
                    assert!((lu - a[i * 3 + j]).abs() < 1e-14 * a[0].max(a[4]), "{i},{j}: {lu}");
                }
            }
        }
        let singular = [1.0, -1.0, 0.0, -1.0, 1.0, 0.0, 0.0, 0.0, 1.0];
        let id = [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0];
        assert_eq!(down(&singular, true), (LU_SWAPS, id.to_vec()));
        let other = [1.0, 0.2, 0.0, 3.0, 1.0, 0.0, 0.0, 0.0, 1.0];
        assert_eq!(down(&other, true).0, LU_SWAPS);
        assert_eq!(run(&other, lu_factor_host)[1], 1.0);
    }

    /// The structural-zero skips in the factor and both substitutions are exact on a sparse
    /// system — bit-identical to taking every update (`±0` identified) — and a zero that
    /// carries a derivative is still used, in `L` and in `U`. The system forces a row swap
    /// (column 0's largest entry is below the diagonal) and has non-zero upper entries, so the
    /// back substitution sees both kinds of zero. Mutations: drop `is_constant` from
    /// `structural_zero` → the jet-carrying zeros are skipped and the solve differs;
    /// skip every back-substitution term → the non-zero `U` entries are lost.
    #[test]
    fn lu_skips_structural_zeros_exactly_and_keeps_a_jet_carrying_zero() {
        use crate::sens::dual2::Dual2;
        let n = 4;
        let c = |v: f64| Dual2::<2>::constant(v);
        let d = |v: f64, g0: f64, g1: f64| Dual2::<2> { grad: [g0, g1], ..Dual2::constant(v) };
        let mut m = vec![c(0.0); n * n];
        m[0] = d(1.0, 1.0, 0.2); // pivot-swap: row 1 has the larger column-0 entry
        m[n] = d(3.0, 0.0, 0.5);
        m[n + 1] = d(2.5, 0.3, 0.0);
        m[1] = d(0.7, 0.0, 1.0); // non-zero U entry
        m[2] = d(0.0, 2.0, 0.0); // jet-carrying zero in U
        m[2 * n + 2] = d(4.0, 1.0, 0.0);
        m[2 * n + 1] = d(0.0, 0.0, 3.0); // jet-carrying zero in L
        m[n + 3] = c(0.25); // non-zero U entry, constant
        m[3 * n + 3] = d(5.0, 0.0, 0.4);
        m[3 * n + 2] = c(0.5);
        let b = vec![d(1.0, 0.0, 0.0), c(0.0), d(0.0, 0.5, 0.0), c(2.0)];
        let mut got = b.clone();
        let mut mm = m.clone();
        let mut piv = vec![c(0.0); n];
        assert!(lu_factor_in_place_g(&mut mm, &mut piv, n));
        assert_eq!(piv[0].value, 1.0, "premise: column 0 pivots on row 1");
        lu_solve_in_place_g(&mm, &piv, n, &mut got);
        let want = lu_reference(&m, n, &b).unwrap();
        let norm = |x: f64| if x == 0.0 { 0 } else { x.to_bits() };
        for (g, w) in got.iter().zip(&want) {
            assert_eq!(norm(g.value), norm(w.value));
            for k in 0..2 {
                assert_eq!(norm(g.grad[k]), norm(w.grad[k]));
            }
        }
    }

    /// The pivot storage of the factors `m` with no row swapped, every entry listed.
    fn unswapped(m: &[f64], n: usize) -> Vec<f64> {
        let mut piv = vec![f64::from_bits(u64::MAX); lu_piv_len::<f64>(n)];
        (0..n).for_each(|c| piv[c] = c as f64);
        let masks = piv[lu_piv_len::<f64>(n) - n * n.div_ceil(64)..].to_vec();
        list_entries(m, &masks, &mut piv[n..], n);
        piv
    }

    /// The `f64` factor and solve over the entries that can be nonzero are the generic body's,
    /// which visits all of them, to the bit (but the sign of a factor's zero, which no solve reads): sparse and full systems of
    /// 1 to 70 states, half of them with a small diagonal so that rows swap, some with an entry
    /// that overflows on the way. Mutations: the masks not swapped with their rows; an updated
    /// row not taking the pivot row's columns (the fill-in); no full row beside a number that is
    /// not finite, in the factor or in either substitution; a zero unknown not passed over.
    #[test]
    fn the_masked_lu_is_the_dense_one_to_the_bit() {
        let mut state = 7u64;
        let mut unit = || {
            state = state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            (state >> 11) as f64 / (1u64 << 53) as f64
        };
        let same = |x: f64, y: f64| x == y && (x == 0.0 || x.to_bits() == y.to_bits());
        let alike = |x: &f64, y: &f64| same(*x, *y) || x.is_nan() && y.is_nan();
        let (mut swaps, mut solved, mut broken, mut listed) = (0, 0, 0, 0);
        for case in 0..9000 {
            let n = if case % 100 == 0 { 60 + case / 100 % 11 } else { 1 + case % 13 };
            let (share, small) = (0.1 + 0.9 * unit() * unit(), case % 2 == 0);
            // Whole numbers cancel to exact zeros, which the dense code passes over too.
            let whole = case % 3 == 0;
            let mut a: Vec<f64> = (0..n * n)
                .map(|x| match (x / n == x % n, unit() < share) {
                    (_, true) if whole => (7.0 * unit()).floor() - 3.0,
                    (true, _) => (0.5 + unit()) * if small { 1e-3 } else { 8.0 },
                    (_, true) => 2.0 * unit() - 1.0,
                    _ => [0.0, -0.0][usize::from(unit() < 0.5)],
                })
                .collect();
            if case % 5 == 0 {
                for _ in 0..n {
                    let at = (unit() * (n * n) as f64) as usize;
                    a[at] *= 1.7e308;
                }
            }
            let (mut m, mut d) = (a.clone(), a);
            let mut piv = vec![0.0; lu_piv_len::<f64>(n)];
            let mut full = piv.clone();
            let ok = lu_factor_f64(&mut m, &mut piv, n);
            assert_eq!(ok, lu_factor_body(&mut d, &mut full, n), "case {case}");
            if !ok {
                continue;
            }
            assert_eq!(piv[..n], full[..n], "case {case}");
            assert!(m.iter().zip(&d).all(|(x, y)| alike(x, y)), "case {case}: factors");
            swaps += piv[..n].iter().enumerate().filter(|(c, &p)| *c != p as usize).count();
            let mut b: Vec<f64> =
                (0..n).map(|_| [unit() - 0.5, 0.0, -0.0][(4.0 * unit()) as usize % 3]).collect();
            if case % 7 == 0 {
                b[case % n] = f64::INFINITY;
            }
            let mut want = b.clone();
            listed += usize::from(piv[n] != FULL);
            lu_solve_f64(&m, &piv, n, &mut b);
            lu_solve_body(&d, &full, n, &mut want);
            let exact = |x: &f64, y: &f64| x.to_bits() == y.to_bits() || x.is_nan() && y.is_nan();
            assert!(b.iter().zip(&want).all(|(x, y)| exact(x, y)), "case {case}: {b:?} {want:?}");
            let finite = want.iter().all(|x| x.is_finite());
            (solved, broken) = (solved + usize::from(finite), broken + usize::from(!finite));
        }
        let counts = [swaps, solved, broken, listed, solved + broken - listed];
        assert!(counts.iter().all(|&c| c > 50), "{counts:?}");
    }

    /// A skipped row still stores its multiplier, so the factorization keeps the dense
    /// code's sign: `+0` under a negative pivot is stored as `0 / −2 = −0`, exactly as the
    /// row update would have written it. Mutation: skip without storing → `+0` stays.
    #[test]
    fn a_skipped_lu_row_keeps_the_dense_multiplier_sign() {
        let n = 2;
        let mut m = vec![-2.0, 1.0, 0.0, 3.0];
        let mut piv = vec![0.0; lu_piv_len::<f64>(n)];
        assert!(lu_factor_in_place_g(&mut m, &mut piv, n));
        assert_eq!(piv[0], 0.0, "premise: no swap");
        let want = 0.0_f64 / -2.0;
        assert!(want.is_sign_negative(), "premise: the dense multiplier is −0");
        assert_eq!(m[2].to_bits(), want.to_bits(), "multiplier {}", m[2]);
    }

    /// A structural zero is skipped only against a finite factor. With an infinite multiplier
    /// column and a structurally-zero right-hand side entry, the dense solve propagates
    /// `0·inf = NaN`; skipping the zero would hand back a finite answer to a diverged system.
    /// Mutation: drop the `all_finite` guards → the solution is finite and this fails.
    #[test]
    fn lu_does_not_skip_a_zero_against_an_infinite_factor() {
        let n = 2;
        let m = vec![1.0, 0.0, f64::INFINITY, 1.0];
        let mut mm = m.clone();
        // Pivoting would move the inf row up; bypass the factor and solve the unit-lower
        // system directly, as a Rosenbrock stage solve with an overflowed entry does.
        mm[2] = f64::INFINITY;
        let piv = unswapped(&mm, n);
        let mut b = vec![0.0, 1.0];
        lu_solve_in_place_g(&mm, &piv, n, &mut b);
        let want = lu_reference_solve_only(&mm, &piv, n, &[0.0, 1.0]);
        assert!(want.iter().any(|v| v.is_nan()), "premise: the dense solve is NaN");
        assert!(b.iter().any(|v| v.is_nan()), "the skip hid a NaN: {b:?}");
    }

    /// The factor's skip is guarded by the pivot row. An `inf` there can only arise mid-
    /// elimination (any `inf` input makes the singularity tolerance infinite and the factor
    /// rejects up front), so: finite entries near `f64::MAX` whose column-0 update overflows
    /// row 1's `U` entry to `inf`, with a structural zero below it in column 1. The dense
    /// update writes `1e300 − 0·inf = NaN` there. Mutation: drop `pivot_row_finite` → the
    /// row is skipped and stays `1e300`.
    #[test]
    fn lu_factor_does_not_skip_a_zero_against_an_overflowed_pivot_row() {
        let n = 3;
        let mut m = vec![
            1e300, 0.0, 1.5e308, //
            -1e300, 1e300, 1.5e308, //
            0.0, 0.0, 1e300,
        ];
        let mut piv = vec![0.0; lu_piv_len::<f64>(n)];
        // Column 2's pivot is then NaN, so the factor rejects; what it wrote must match dense.
        let _ = lu_factor_in_place_g(&mut m, &mut piv, n);
        assert_eq!(piv[..2], [0.0, 1.0], "premise: no swaps");
        assert!(m[5].is_infinite(), "premise: row 1's U entry overflowed: {m:?}");
        assert!(m[8].is_nan(), "the skip hid 1e300 − 0·inf: {m:?}");
    }

    /// Column 0's updates overflow the two rows below to `−inf` in column 1, whose multiplier is
    /// then `NaN`: the dense code turns all of row 2 to `NaN` and refuses the matrix at the last
    /// pivot. Row 1 has a zero in column 2, so passing over it would leave row 2's entry there
    /// finite. Mutation: go on after a `NaN` multiplier -> the matrix is accepted.
    #[test]
    fn a_multiplier_that_is_not_a_number_refuses_the_matrix() {
        let (n, h) = (3, 1.7e308);
        let a = [h, h, 0.0, h, -h, 0.0, h, -h, -h];
        for factor in [lu_factor_f64, lu_factor_body::<f64>] {
            let mut piv = vec![0.0; lu_piv_len::<f64>(n)];
            assert!(!factor(&mut a.to_vec(), &mut piv, n));
            assert_eq!(
                piv[..2],
                [0.0, 1.0],
                "premise: refused at the last pivot or by the multiplier"
            );
        }
    }

    /// The forward substitution's per-entry skip is guarded by the solved entry: a
    /// structural-zero multiplier below an `inf` right-hand side is `0·inf = NaN` in the
    /// dense update. Mutation: drop `b_finite` → the update is skipped and `b[1]` stays 1.
    #[test]
    fn lu_forward_substitution_does_not_skip_a_zero_against_an_infinite_entry() {
        let n = 2;
        let m = vec![1.0, 0.0, 0.0, 1.0];
        let piv = unswapped(&m, n);
        let mut b = vec![f64::INFINITY, 1.0];
        lu_solve_in_place_g(&m, &piv, n, &mut b);
        let want = lu_reference_solve_only(&m, &piv, n, &[f64::INFINITY, 1.0]);
        assert!(want[1].is_nan(), "premise: dense {want:?}");
        assert!(b[1].is_nan(), "the skip hid 0·inf: {b:?}");
    }

    /// The back substitution's skip is guarded by the solved entry: a structural zero in
    /// `U` against an `inf` component of the solution is `NaN` in the dense sum. Mutation:
    /// drop `all_finite(b[c])` → the term is skipped and `x[0]` comes out finite.
    #[test]
    fn lu_back_substitution_does_not_skip_a_zero_against_an_infinite_entry() {
        let n = 2;
        let m = vec![1.0, 0.0, 0.0, 1e-300];
        let piv = unswapped(&m, n);
        let mut b = vec![1.0, 1e10];
        lu_solve_in_place_g(&m, &piv, n, &mut b);
        let want = lu_reference_solve_only(&m, &piv, n, &[1.0, 1e10]);
        assert!(want[1].is_infinite() && want[0].is_nan(), "premise: dense {want:?}");
        assert!(b[0].is_nan(), "the skip hid 0·inf: {b:?}");
    }

    /// The pre-skip substitutions alone, on a given factorization.
    fn lu_reference_solve_only(m: &[f64], piv: &[f64], n: usize, b: &[f64]) -> Vec<f64> {
        let mut x = b.to_vec();
        for col in 0..n {
            x.swap(col, piv[col] as usize);
        }
        for col in 0..n {
            for r in (col + 1)..n {
                x[r] -= m[r * n + col] * x[col];
            }
        }
        for i in (0..n).rev() {
            let mut s = x[i];
            for c in (i + 1)..n {
                s -= m[i * n + c] * x[c];
            }
            x[i] = s / m[i * n + i];
        }
        x
    }

    /// A 2×2 system whose entries mix both parameters (so `x(p)` is genuinely nonlinear in
    /// `p` and the Hessian is nonzero), built generically so the same source runs at `f64`
    /// (finite-difference reference) and `Dual2` (analytic grad + Hessian under test).
    fn build<T: PkNum>(p0: T, p1: T) -> ([T; 4], [T; 2]) {
        let a = [T::from_f64(2.0) + p0, T::from_f64(1.0), p1 * p1, T::from_f64(3.0) + p0 * p1];
        let b = [p0, T::from_f64(1.0) + p1];
        (a, b)
    }

    fn solve_val(p0: f64, p1: f64, comp: usize) -> f64 {
        let (a, b) = build::<f64>(p0, p1);
        solve_linear_system_g::<f64>(&a, &b, 2).expect("nonsingular")[comp]
    }

    #[test]
    fn dual_solve_grad_and_hessian_match_fd() {
        let (p0, p1) = (1.3, 0.7);
        let (a, b) = build::<Dual2<2>>(Dual2::<2>::var(p0, 0), Dual2::<2>::var(p1, 1));
        let x = solve_linear_system_g::<Dual2<2>>(&a, &b, 2).expect("nonsingular");

        for comp in 0..2 {
            approx::assert_relative_eq!(
                x[comp].value,
                solve_val(p0, p1, comp),
                max_relative = 1e-12
            );
        }

        // First order vs central FD of the f64 solve.
        let hg = 1e-6;
        for comp in 0..2 {
            let g0 = (solve_val(p0 + hg, p1, comp) - solve_val(p0 - hg, p1, comp)) / (2.0 * hg);
            let g1 = (solve_val(p0, p1 + hg, comp) - solve_val(p0, p1 - hg, comp)) / (2.0 * hg);
            approx::assert_relative_eq!(x[comp].grad[0], g0, max_relative = 1e-6, epsilon = 1e-8);
            approx::assert_relative_eq!(x[comp].grad[1], g1, max_relative = 1e-6, epsilon = 1e-8);
        }

        // Second order vs FD (3-point diagonal, 4-point mixed) — the FOCEI Hessian path.
        let hh = 1e-4;
        for comp in 0..2 {
            let f = |q0: f64, q1: f64| solve_val(q0, q1, comp);
            let hxx = (f(p0 + hh, p1) - 2.0 * f(p0, p1) + f(p0 - hh, p1)) / (hh * hh);
            let hyy = (f(p0, p1 + hh) - 2.0 * f(p0, p1) + f(p0, p1 - hh)) / (hh * hh);
            let hxy = (f(p0 + hh, p1 + hh) - f(p0 + hh, p1 - hh) - f(p0 - hh, p1 + hh)
                + f(p0 - hh, p1 - hh))
                / (4.0 * hh * hh);
            approx::assert_relative_eq!(
                x[comp].hess[0][0],
                hxx,
                max_relative = 1e-4,
                epsilon = 1e-5
            );
            approx::assert_relative_eq!(
                x[comp].hess[1][1],
                hyy,
                max_relative = 1e-4,
                epsilon = 1e-5
            );
            approx::assert_relative_eq!(
                x[comp].hess[0][1],
                hxy,
                max_relative = 1e-4,
                epsilon = 1e-5
            );
            // Symmetry of the returned Hessian.
            approx::assert_relative_eq!(
                x[comp].hess[0][1],
                x[comp].hess[1][0],
                max_relative = 1e-12
            );
        }
    }

    #[test]
    fn singular_matrix_returns_none() {
        // Rank-deficient: row 2 = 2 × row 1.
        let a = [1.0, 2.0, 2.0, 4.0];
        let b = [1.0, 2.0];
        assert!(solve_linear_system_g::<f64>(&a, &b, 2).is_none());
    }

    #[test]
    fn pivoting_handles_zero_leading_diagonal() {
        // A zero (0,0) pivot forces a row swap; the solve must still be exact.
        // [[0,1],[1,0]]·x = [2,3]  ⇒  x = [3,2].
        let a = [0.0, 1.0, 1.0, 0.0];
        let b = [2.0, 3.0];
        let x = solve_linear_system_g::<f64>(&a, &b, 2).expect("nonsingular after pivot");
        approx::assert_relative_eq!(x[0], 3.0, max_relative = 1e-12);
        approx::assert_relative_eq!(x[1], 2.0, max_relative = 1e-12);
    }

    #[test]
    fn identity_solve_returns_rhs() {
        let a = [1.0, 0.0, 0.0, 1.0];
        let b = [3.5, -2.0];
        let x = solve_linear_system_g::<f64>(&a, &b, 2).expect("nonsingular");
        assert_eq!(x, vec![3.5, -2.0]);
    }

    /// Every column of a solve by rows has the bits of its own solve: a pivoting system, a
    /// triangular one, zeros of either sign in the right-hand sides.
    #[test]
    fn a_solve_by_rows_is_the_column_solves_bit_for_bit() {
        let pivoting = [0.0, 2.0, 1.0, 3.0, -1.0, 4.0, 2.0, 5.0, -3.0];
        let chain = [2.0, 0.0, 0.0, -1.5, 2.5, 0.0, 0.0, -0.7, 3.0];
        let b = [1.0, -0.0, 0.0, -4.0, -0.0, 7.0, 0.3, 0.0, -0.0];
        for a in [pivoting, chain] {
            let (mut lu, mut piv) = (a.to_vec(), vec![0.0; lu_piv_len::<f64>(3)]);
            assert!(lu_factor_in_place_g::<f64>(&mut lu, &mut piv, 3));
            let mut rows = b;
            lu_solve_rows(&lu, &piv, 3, &mut rows);
            for j in 0..3 {
                let mut x = [b[j], b[3 + j], b[6 + j]];
                lu_solve_in_place_g::<f64>(&lu, &piv, 3, &mut x);
                for i in 0..3 {
                    assert_eq!(rows[i * 3 + j].to_bits(), x[i].to_bits(), "({i}, {j}) of {a:?}");
                }
            }
        }
    }

    /// One factorization reused across several right-hand sides must be **bit-identical** to
    /// re-eliminating per right-hand side — that equality is what lets the Rosenbrock
    /// steppers pay for the `O(n³)` elimination once per step and back-solve it per stage.
    ///
    /// The matrix is chosen to pivot **twice**: a zero leading entry swaps at column 0 and
    /// the growth in column 1 swaps again at column 1. That second swap is the case an
    /// interleaved (rather than up-front) permutation gets wrong, and it cannot be caught at
    /// `n = 2` — hence the residual check against `A` itself rather than only cross-checking
    /// the two entry points, which share an implementation.
    #[test]
    fn lu_reuse_matches_per_rhs_elimination() {
        let a = [0.0, 2.0, 1.0, 3.0, -1.0, 4.0, 2.0, 5.0, -3.0];
        let rhs_set = [[1.0, 2.0, 3.0], [-4.0, 0.5, 7.0], [0.0, 0.0, 1.0]];

        let mut lu = a.to_vec();
        let mut piv = vec![0.0; lu_piv_len::<f64>(3)];
        assert!(lu_factor_in_place_g::<f64>(&mut lu, &mut piv, 3));

        for b in rhs_set {
            let mut x = b.to_vec();
            lu_solve_in_place_g::<f64>(&lu, &piv, 3, &mut x);
            let reference = solve_linear_system_g::<f64>(&a, &b, 3).expect("nonsingular");
            assert_eq!(x, reference);
            // …and it really solves the system.
            for r in 0..3 {
                let ax: f64 = (0..3).map(|c| a[r * 3 + c] * x[c]).sum();
                approx::assert_relative_eq!(ax, b[r], epsilon = 1e-12);
            }
        }
    }

    /// A NaN entry (a diverged Jacobian reaching the Rosenbrock `W`) must be rejected by the
    /// pivot test rather than sliding through the comparison and producing NaN "solutions".
    #[test]
    fn non_finite_matrix_is_rejected() {
        let a = [f64::NAN, 1.0, 1.0, 1.0];
        let mut m = a.to_vec();
        let mut piv = vec![0.0; lu_piv_len::<f64>(2)];
        assert!(!lu_factor_in_place_g::<f64>(&mut m, &mut piv, 2));
        assert!(solve_linear_system_g::<f64>(&a, &[1.0, 1.0], 2).is_none());
    }

    /// An infinite entry is singular wherever it stands, on the diagonal or off it: as a pivot it
    /// made every solution zero, which a stepper takes for a system at rest. Both eliminations.
    /// Mutation: a tolerance relative to what the elimination takes off a pivot.
    #[test]
    fn an_infinite_entry_is_singular() {
        let w = [2.0, -0.5, -0.1, -0.3, 3.0, -0.2, -0.4, -0.6, 4.0];
        for at in 0..9 {
            for x in [f64::INFINITY, f64::NEG_INFINITY, f64::NAN] {
                let mut a = w;
                a[at] = x;
                let (mut m, mut piv) = (a, vec![0.0; lu_piv_len::<f64>(3)]);
                assert!(!lu_factor_in_place_g::<f64>(&mut m, &mut piv, 3), "{a:?}");
                for signs in [false, true] {
                    assert_eq!(factor_down(&a, 3, &[0, 1, 2], signs).0, LU_SWAPS, "{a:?}");
                }
            }
            // A state alone in its row and column: no elimination meets the entry.
            let mut a = [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0];
            a[at] = f64::INFINITY;
            assert!(solve_linear_system_g(&a, &[1.0; 3], 3).is_none(), "{a:?}");
        }
    }

    /// `1 − 1` to rounding is no pivot: the steady state of a state that never leaves came out as
    /// 1e18 from a tolerance that saw no number near one in its row. Mutation: as above.
    #[test]
    fn a_pivot_of_rounding_is_singular() {
        for a in [[1.1e-16, 0.0, 0.7, 0.4], [0.7, 0.4, 1.1e-16, 0.0], [0.4, 0.7, 0.0, 1.1e-16]] {
            assert!(solve_linear_system_g(&a, &[1.0, 1.0], 2).is_none(), "{a:?}");
        }
    }
}
