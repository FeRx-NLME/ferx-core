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
pub enum MatOp {
    /// `C = A·B`: inputs `A`, `B`.
    Mul,
    /// `X = Q⁻¹·P`: inputs `Q`, `P`.
    Solve,
}

/// A matrix call: its operation and size.
pub struct MatSpec {
    pub(super) op: MatOp,
    pub(super) n: usize,
    /// The entries the call's two matrices hold at the recording point (`A` and `B` of a
    /// product, `Q` and `X` of a solve). `None`: every run looks for them itself.
    pub(super) pattern: Option<Arc<Pattern>>,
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
/// `Σ κ·a_p·b_q`. First every lane's `(L, L, 0)`, then every `(L, 0, L)` past the value's, both
/// with `κ = 1` and in lane order, then the terms of two derivative lanes ([`cross`]). A lane
/// sums its terms in this order.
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
    out.sort_by_key(|&(l, p, q, _)| match (p, q) {
        (_, 0) => (0, l),
        (0, _) => (1, l),
        _ => (2, 0),
    });
    out
}

/// The entries of a [`kappa`] table over `l` lanes that multiply two derivative lanes.
fn cross(l: usize, kap: &[(usize, usize, usize, f64)]) -> &[(usize, usize, usize, f64)] {
    &kap[2 * l - 1..]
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
fn count_terms(run: usize, dense: usize) {
    MAT_TERMS.with(|c| {
        let (r, d) = c.get();
        c.set((r + run as u64, d + dense as u64));
    });
}

/// The lane tables of one layout, built once per thread: rebuilt on every call they cost more
/// than a small product (#3003).
struct Tables {
    /// [`kappa`]: every lane's entries.
    kap: Vec<(usize, usize, usize, f64)>,
    /// [`kappa_base`]: the base layout's.
    base: Vec<(usize, usize, usize, f64)>,
    /// `kap` by its result lane, and by its right factor's: a solve runs lane by lane, and
    /// scanning the whole table at each made it quadratic in the lanes.
    by_out: ByLane,
    by_right: ByLane,
}

/// The entries of a [`kappa`] table grouped by one of their lanes, each group in the table's
/// order.
struct ByLane {
    terms: Vec<(usize, usize, usize, f64)>,
    /// Lane `l`'s group is `terms[starts[l]..starts[l + 1]]`.
    starts: Vec<usize>,
}

impl ByLane {
    fn new(
        l: usize, kap: &[(usize, usize, usize, f64)],
        lane: impl Fn(&(usize, usize, usize, f64)) -> usize,
    ) -> ByLane {
        let mut terms = kap.to_vec();
        terms.sort_by_key(&lane); // stable: the table's order within a lane
        let starts = (0..=l).map(|x| terms.partition_point(|t| lane(t) < x)).collect();
        ByLane { terms, starts }
    }

    fn of(&self, l: usize) -> &[(usize, usize, usize, f64)] {
        &self.terms[self.starts[l]..self.starts[l + 1]]
    }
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
        let (l, kap) = (layout.lanes(), kappa(layout));
        let x = std::rc::Rc::new(Tables {
            by_out: ByLane::new(l, &kap, |t| t.0),
            by_right: ByLane::new(l, &kap, |t| t.2),
            kap,
            base: kappa_base(layout),
        });
        t.push((layout, x.clone()));
        x
    })
}

/// Free this thread's lane tables (`kernel_jit::release_thread_caches`, #3077): one per layout
/// the thread ever served, so a long-lived worker would otherwise keep every derivative width
/// of every fit. A call running right now keeps its own (`Rc`); the next builds anew.
pub(super) fn release_thread_tables() {
    let _ = TABLES.try_with(|t| t.try_borrow_mut().map(|mut t| *t = Vec::new()));
    let _ = PATTERNS.try_with(|t| t.try_borrow_mut().map(|mut t| t.clear()));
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
    /// The words of a row's or column's mask.
    words: usize,
    /// The masks: of the rows (bit `j` of row `i`: entry `(i, j)` has a nonzero lane), then of
    /// the columns. In `large` past 64 states.
    small: [u64; 128],
    large: Vec<u64>,
    /// Whether every lane of every entry is finite.
    finite: bool,
    n: usize,
}

impl Support {
    /// No entry of an `n×n` matrix.
    fn none(n: usize) -> Self {
        let words = n.div_ceil(64);
        let large = if words > 1 { vec![0; 2 * n * words] } else { Vec::new() };
        Support { words, small: [0; 128], large, finite: true, n }
    }
    /// Every entry of an `n×n` matrix that is not finite: nothing is skipped.
    fn full(n: usize) -> Self {
        let mut s = Self::none(n);
        s.finite = false;
        for k in 0..2 * n * n {
            let (r, b) = (k / n, k % n);
            let w = r * s.words + b / 64;
            s.masks()[w] |= 1 << (b % 64);
        }
        s
    }
    fn masks(&mut self) -> &mut [u64] {
        if self.words > 1 {
            &mut self.large
        } else {
            &mut self.small
        }
    }
    /// The supports of `m` (`n×n`, `l` lanes per entry), in one pass.
    fn of(m: &[f64], n: usize, l: usize) -> Self {
        #[cfg(test)]
        SUPPORTS.with(|c| c.set(c.get() + 1));
        let mut s = Self::none(n);
        let words = s.words;
        // Branch-free on the bits: a value is nonzero when any bit but the sign is set, and
        // non-finite when its exponent is all ones, so that one more carries into the sign.
        const EXP: u64 = 0x7ff << 52;
        let mut carry = 0;
        let masks = s.masks();
        for (i, row) in m[..n * n * l].chunks_exact(n * l).enumerate() {
            carry |= row.iter().fold(0, |o, v| o | ((v.to_bits() & EXP) + (1 << 52)));
            for (j, lanes) in row.chunks_exact(l).enumerate() {
                let any = lanes.iter().fold(0, |o, v| o | v.to_bits());
                let nonzero = (any << 1 != 0) as u64;
                masks[i * words + j / 64] |= nonzero << (j % 64);
                masks[(n + j) * words + i / 64] |= nonzero << (i % 64);
            }
        }
        s.finite = carry >> 63 == 0;
        s
    }
    /// The supports of a call's two matrices, full when either is not finite: `∞·0` has to
    /// fail the call.
    fn of_pair(a: &[f64], b: &[f64], n: usize, l: usize) -> (Self, Self) {
        let (sa, sb) = (Self::of(a, n, l), Self::of(b, n, l));
        if sa.finite && sb.finite {
            (sa, sb)
        } else {
            (Self::full(n), Self::full(n))
        }
    }
    #[inline(always)]
    fn mask(&self, r: usize) -> &[u64] {
        let masks: &[u64] = if self.words > 1 { &self.large } else { &self.small };
        &masks[r * self.words..][..self.words]
    }
}

#[cfg(test)]
thread_local! {
    /// The supports this thread has looked for, not taken from a [`Pattern`].
    pub(super) static SUPPORTS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

/// Which entries of a lane-stacked `n×n` matrix a kernel visits, row by row and column by
/// column, both in increasing order.
trait Entries {
    fn row(&self, i: usize) -> impl Iterator<Item = usize> + '_;
    fn col(&self, j: usize) -> impl Iterator<Item = usize> + '_;
    /// Whether every lane of the matrix is finite.
    fn finite(&self) -> bool;
}

impl Entries for Support {
    #[inline(always)]
    fn row(&self, i: usize) -> impl Iterator<Item = usize> + '_ {
        Bits::of(self.mask(i))
    }
    /// The rows of column `j`'s entries.
    #[inline(always)]
    fn col(&self, j: usize) -> impl Iterator<Item = usize> + '_ {
        Bits::of(self.mask(self.n + j))
    }
    #[inline(always)]
    fn finite(&self) -> bool {
        self.finite
    }
}

/// `$body` at a literal lane count `$k` up to 9 (the lane loops unrolled), at run-time past.
macro_rules! at_lanes {
    ($l:expr, |$k:ident| $body:expr) => {
        at_lanes!(@ $l, $k, $body, 1 2 3 4 5 6 7 8 9)
    };
    (@ $l:expr, $k:ident, $body:expr, $($n:literal)*) => {
        match $l {
            $($n => { let $k = $n; $body })*
            $k => $body,
        }
    };
}

/// A call's two matrices as the recording saw them: the entries its kernels visit, listed once.
///
/// **Why the lists stand in for a [`Support`] of the values at run time.** A call may visit any
/// superset of the nonzero entries of finite matrices: the extra terms add `±0` to an
/// accumulator that started at `+0`. So each run only checks that nothing outside the lists
/// is nonzero and that every lane is finite ([`Listed::admits`]), which is one pass with no
/// branch per entry. A run that fails the check (a parameter value at which an entry the
/// recording saw as zero is not, or a non-finite factor) looks for the entries itself, as a
/// call with no pattern does. Which entries the recording saw therefore decides only the time.
pub(super) struct Pattern {
    a: Listed,
    b: Listed,
}

/// The entries of one matrix ([`Pattern`]).
#[derive(Debug, PartialEq, Eq, Hash)]
struct Listed {
    /// Row `i`'s columns are `idx[start[i]..start[i + 1]]`; column `j`'s rows follow, at
    /// `n + j`.
    idx: Vec<u32>,
    start: Vec<u32>,
    /// Per entry (row-major), all ones where it is in none of those lists, else zero.
    outside: Vec<u64>,
}

impl Listed {
    /// The nonzero entries of the row-major `n×n` values `m`.
    fn of(m: &[f64], n: usize) -> Self {
        let (mut idx, mut start) = (Vec::new(), vec![0]);
        for i in 0..n {
            idx.extend((0..n).filter(|&j| m[i * n + j] != 0.0).map(|j| j as u32));
            start.push(idx.len() as u32);
        }
        for j in 0..n {
            idx.extend((0..n).filter(|&i| m[i * n + j] != 0.0).map(|i| i as u32));
            start.push(idx.len() as u32);
        }
        let outside = m[..n * n].iter().map(|&v| if v == 0.0 { !0 } else { 0 }).collect();
        Listed { idx, start, outside }
    }

    /// Whether the lists cover the `l`-lane matrix `m`: nothing outside them is nonzero in
    /// any lane, and every lane is finite.
    fn admits(&self, m: &[f64], l: usize) -> bool {
        at_lanes!(l, |l| self.admits_lanes(m, l))
    }

    #[inline(always)]
    fn admits_lanes(&self, m: &[f64], l: usize) -> bool {
        // As in [`Support::of`]: one more than an all-ones exponent carries into the sign.
        const EXP: u64 = 0x7ff << 52;
        let (mut carry, mut any) = (0, 0);
        for (e, &outside) in m.chunks_exact(l).zip(&self.outside) {
            let mut o = 0;
            for v in e {
                let v = v.to_bits();
                carry |= (v & EXP) + (1 << 52);
                o |= v;
            }
            any |= o & outside;
        }
        carry >> 63 == 0 && any << 1 == 0
    }

    #[inline(always)]
    fn list(&self, k: usize) -> impl Iterator<Item = usize> + '_ {
        self.idx[self.start[k] as usize..self.start[k + 1] as usize].iter().map(|&x| x as usize)
    }
}

impl Entries for Listed {
    #[inline(always)]
    fn row(&self, i: usize) -> impl Iterator<Item = usize> + '_ {
        self.list(i)
    }
    #[inline(always)]
    fn col(&self, j: usize) -> impl Iterator<Item = usize> + '_ {
        self.list(self.start.len() / 2 + j)
    }
    /// Only an admitted matrix is read through its lists.
    #[inline(always)]
    fn finite(&self) -> bool {
        true
    }
}

thread_local! {
    static PATTERNS: std::cell::RefCell<std::collections::HashMap<(Vec<u32>, Vec<u32>), Arc<Pattern>>> =
        std::cell::RefCell::default();
}

impl Pattern {
    /// The pattern of the values `a` and `b`, one per distinct pair on this thread: a fit's
    /// subjects record the same few over and over.
    fn of(a: &[f64], b: &[f64], n: usize) -> Arc<Pattern> {
        let zeros = |m: &[f64]| (0..n * n).filter(|&k| m[k] == 0.0).map(|k| k as u32).collect();
        // `n` closes the key: the zeros of two sizes can list the same indices.
        let mut key: (Vec<u32>, Vec<u32>) = (zeros(a), zeros(b));
        key.0.push(n as u32);
        PATTERNS.with(|p| {
            p.borrow_mut()
                .entry(key)
                .or_insert_with(|| Arc::new(Pattern { a: Listed::of(a, n), b: Listed::of(b, n) }))
                .clone()
        })
    }

    /// The lists, when they cover both matrices of this run.
    fn admit(&self, a: &[f64], b: &[f64], l: usize) -> Option<(&Listed, &Listed)> {
        (self.a.admits(a, l) && self.b.admits(b, l)).then_some((&self.a, &self.b))
    }
}

/// The set bits of a mask, in increasing order. An iterator, so that a loop's body stays in the
/// loop: through a closure taken by reference the lane counts were not folded in.
struct Bits<'a> {
    word: u64,
    base: usize,
    rest: &'a [u64],
}

impl<'a> Bits<'a> {
    #[inline(always)]
    fn of(mask: &'a [u64]) -> Self {
        mask.split_first().map_or(Bits { word: 0, base: 0, rest: mask }, |(w, rest)| Bits {
            word: *w,
            base: 0,
            rest,
        })
    }
}

impl Iterator for Bits<'_> {
    type Item = usize;
    #[inline(always)]
    fn next(&mut self) -> Option<usize> {
        while self.word == 0 {
            let (w, rest) = self.rest.split_first()?;
            (self.word, self.rest) = (*w, rest);
            self.base += 64;
        }
        let b = self.base + self.word.trailing_zeros() as usize;
        self.word &= self.word - 1;
        Some(b)
    }
}

/// How many of an entry's lanes are nonzero.
#[cfg(test)]
fn nonzero(lanes: &[f64]) -> usize {
    lanes.iter().filter(|v| **v != 0.0).count()
}

/// Entry `(i, j)`'s `l` lanes.
#[inline(always)]
fn ent(m: &[f64], n: usize, l: usize, i: usize, j: usize) -> &[f64] {
    &m[(i * n + j) * l..][..l]
}
#[inline(always)]
fn ent_mut(m: &mut [f64], n: usize, l: usize, i: usize, j: usize) -> &mut [f64] {
    &mut m[(i * n + j) * l..][..l]
}

/// `C[L] += κ·A[p]·B[q]` for every table entry: a product of lane-stacked matrices, `c`
/// starting at `+0`. An entry's lanes run together: every lane's `a_L·b_0`, the derivative
/// lanes' `a_0·b_L`, then the table's [`cross`] terms, so each lane accumulates in the table's
/// order and the value lane in the value path's (`ode::linear`'s `accumulate`: `i`, `k`, `j`).
/// The terms of entries zero in every lane are skipped ([`Support`]: the same bits), none when
/// a factor is not finite, whose `∞·0` has to fail the call.
#[inline(always)]
fn mul_lanes<S: Entries>(
    n: usize, l: usize, kap: &[(usize, usize, usize, f64)], a: &[f64], b: &[f64], sa: &S, sb: &S,
    c: &mut [f64],
) {
    debug_assert!(c[..n * n * l].iter().all(|v| v.to_bits() == 0), "accumulates from +0");
    for i in 0..n {
        for m in sa.row(i) {
            let x = ent(a, n, l, i, m);
            #[cfg(test)]
            count_terms(nonzero(x) * sb.row(m).count(), nonzero(x) * n);
            for j in sb.row(m) {
                let y = ent(b, n, l, m, j)[0];
                let z = ent_mut(c, n, l, i, j);
                for e in 0..l {
                    z[e] += x[e] * y;
                }
            }
        }
        if l == 1 {
            continue;
        }
        for m in sa.row(i) {
            let x = ent(a, n, l, i, m)[0];
            #[cfg(test)]
            count_terms((l - 1) * nonzero(&[x]) * sb.row(m).count(), (l - 1) * nonzero(&[x]) * n);
            for j in sb.row(m) {
                let (y, z) = (ent(b, n, l, m, j), ent_mut(c, n, l, i, j));
                for e in 1..l {
                    z[e] += x * y[e];
                }
            }
        }
        for &(ll, p, q, k) in cross(l, kap) {
            for m in sa.row(i) {
                let x = k * a[at(n, l, i, m, p)];
                if x == 0.0 && sb.finite() {
                    continue;
                }
                #[cfg(test)]
                count_terms(sb.row(m).count(), n);
                for j in sb.row(m) {
                    c[at(n, l, i, j, ll)] += x * b[at(n, l, m, j, q)];
                }
            }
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
        let tb = tables(layout);
        match self.op {
            MatOp::Mul => match self.pattern.as_ref().and_then(|p| p.admit(a, b, l)) {
                Some((sa, sb)) => at_lanes!(l, |l| mul_lanes(n, l, &tb.kap, a, b, sa, sb, out)),
                None => {
                    let (sa, sb) = Support::of_pair(a, b, n, l);
                    at_lanes!(l, |l| mul_lanes(n, l, &tb.kap, a, b, &sa, &sb, out))
                }
            },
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
                    for &(_, p, q, k) in tb.by_out.of(ll) {
                        if p == 0 && q == ll {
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

    /// The reverse, at the inputs' lanes and the forward's result `x` (which a product does not
    /// read): `out_adj` the result's adjoints per seed, into `in_adj` per seed the two
    /// inputs' (zeroed by the caller). Under [`Sweep::Reverse`] the adjoint of every lane of
    /// `layout`; under [`Sweep::TangentReverse`] (one seed) the base layout's reverse with its
    /// tangents along `layout`'s blocks.
    pub(super) fn run_rev(
        &self, layout: Layout, sweep: Sweep, inputs: &[f64], x: &[f64], seeds: usize,
        out_adj: &[f64], in_adj: &mut [f64],
    ) -> bool {
        let (n, l) = (self.n, layout.lanes());
        let nn = n * n;
        let (a, b) = inputs.split_at(nn * l);
        // The table the reverse transposes: every lane's (`Reverse`), or the base layout's with
        // the product rule over the tangent blocks (`TangentReverse`: the adjoint's block `t`
        // is its tangent `t`, so `Ā_{t,p}` gains `κ·(C̄_{t,L}·B_{0,q} + C̄_{0,L}·B_{t,q})`,
        // exactly `kappa(layout)` read with the adjoint in the tangent's place).
        let tb = match sweep {
            Sweep::Reverse | Sweep::TangentReverse => tables(layout),
            // The value layout's reverse with a tangent per lane past the value.
            Sweep::Curvature => tables(Layout::F64),
            // Forwards (a tangent-rows forward runs a matrix call at one tangent per seed).
            Sweep::Forward
            | Sweep::TangentRows
            | Sweep::TangentReverseRows
            | Sweep::Gradient
            | Sweep::Taped
            | Sweep::FromTape(..)
            | Sweep::TapedRows
            | Sweep::FromTapeRows => return false,
        };
        debug_assert!(in_adj.iter().all(|v| v.to_bits() == 0), "accumulates from +0");
        // The factors' entries, for the skips: `A` and `B` of a product, `Q` and `X` of a solve.
        // The factors are finite, or the forward would have failed.
        let other = if self.op == MatOp::Mul { b } else { x };
        let ok = match self.pattern.as_ref().and_then(|p| p.admit(a, other, l)) {
            Some((sa, sb)) => {
                self.rev_seeds(layout, sweep, &tb, a, b, x, sa, sb, seeds, out_adj, in_adj)
            }
            None => {
                let (sa, sb) = (Support::of(a, n, l), Support::of(other, n, l));
                self.rev_seeds(layout, sweep, &tb, a, b, x, &sa, &sb, seeds, out_adj, in_adj)
            }
        };
        ok && finite(in_adj)
    }

    /// [`Self::run_rev`]'s seeds over the factors' entries.
    #[allow(clippy::too_many_arguments)]
    fn rev_seeds<S: Entries>(
        &self, layout: Layout, sweep: Sweep, tb: &Tables, a: &[f64], b: &[f64], x: &[f64], sa: &S,
        sb: &S, seeds: usize, out_adj: &[f64], in_adj: &mut [f64],
    ) -> bool {
        let (n, l) = (self.n, layout.lanes());
        let nn = n * n;
        let lb = if sweep == Sweep::Curvature { 1 } else { layout.base_lanes() };
        for sd in 0..seeds {
            let cb = &out_adj[sd * nn * l..(sd + 1) * nn * l];
            let ia = &mut in_adj[sd * 2 * nn * l..(sd + 1) * 2 * nn * l];
            let (abar, bbar) = ia.split_at_mut(nn * l);
            let ok = match (self.op, sweep) {
                // A product under an adjoint that is not finite skips nothing.
                (MatOp::Mul, _) if !finite(cb) => {
                    let full = Support::full(n);
                    self.mul_seed(sweep, tb, l, lb, a, b, &full, &full, cb, abar, bbar);
                    true
                }
                (MatOp::Mul, _) => {
                    self.mul_seed(sweep, tb, l, lb, a, b, sa, sb, cb, abar, bbar);
                    true
                }
                (MatOp::Solve, Sweep::TangentReverse | Sweep::Curvature) => {
                    solve_rev_tangent(n, l, lb, &tb.base, a, x, sa, sb, cb, abar, bbar)
                }
                (MatOp::Solve, _) => solve_rev(n, l, tb, a, x, sa, sb, cb, abar, bbar),
            };
            if !ok {
                return false;
            }
        }
        true
    }

    /// One seed of a product's reverse.
    #[allow(clippy::too_many_arguments)]
    fn mul_seed<S: Entries>(
        &self, sweep: Sweep, tb: &Tables, l: usize, lb: usize, a: &[f64], b: &[f64], sa: &S,
        sb: &S, cb: &[f64], abar: &mut [f64], bbar: &mut [f64],
    ) {
        let n = self.n;
        if matches!(sweep, Sweep::TangentReverse | Sweep::Curvature) {
            mul_rev_tangent(n, l, lb, &tb.base, a, b, sa, sb, cb, abar, bbar);
        } else {
            at_lanes!(l, |l| mul_rev(n, l, &tb.kap, a, b, sa, sb, cb, abar, bbar));
        }
    }
}

/// Whether every value of `m` is finite, without a branch per value.
#[inline(always)]
fn finite(m: &[f64]) -> bool {
    // As in [`Support::of`]: one more than an all-ones exponent carries into the sign.
    const EXP: u64 = 0x7ff << 52;
    m.iter().fold(0, |o, v| o | ((v.to_bits() & EXP) + (1 << 52))) >> 63 == 0
}

/// Whether every entry of a call's result is finite. An overflowed result is a point the value
/// path cannot score either; a recording this call runs inside (a repeat body's record-time
/// run) is told, so a failure it causes is repelled, while a singular solve stays the point's.
fn finite_or_noted(out: &[f64]) -> bool {
    if finite(out) {
        return true;
    }
    if super::recording_open() {
        super::note_nonfinite();
    }
    false
}

/// `Ā_p += κ·C̄_L·B_qᵀ`, `B̄_q += κ·A_pᵀ·C̄_L` over `kap`: the reverse of [`mul_lanes`],
/// `abar` and `bbar` starting at `+0`, an entry's lanes together as there. The entries of `B`'s
/// column and `A`'s row that are zero in every lane are skipped (`sa`, `sb`: the same bits, see
/// [`Support`]), and so are zero adjoints (the factors are finite: their forward ran). Under an adjoint that
/// is not finite the caller passes full supports.
#[allow(clippy::too_many_arguments)]
#[inline(always)]
fn mul_rev<S: Entries>(
    n: usize, l: usize, kap: &[(usize, usize, usize, f64)], a: &[f64], b: &[f64], sa: &S, sb: &S,
    cb: &[f64], abar: &mut [f64], bbar: &mut [f64],
) {
    for i in 0..n {
        for j in 0..n {
            let c = ent(cb, n, l, i, j);
            if c.iter().all(|v| *v == 0.0) {
                continue;
            }
            #[cfg(test)]
            count_terms(nonzero(c) * (sb.col(j).count() + sa.row(i).count()), nonzero(c) * 2 * n);
            for m in sb.col(j) {
                let y = ent(b, n, l, m, j)[0];
                let z = ent_mut(abar, n, l, i, m);
                for e in 0..l {
                    z[e] += c[e] * y;
                }
            }
            for m in sa.row(i) {
                let x = ent(a, n, l, i, m)[0];
                let z = ent_mut(bbar, n, l, m, j);
                for e in 0..l {
                    z[e] += c[e] * x;
                }
            }
        }
    }
    // `(L, L, 0)`'s `B̄_0` and `(L, 0, L)`'s `Ā_0`; the other half of each ran above.
    for ll in 1..l {
        rev_term(n, l, (ll, ll, ll, 1.0), (0, 0), a, b, sa, sb, cb, abar, bbar);
    }
    for &(ll, p, q, k) in cross(l, kap) {
        rev_term(n, l, (ll, p, q, k), (p, q), a, b, sa, sb, cb, abar, bbar);
    }
}

/// One term of [`mul_rev`]: `Ā_{to.0} += κ·C̄_L·B_qᵀ`, `B̄_{to.1} += κ·A_pᵀ·C̄_L`.
#[allow(clippy::too_many_arguments)]
#[inline(always)]
fn rev_term<S: Entries>(
    n: usize, l: usize, (ll, p, q, k): (usize, usize, usize, f64), to: (usize, usize), a: &[f64],
    b: &[f64], sa: &S, sb: &S, cb: &[f64], abar: &mut [f64], bbar: &mut [f64],
) {
    for i in 0..n {
        for j in 0..n {
            let c = k * cb[at(n, l, i, j, ll)];
            if c == 0.0 {
                continue;
            }
            #[cfg(test)]
            count_terms(sb.col(j).count() + sa.row(i).count(), 2 * n);
            for m in sb.col(j) {
                abar[at(n, l, i, m, to.0)] += c * b[at(n, l, m, j, q)];
            }
            for m in sa.row(i) {
                bbar[at(n, l, m, j, to.1)] += c * a[at(n, l, i, m, p)];
            }
        }
    }
}

/// The forward over reverse of a product: the base layout's [`mul_rev`] with its tangents.
/// Block `t` of an adjoint is its tangent along direction `t`; `Ā_{0,p} += κ·C̄_{0,L}·B_{0,q}`
/// and `Ā_{t,p} += κ·(C̄_{t,L}·B_{0,q} + C̄_{0,L}·B_{t,q})`, `B̄` alike.
#[allow(clippy::too_many_arguments)]
fn mul_rev_tangent<S: Entries>(
    n: usize, l: usize, lb: usize, base: &[(usize, usize, usize, f64)], a: &[f64], b: &[f64],
    sa: &S, sb: &S, cb: &[f64], abar: &mut [f64], bbar: &mut [f64],
) {
    let tan = l / lb - 1;
    // `z_x += κ·c_L·y_o`, and its tangents, which sit side by side (`tl`).
    let add = |z: &mut [f64], x: usize, c: &[f64], ll: usize, y: &[f64], o: usize, k: f64| {
        let (cv, yv) = (c[ll], y[o]);
        z[x] += k * cv * yv;
        for t in 1..=tan {
            let at = |i: usize| tl(lb, tan, t, i);
            z[at(x)] += k * (c[at(ll)] * yv + cv * y[at(o)]);
        }
    };
    for &(ll, p, q, k) in base {
        for i in 0..n {
            for j in 0..n {
                let c = ent(cb, n, l, i, j);
                for m in sb.col(j) {
                    add(ent_mut(abar, n, l, i, m), p, c, ll, ent(b, n, l, m, j), q, k)
                }
                for m in sa.row(i) {
                    add(ent_mut(bbar, n, l, m, j), q, c, ll, ent(a, n, l, i, m), p, k)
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
    pub fn of(m: &[f64], n: usize, l: usize, transpose: bool) -> Option<Self> {
        let mut f = Buf::new(n * n);
        for i in 0..n {
            for j in 0..n {
                f[i * n + j] = if transpose { m[at(n, l, j, i, 0)] } else { m[at(n, l, i, j, 0)] };
            }
        }
        let mut piv = Buf::new(crate::sens::linsolve::lu_piv_len::<f64>(n));
        crate::sens::linsolve::lu_factor_in_place_g(&mut f, &mut piv, n).then_some(Lu { n, f, piv })
    }

    /// `R ← Q⁻¹·R` in place for an `n×n` row-major `R`, every column at once.
    fn solve_cols(&self, x: &mut [f64]) {
        crate::sens::linsolve::lu_solve_rows(&self.f, &self.piv, self.n, x);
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
fn solve_rev<S: Entries>(
    n: usize, l: usize, tb: &Tables, q: &[f64], x: &[f64], sq: &S, sx: &S, xb: &[f64],
    qbar: &mut [f64], pbar: &mut [f64],
) -> bool {
    let nn = n * n;
    let Some(lu) = Lu::of(q, n, l, true) else {
        return false;
    };
    let mut lam = Buf::new(nn * l);
    let mut rhs = Buf::new(nn);
    for ll in (0..l).rev() {
        for i in 0..n {
            for j in 0..n {
                rhs[i * n + j] = xb[at(n, l, i, j, ll)];
            }
        }
        for &(lt, p, _, k) in tb.by_right.of(ll) {
            if p == 0 && lt == ll {
                continue;
            }
            // `X_ll` read by equation `lt` through `Q_p`: subtract `κ·Q_pᵀ·Λ_lt`.
            for i in 0..n {
                for j in 0..n {
                    let mut s = 0.0;
                    for m in sq.col(i) {
                        s += q[at(n, l, m, i, p)] * lam[at(n, l, m, j, lt)];
                    }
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
    for &(lt, p, qq, k) in &tb.kap {
        for i in 0..n {
            for m in 0..n {
                let mut s = 0.0;
                for j in sx.row(m) {
                    s += lam[at(n, l, i, j, lt)] * x[at(n, l, m, j, qq)];
                }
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
fn solve_rev_tangent<S: Entries>(
    n: usize, l: usize, lb: usize, base: &[(usize, usize, usize, f64)], q: &[f64], x: &[f64],
    sq: &S, sx: &S, xb: &[f64], qbar: &mut [f64], pbar: &mut [f64],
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
        let mut s = 0.0;
        for m in sq.col(i) {
            s += q[at(n, l, m, i, qo)] * lam[at(n, l, m, j, lo)];
        }
        s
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
                for j in sx.row(m) {
                    s0 += lam[at(n, l, i, j, lt)] * x[at(n, l, m, j, qq)];
                }
                qbar[at(n, l, i, m, p)] -= k * s0;
                for t in 1..=tan {
                    let mut st = 0.0;
                    for j in sx.row(m) {
                        st += lam[at(n, l, i, j, lt_(t, lt))] * x[at(n, l, m, j, qq)]
                            + lam[at(n, l, i, j, lt)] * x[at(n, l, m, j, lt_(t, qq))]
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
pub fn record_mat(op: MatOp, a: &[Tr], b: &[Tr], n: usize) -> Option<Vec<Tr>> {
    let mut spec = MatSpec { op, n, pattern: None };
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
    let other = match op {
        MatOp::Mul => &inputs[n * n..],
        MatOp::Solve => &out[..],
    };
    spec.pattern = Some(Pattern::of(&inputs[..n * n], other, n));
    let spec = Arc::new(spec);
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
