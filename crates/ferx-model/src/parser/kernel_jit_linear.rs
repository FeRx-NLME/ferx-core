//! A linear segment as one call of a compiled plan.
//!
//! `x' = A·x + b` over a list of gaps `h_k` is `[x_{k+1}; c] = exp(M·h_k)·[x_k; c]` with
//! `M = [[A, b/c], [0, 0]]` (`ode::linear`; `c` scales the forcing column to the rates). The call
//! takes the entries of `A` and `b`, the entry states and the gaps, and returns every state.
//!
//! **One approximant per scaled matrix.** `exp(M·h)` is the degree-13 Padé approximant `R` of
//! `S = M·h·2⁻ˢ`, squared `s` times (Higham 2005). Gaps whose lengths differ by powers of two
//! reach the same `S`, so a *family* `(M, h·2⁻ˢ)` holds `R` and its squarings `R_i = R^(2^i)`,
//! each computed once for every gap of every call of a plan's run.
//!
//! **The reverse.** A seed `λ` of the state after a gap gives `λ' = E'·λ` before it and the seed
//! `λ·x'` of `E = R_i`. The seeds of one `R_i` add up over all gaps that use it (`W_i`), so the
//! way back from the exponentials to `M` is walked once per family, whatever the number of
//! observations: `R̄_{i−1} = W_{i−1} + R_{i−1}'·R̄_i + R̄_i·R_{i−1}'`, then the transposed Padé
//! formulas. Adding two seeds is right only where the matrices are the same *function* of the
//! inputs, not merely equal numbers (two occasions whose κ are both 0): a `Group` is one family
//! read through one set of slots. Its contraction runs in the reverse of the first call that used
//! it, when every later call has added its seeds.
//!
//! **Structure.** Every matrix here is a polynomial or rational function of `M`, so its non-zero
//! entries lie in the reflexive, transitive closure of `M`'s ([`Shape`]). Matrices are stored
//! and multiplied over those entries alone, adjoints included: the adjoint of an entry that is
//! zero for every parameter value is never read.
//!
//! **Lanes.** An entry holds a layout's lanes. A product's lane arithmetic is bilinear
//! (`kappa`), and so is its reverse, under every sweep (`entries`); `bil` runs any of them
//! over a list of index terms. The linear solve `Q·R = P` takes its lanes in the order they
//! depend on each other (`Table::levels`), each a product with `Q₀⁻¹`, whose entries lie in the
//! closure too.

use super::modes::{Inputs, ModeLog, ModeSpec};
use super::*;

/// Degree-13 Padé numerator coefficients (Higham 2005, eq. 10.33).
const B: [f64; 14] = crate::ode::linear::PADE13;

/// The bilinear lane table of `layout`: `(L, p, q)` with lane `L` of a product `Σ a_p·b_q`
/// (`rhs_ir`'s `mul`: `g_k = a_k·b + a·b_k`, `h = a_h·b + a·b_h + a_k·b_l + a_l·b_k`, or
/// `h = a_h·b + a·b_h + Σ_k a_k·b_k` contracted; a tangent block by the product rule).
fn kappa(layout: Layout) -> Vec<(usize, usize, usize)> {
    let base = kappa_base(layout);
    let (lb, tan) = (layout.base_lanes(), layout.tan as usize);
    let mut out = base.clone();
    for t in 1..=tan {
        for &(l, p, q) in &base {
            out.push((tl(lb, tan, t, l), tl(lb, tan, t, p), q));
            out.push((tl(lb, tan, t, l), p, tl(lb, tan, t, q)));
        }
    }
    out.sort_unstable();
    out
}

/// [`kappa`] of the base layout (no tangent blocks).
fn kappa_base(layout: Layout) -> Vec<(usize, usize, usize)> {
    let n = layout.n as usize;
    let mut out = vec![(0, 0, 0)];
    for k in 0..n {
        out.extend([(1 + k, 1 + k, 0), (1 + k, 0, 1 + k)]);
        for (l, t) in super::ir::pairs(&layout, k) {
            let h = 1 + n + t;
            out.extend([(h, h, 0), (h, 0, h), (h, 1 + k, 1 + l), (h, 1 + l, 1 + k)]);
        }
    }
    if layout.th {
        let h = 1 + n;
        out.extend([(h, h, 0), (h, 0, h)]);
        out.extend((1..=n).map(|k| (h, k, k)));
    }
    out
}

/// The lane of base lane `i` in tangent block `t` (`0`: the base lane itself): a slot holds its
/// base lanes, then per base lane its `tan` tangents (`rhs_ir::tangent_packed`).
fn tl(lb: usize, tan: usize, t: usize, i: usize) -> usize {
    if t == 0 {
        i
    } else {
        lb + i * tan + (t - 1)
    }
}

/// The highest total order of `layout`'s lanes: past it a product of lanes less their values is 0.
pub(super) fn entries_order(layout: Layout) -> usize {
    let base = if layout.m > 0 { 2 } else { usize::from(layout.base_lanes() > 1) };
    base + usize::from(layout.tan > 0)
}

/// What a sweep's product computes, as `(o, u, v)`: `out_o += u_u·v_v`. Forward, `u` and `v` are
/// the factors. In a reverse `u` is the result's adjoint, `v` the other factor and `out` a
/// factor's adjoint: [`kappa`] transposed, or, forward over reverse, the base layout's transposed
/// with the product rule over the tangent blocks.
pub(super) fn entries(layout: Layout, sweep: Sweep) -> Vec<(usize, usize, usize)> {
    let base = match sweep {
        Sweep::Forward => return kappa(layout),
        Sweep::Reverse => return kappa(layout).into_iter().map(|(l, p, q)| (p, l, q)).collect(),
        // The value layout's reverse with a tangent per lane past the value.
        Sweep::Curvature => Layout { tan: (layout.lanes() - 1) as u8, ..Layout::F64 },
        _ => layout,
    };
    let (lb, tan) = (base.base_lanes(), base.tan as usize);
    let mut out = Vec::new();
    for (l, p, q) in kappa_base(base) {
        out.push((p, l, q));
        for t in 1..=tan {
            let at = |i| tl(lb, tan, t, i);
            out.extend([(at(p), at(l), q), (at(p), l, at(q))]);
        }
    }
    out.sort_unstable();
    out
}

/// A set of lanes.
pub(super) type Mask = Vec<u64>;

fn has(m: &Mask, k: usize) -> bool {
    m[k / 64] >> (k % 64) & 1 == 1
}

pub(super) fn full(l: usize) -> Mask {
    let mut m = vec![!0; l.div_ceil(64)];
    if l % 64 != 0 {
        *m.last_mut().expect("a lane") = (1 << (l % 64)) - 1;
    }
    m
}

/// The lanes of `m` (`l` each) that are not zero throughout.
pub(super) fn live(m: &[f64], l: usize) -> Mask {
    let mut out = vec![0; l.div_ceil(64)];
    for e in m.chunks_exact(l) {
        for (k, v) in e.iter().enumerate() {
            out[k / 64] |= u64::from(*v != 0.0) << (k % 64);
        }
    }
    out
}

/// Which index of a [`Run`] stands still while the other two step.
#[derive(Clone, Copy, PartialEq, Debug)]
pub(super) enum Still {
    V,
    U,
    O,
}

/// `len` consecutive entries of a lane table: a short vector operation.
#[derive(Clone, Copy, PartialEq, Debug)]
pub(super) struct Run {
    still: Still,
    o: usize,
    u: usize,
    v: usize,
    len: usize,
}

/// `list` as runs, each entry extending the longest run it continues.
fn runs(list: &[(usize, usize, usize)]) -> Vec<Run> {
    let mut out: Vec<Run> = Vec::new();
    // Per entry that would extend a run, the runs it may extend: a wide layout has 10⁵ entries.
    let mut next: HashMap<(usize, usize, usize), Vec<usize>> = HashMap::new();
    for &(o, u, v) in list {
        let fits = |r: &Run| -> Option<Still> {
            let e = r.len;
            [Still::V, Still::U, Still::O].into_iter().find(|&s| {
                let at = |i: usize, still: bool| if still { i } else { i + e };
                (e == 1 || s == r.still)
                    && o == at(r.o, s == Still::O)
                    && u == at(r.u, s == Still::U)
                    && v == at(r.v, s == Still::V)
            })
        };
        let may = next.get(&(o, u, v)).into_iter().flatten().copied();
        let best = may.filter(|&i| fits(&out[i]).is_some());
        let i = match best.max_by_key(|&i| (out[i].len, i)) {
            Some(i) => {
                out[i].still = fits(&out[i]).expect("fits");
                out[i].len += 1;
                i
            }
            None => {
                out.push(Run { still: Still::V, o, u, v, len: 1 });
                out.len() - 1
            }
        };
        let one = out[i].len == 1;
        for s in [Still::V, Still::U, Still::O] {
            if one || s == out[i].still {
                let to = |x: usize, still: bool| if still { x } else { x + 1 };
                let then = (to(o, s == Still::O), to(u, s == Still::U), to(v, s == Still::V));
                next.entry(then).or_default().push(i);
            }
        }
    }
    out
}

/// A sweep's lane arithmetic over the lanes its factors hold.
pub(super) struct Table {
    pub(super) runs: Vec<Run>,
    /// For a solve `Q·X = P`: its lanes in groups that depend on earlier groups only, each with
    /// its lanes and the products to subtract first.
    levels: Vec<(Vec<Run>, Vec<Run>)>,
    /// The lanes the result can hold.
    out: Mask,
}

/// Which lanes a [`Table`]'s factors hold.
#[derive(Clone, Copy, PartialEq, Debug)]
pub(super) enum Closed {
    /// The given ones.
    No,
    /// Those that products of the given ones reach: every matrix of a family.
    Both,
}

type TableKey = (Layout, Sweep, Closed, Mask, Mask);

thread_local! {
    static TABLES: RefCell<Vec<(TableKey, std::rc::Rc<Table>)>> = const { RefCell::new(Vec::new()) };
    /// The families of this thread's value runs, kept between segments.
    static VALUES: RefCell<Store> = RefCell::new(Store::default());
    static SYSTEMS: RefCell<Vec<(Vec<bool>, Arc<System>)>> = const { RefCell::new(Vec::new()) };
}

/// What this thread keeps between calls.
#[cfg(test)]
pub(super) fn kept() -> usize {
    TABLES.with(|c| c.borrow().len())
        + VALUES.with(|c| c.borrow().fams.len())
        + SYSTEMS.with(|c| c.borrow().len())
}

/// Free what this thread keeps between calls (its pool's end).
pub(super) fn release_thread() {
    TABLES.with(|c| c.take());
    VALUES.with(|c| c.take());
    SYSTEMS.with(|c| c.take());
}

/// The table of `sweep` at `layout` for factors holding the lanes `mu` and `mv`.
pub(super) fn table(
    layout: Layout, sweep: Sweep, closed: Closed, mu: &Mask, mv: &Mask,
) -> std::rc::Rc<Table> {
    TABLES.with(|c| {
        let mut c = c.borrow_mut();
        let hit = c.iter().find(|((l, s, k, u, v), _)| {
            (*l, *s, *k) == (layout, sweep, closed) && u == mu && v == mv
        });
        if let Some((_, t)) = hit {
            return t.clone();
        }
        let t = std::rc::Rc::new(build(layout, sweep, closed, mu, mv));
        if c.len() >= 128 {
            c.clear();
        }
        c.push(((layout, sweep, closed, mu.clone(), mv.clone()), t.clone()));
        t
    })
}

fn build(layout: Layout, sweep: Sweep, closed: Closed, mu: &Mask, mv: &Mask) -> Table {
    let all = entries(layout, sweep);
    let (mut mu, mut mv) = (mu.clone(), mv.clone());
    let mut out = vec![0; mu.len()];
    loop {
        let mut grew = false;
        for &(o, u, v) in &all {
            if has(&mu, u) && has(&mv, v) && !has(&out, o) {
                out[o / 64] |= 1 << (o % 64);
                grew = true;
            }
        }
        if closed == Closed::No || !grew {
            break;
        }
        // The identity's lane is every family's: `R` holds the lanes of `S` and the value.
        mu = out.clone();
        mv = out.clone();
    }
    let list: Vec<_> = all.into_iter().filter(|&(_, u, v)| has(&mu, u) && has(&mv, v)).collect();
    // A solve: the unknown is the factor that is not `Q`: `v` forward (`Σ Q_u·X_v = P_o`), `u` in
    // a reverse (`Σ Λ_u·Q_v = X̄_o`). Its own term (`Q₀`) stays on the left.
    let fwd = sweep == Sweep::Forward;
    let split = |&(_, u, v): &(usize, usize, usize)| if fwd { (u, v) } else { (v, u) };
    let rest: Vec<_> = list.iter().copied().filter(|e| split(e) != (0, e.0)).collect();
    let l = layout.lanes();
    let mut level = vec![0; l];
    // Whole passes, as many as there are levels: a search that starts again at each change is
    // quadratic in the lanes.
    let mut grew = true;
    while grew {
        grew = false;
        for e in &rest {
            let need = level[split(e).1] + 1;
            if level[e.0] < need {
                level[e.0] = need;
                grew = true;
            }
        }
    }
    let top = level.iter().max().copied().unwrap_or(0);
    let levels = (0..=top)
        .map(|k| {
            let own: Vec<_> = (0..l)
                .filter(|&i| level[i] == k && (!fwd || has(&out, i)))
                .map(|i| (i, i, 0))
                .collect();
            let sub: Vec<_> = rest.iter().copied().filter(|e| level[e.0] == k).collect();
            (runs(&own), runs(&sub))
        })
        .collect();
    Table { runs: runs(&list), levels, out }
}

/// Index terms of a bilinear product as one side of it writes them: `(out, u, v)` entry numbers.
#[derive(PartialEq, Debug)]
pub(super) struct Terms {
    t: Vec<[u32; 3]>,
    /// One past the largest number of each column.
    end: [usize; 3],
}

/// The terms of `C = A·B` for each side: which matrix is written, from which two.
pub(super) type Sides = [Terms; 3];
pub(super) const FWD: usize = 0; // C += A·B
pub(super) const ADJ_A: usize = 1; // Ā += C̄·B'
pub(super) const ADJ_B: usize = 2; // B̄ += A'·C̄

/// The three sides of the terms `C[c] += A[a]·B[b]`, given as `(a, b, c)`.
pub(super) fn sides(abc: impl Iterator<Item = (usize, usize, usize)> + Clone) -> Sides {
    let of = |f: fn((usize, usize, usize)) -> [usize; 3]| {
        let t: Vec<[u32; 3]> = abc.clone().map(|x| f(x).map(|i| i as u32)).collect();
        let end = std::array::from_fn(|k| t.iter().map(|t| t[k] as usize + 1).max().unwrap_or(0));
        Terms { t, end }
    };
    [of(|(a, b, c)| [c, a, b]), of(|(a, b, c)| [a, c, b]), of(|(a, b, c)| [b, c, a])]
}

/// `out_o += sign·u_u·v_v` over `runs` for every index term. The strides `s` are the lanes per
/// entry of `[out, u, v]`.
pub(super) fn bil(
    runs: &[Run], terms: &Terms, s: [usize; 3], sign: f64, out: &mut [f64], u: &[f64], v: &[f64],
) {
    #[cfg(test)]
    count_terms(runs, terms);
    // Every index the loops below form lies under these.
    let [eo, eu, ev] = terms.end;
    assert!(eo * s[0] <= out.len() && eu * s[1] <= u.len() && ev * s[2] <= v.len());
    if s == [1; 3] && runs.len() == 1 {
        // One lane throughout: the numbers are the indices.
        for t in &terms.t {
            let [o, a, b] = t.map(|i| i as usize);
            // SAFETY: a term's numbers lie under `end`, checked above at strides of one.
            unsafe { *out.get_unchecked_mut(o) += sign * u.get_unchecked(a) * v.get_unchecked(b) };
        }
        return;
    }
    for r in runs {
        let step = |still: Still| if r.still == still { 1 } else { r.len };
        assert!(
            r.o + step(Still::O) <= s[0]
                && r.u + step(Still::U) <= s[1]
                && r.v + step(Still::V) <= s[2]
        );
        macro_rules! by_len {
            ($($n:literal)*) => {
                match r.len {
                    $($n => run::<$n>(r, &terms.t, s, sign, out, u, v),)*
                    _ => run::<0>(r, &terms.t, s, sign, out, u, v),
                }
            };
        }
        by_len!(1 2 3 4 5 6 7 8)
    }
}

/// One run of [`bil`], of length `N` (`0`: the run's own). A length known here leaves no loop
/// set-up inside the walk over the terms, where most of a short run's work would be.
#[inline(never)]
fn run<const N: usize>(
    r: &Run, terms: &[[u32; 3]], s: [usize; 3], sign: f64, out: &mut [f64], u: &[f64], v: &[f64],
) {
    let len = if N == 0 { r.len } else { N };
    let (out, u, v) = (out.as_mut_ptr(), u.as_ptr(), v.as_ptr());
    let at = |t: &[u32; 3]| {
        (t[0] as usize * s[0] + r.o, t[1] as usize * s[1] + r.u, t[2] as usize * s[2] + r.v)
    };
    // SAFETY: `bil`, the only caller, checked `end·s` against each length and the run against the
    // strides, and a term's numbers lie under `end`, so every index here is inside its slice.
    unsafe {
        match r.still {
            Still::V => {
                for t in terms {
                    let (o, a, b) = at(t);
                    let k = sign * *v.add(b);
                    for e in 0..len {
                        *out.add(o + e) += k * *u.add(a + e);
                    }
                }
            }
            Still::U => {
                for t in terms {
                    let (o, a, b) = at(t);
                    let k = sign * *u.add(a);
                    for e in 0..len {
                        *out.add(o + e) += k * *v.add(b + e);
                    }
                }
            }
            Still::O => {
                for t in terms {
                    let (o, a, b) = at(t);
                    let mut k = 0.0;
                    for e in 0..len {
                        k += *u.add(a + e) * *v.add(b + e);
                    }
                    *out.add(o) += sign * k;
                }
            }
        }
    }
}

#[cfg(test)]
thread_local! {
    /// The multiply-adds this thread's products ran: a check of the sharing and of the
    /// structural skips that no clock enters.
    pub(super) static MADDS: std::cell::Cell<u64> = const { std::cell::Cell::new(0) };
}

#[cfg(test)]
fn count_terms(runs: &[Run], terms: &Terms) {
    let r: usize = runs.iter().map(|r| r.len).sum();
    MADDS.with(|c| c.set(c.get() + (r * terms.t.len()) as u64));
}

/// The entries that powers of a matrix can hold, numbered row by row, and the products over them.
#[derive(PartialEq, Debug)]
pub struct Shape {
    n: usize,
    ent: Vec<(usize, usize)>,
    diag: Vec<usize>,
    /// `C = A·B` over three matrices of the shape.
    terms: Sides,
    /// `y = E·x` for the states' rows: `a` the entry, `b` its column, `c` its row.
    apply: Sides,
    /// `s·M` entry by entry.
    scale: Sides,
}

impl Shape {
    fn of(n: usize, states: usize, held: impl Fn(usize, usize) -> bool) -> Self {
        let mut s: Vec<bool> = (0..n * n).map(|x| x / n == x % n || held(x / n, x % n)).collect();
        for k in 0..n {
            for i in 0..n {
                if s[i * n + k] {
                    for j in 0..n {
                        s[i * n + j] |= s[k * n + j];
                    }
                }
            }
        }
        let ent: Vec<_> = (0..n * n).filter(|&x| s[x]).map(|x| (x / n, x % n)).collect();
        let mut at = vec![u32::MAX; n * n];
        for (e, &(i, j)) in ent.iter().enumerate() {
            at[i * n + j] = e as u32;
        }
        let mut terms = Vec::new();
        for i in 0..n {
            for k in (0..n).filter(|&k| s[i * n + k]) {
                for j in (0..n).filter(|&j| s[k * n + j]) {
                    terms.push((
                        at[i * n + k] as usize,
                        at[k * n + j] as usize,
                        at[i * n + j] as usize,
                    ));
                }
            }
        }
        Shape {
            n,
            diag: (0..n).map(|i| at[i * n + i] as usize).collect(),
            terms: sides(terms.into_iter()),
            // The constant input's row is not a state's.
            apply: sides(
                ent.iter().enumerate().filter(|(_, e)| e.0 < states).map(|(e, &(i, j))| (e, j, i)),
            ),
            scale: sides((0..ent.len()).map(|e| (e, 0, e))),
            ent,
        }
    }
}

/// A segment's system as the call reads it.
#[derive(Debug)]
pub struct System {
    /// The entries of `[A | b]` that are inputs, which everything below follows from.
    held: Vec<bool>,
    shape: Shape,
    /// The states.
    n: usize,
    /// The entry of `M` each matrix input is: `A`'s, then `b`'s (`n_b`), in `M`'s last column.
    src: Vec<usize>,
    n_b: usize,
}

impl PartialEq for System {
    fn eq(&self, o: &Self) -> bool {
        self.held == o.held
    }
}

impl System {
    /// The system over `n` states whose inputs are the entries `held` of `[A | b]` (`n × (n+1)`,
    /// row-major).
    fn of(n: usize, held: &[bool]) -> Self {
        let w = n + 1;
        let forced = (0..n).any(|i| held[i * w + n]);
        let m = n + usize::from(forced);
        let shape = Shape::of(m, n, |i, j| i < n && held[i * w + j]);
        let at = |i: usize, j: usize| shape.ent.iter().position(|&e| e == (i, j)).expect("held");
        let a = (0..n * w).filter(|&x| x % w < n && held[x]);
        let b = (0..n * w).filter(|&x| x % w == n && held[x]);
        let n_b = b.clone().count();
        let src = a.chain(b).map(|x| at(x / w, x % w)).collect();
        System { held: held.to_vec(), shape, n, src, n_b }
    }
}

/// What a segment call runs.
#[derive(Clone)]
pub enum Segment {
    /// The matrix exponential over a list of gaps.
    Flow(Arc<LinSpec>),
    /// The step matrices of a closed form's modes ([`super::modes`]).
    Modes(Arc<ModeSpec>),
}

impl Segment {
    pub(super) fn n_in(&self) -> usize {
        match self {
            Segment::Flow(s) => s.n_in(),
            Segment::Modes(s) => s.n_in(),
        }
    }
    pub(super) fn n_out(&self) -> usize {
        match self {
            Segment::Flow(s) => s.n_out(),
            Segment::Modes(s) => s.n_out(),
        }
    }
    /// The call over `layout`, what a reverse reads kept in `store` with `keep`: its number there.
    /// `None` where it has no value.
    pub(super) fn run(
        &self, layout: Layout, args: &[u32], inputs: &[f64], store: &mut Store, keep: bool,
        out: &mut [f64],
    ) -> Option<usize> {
        match self {
            Segment::Flow(s) => s.run(layout, args, inputs, store, keep, out),
            Segment::Modes(s) => {
                store.modes.extend(s.run_packed(layout, inputs, keep, out));
                Some(store.modes.len().saturating_sub(1))
            }
        }
    }
    /// The reverse of the kept call `call`, one pass of `sweeps` per seed.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn run_rev(
        &self, layout: Layout, sweeps: &[Sweep], store: &Store, back: &mut Back, call: usize,
        inputs: &[f64], xs: &[f64], out_adj: &[f64], in_adj: &mut [f64],
    ) -> bool {
        match self {
            Segment::Flow(s) => {
                s.run_rev(layout, sweeps, store, back, call, inputs, xs, out_adj, in_adj)
            }
            Segment::Modes(s) => {
                let slots: Vec<u32> = (0..s.n_in() as u32).collect();
                let x = Inputs { buf: inputs, slots: &slots };
                let (w, o) = (s.n_in() * layout.lanes(), xs.len());
                for (sd, &sweep) in sweeps.iter().enumerate() {
                    let ib = &mut in_adj[sd * w..][..w];
                    let mut bars = [&*ib, &out_adj[sd * o..][..o]].concat();
                    let once = std::iter::once(sweep);
                    s.run_rev(layout, once, &store.modes[call], x, xs, &mut bars, w + o, w);
                    ib.copy_from_slice(&bars[..w]);
                }
                true
            }
        }
    }
    /// [`Self::run`] with the inputs in the slots `args` of `buf`.
    pub(super) fn run_at(
        &self, layout: Layout, args: &[u32], buf: &[f64], store: &mut Store, keep: bool,
        out: &mut [f64],
    ) -> Option<usize> {
        if let Segment::Modes(s) = self {
            store.modes.extend(s.run(layout, Inputs { buf, slots: args }, keep, out));
            return Some(store.modes.len().saturating_sub(1));
        }
        let mut tmp = Buf::new(0);
        let inputs = read_slots(buf, args, layout.lanes(), &mut tmp.0);
        self.run(layout, args, inputs, store, keep, out)
    }
    /// [`Self::run_rev`] over a plan's slots: `buf` the forward's, and per seed a block of
    /// `stride` adjoints in `adj`. The results lie from `outs` on, the inputs before them.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn run_rev_at(
        &self, layout: Layout, sweeps: &[Sweep], store: &Store, back: &mut Back, call: usize,
        args: &[u32], buf: &[f64], outs: usize, adj: &mut [f64], stride: usize,
    ) -> bool {
        let l = layout.lanes();
        let ran = outs..outs + self.n_out() * l;
        let xs = &buf[ran.clone()];
        if let Segment::Modes(s) = self {
            let x = Inputs { buf, slots: args };
            let each = sweeps.iter().copied();
            s.run_rev(layout, each, &store.modes[call], x, xs, adj, stride, outs);
            return true;
        }
        let mut tmp = Buf::new(0);
        let inputs = read_slots(buf, args, l, &mut tmp.0);
        let mut bars = Buf::new(0);
        let out_adj = if sweeps.len() == 1 {
            &adj[ran]
        } else {
            for sd in 0..sweeps.len() {
                bars.0.extend_from_slice(&adj[sd * stride..][ran.clone()]);
            }
            &bars[..]
        };
        let w = args.len() * l;
        let mut ia = Buf::new(sweeps.len() * w);
        if !self.run_rev(layout, sweeps, store, back, call, inputs, xs, out_adj, &mut ia) {
            return false;
        }
        for sd in 0..sweeps.len() {
            add_slots(&ia[sd * w..][..w], args, l, &mut adj[sd * stride..]);
        }
        true
    }
}

/// A linear-segment call: `inputs = [A's and b's held entries, the start states, the gaps]`,
/// `outputs` the state after every gap.
pub struct LinSpec {
    sys: Arc<System>,
    /// Per gap, the start state it leaves from; `None`: the state after the gap before.
    from: Vec<Option<u16>>,
    starts: usize,
    /// Per gap, whether its length can carry derivatives.
    moving: Vec<bool>,
}

/// A generator matrix one set of slots held: `M`'s lanes (`b`'s column scaled by `1/c`).
struct Gen {
    slots: Vec<u32>,
    sys: Arc<System>,
    m: Vec<f64>,
    c: f64,
    norm: f64,
    /// The first generator with the same numbers.
    twin: usize,
    live: Mask,
}

/// The kept matrices of a family.
struct Fam {
    twin: usize,
    h: Vec<f64>,
    live: Mask,
    k: Vec<f64>,
    /// `Q₀⁻¹`, for the lanes past the value and the reverse.
    qi: Vec<f64>,
    powers: Vec<Vec<f64>>,
}
const S: usize = 0;
const A2: usize = 1;
const A4: usize = 2;
const A6: usize = 3;
const T1: usize = 4;
const T: usize = 5;
const T2: usize = 6;
const Q: usize = 7;

/// A family as one set of slots reads it: what its result's seeds may be added up over.
struct Group {
    gen: usize,
    fam: usize,
    h_slot: u32,
    /// The call, its gap, and the scale `2⁻ˢ` that made the group.
    owner: usize,
    step: usize,
    scale: f64,
}

/// The exponentials of one run of a plan, over one layout: what its linear calls share, and what
/// their reverses read.
#[derive(Default)]
pub struct Store {
    gens: Vec<Gen>,
    fams: Vec<Fam>,
    groups: Vec<Group>,
    /// Per call, per gap: its group and power.
    calls: Vec<Vec<(usize, usize)>>,
    /// The lanes the kept matrices hold per entry.
    l: usize,
    /// The kept step matrices of closed forms' modes.
    modes: Vec<ModeLog>,
}

/// The seeds of every group's powers in a reverse, per seed of the sweep.
#[derive(Default)]
pub struct Back(Vec<Vec<Vec<f64>>>);

/// Most families a thread keeps between value runs.
const KEPT: usize = 64;

impl Store {
    /// The families and groups it holds.
    #[cfg(test)]
    pub(super) fn shared(&self) -> (usize, usize) {
        (self.fams.len(), self.groups.len())
    }

    /// The kept matrices with each entry's lanes mapped by `f` (a linear map to `l` lanes).
    pub fn map(&self, l: usize, f: &impl Fn(&[f64]) -> Vec<f64>) -> Store {
        let all = full(l);
        Store {
            // The reverse of a forcing or of a moving gap reads its generator.
            gens: self
                .gens
                .iter()
                .map(|g| Gen {
                    slots: g.slots.clone(),
                    sys: g.sys.clone(),
                    m: f(&g.m),
                    live: all.clone(),
                    ..*g
                })
                .collect(),
            fams: self
                .fams
                .iter()
                .map(|x| Fam {
                    twin: x.twin,
                    h: f(&x.h),
                    live: all.clone(),
                    k: f(&x.k),
                    qi: x.qi.clone(),
                    powers: x.powers.iter().map(|p| f(p)).collect(),
                })
                .collect(),
            groups: self.groups.iter().map(|g| Group { ..*g }).collect(),
            calls: self.calls.clone(),
            l,
            modes: self.modes.iter().map(|m| m.map(l, f)).collect(),
        }
    }

    /// The generator of a call's matrix inputs (`x`, `l` lanes each, read from `slots`).
    fn gen(&mut self, sys: &Arc<System>, slots: &[u32], x: &[f64], l: usize) -> Option<usize> {
        if let Some(i) =
            self.gens.iter().position(|g| !slots.is_empty() && g.slots == slots && g.sys == *sys)
        {
            return Some(i);
        }
        let (z, na) = (sys.shape.ent.len(), sys.src.len() - sys.n_b);
        let big = |r: std::ops::Range<usize>| r.fold(0.0f64, |m, i| m.max(x[i * l].abs()));
        let c = (big(na..sys.src.len()) / big(0..na).max(1.0)).max(1.0);
        let mut m = vec![0.0; z * l];
        for (i, &e) in sys.src.iter().enumerate() {
            let k = if i < na { 1.0 } else { 1.0 / c };
            for (o, v) in m[e * l..][..l].iter_mut().zip(&x[i * l..][..l]) {
                *o = v * k;
            }
        }
        if !finite(&m) {
            return None;
        }
        let bits = |a: &[f64], b: &[f64]| a.iter().zip(b).all(|(a, b)| a.to_bits() == b.to_bits());
        let same = |g: &Gen| g.sys == *sys && g.c == c && bits(&g.m, &m);
        let i = self.gens.len();
        let twin = self.gens.iter().position(same).map_or(i, |t| self.gens[t].twin);
        if twin != i && slots.is_empty() {
            return Some(twin);
        }
        let mut col = vec![0.0; sys.shape.n];
        for (&(_, j), v) in sys.shape.ent.iter().zip(m.chunks_exact(l)) {
            col[j] += v[0].abs();
        }
        let norm = col.into_iter().fold(0.0, f64::max);
        let live = live(&m, l);
        self.gens.push(Gen { slots: slots.into(), sys: sys.clone(), m, c, norm, twin, live });
        Some(i)
    }

    /// The family of `gen` at the scaled gap `h` (its lanes), its approximant formed when new.
    fn fam(&mut self, gen: usize, h: &[f64], layout: Layout, keep: bool) -> Option<usize> {
        let g = &self.gens[gen];
        let hit = |f: &Fam| {
            f.twin == g.twin && f.h.iter().zip(h).all(|(a, b)| a.to_bits() == b.to_bits())
        };
        if let Some(i) = self.fams.iter().position(hit) {
            return Some(i);
        }
        let f = pade(&g.sys.shape, g, h, layout, keep)?;
        self.fams.push(f);
        Some(self.fams.len() - 1)
    }
}

/// The Padé approximant of `S = M·h` and what its reverse reads.
fn pade(sh: &Shape, g: &Gen, h: &[f64], layout: Layout, keep: bool) -> Option<Fam> {
    let l = layout.lanes();
    let (n, z) = (sh.n, sh.ent.len());
    let w = z * l;
    // Every matrix below, in its [`Fam::k`] order; `U` and `V` (then `P`) follow.
    let mut k = vec![0.0; 10 * w];
    let (kept, uv) = k.split_at_mut(8 * w);
    let (u, v) = uv.split_at_mut(w);
    let mut ms = kept.chunks_exact_mut(w);
    let [s, a2, a4, a6, t1, t, t2, q] = std::array::from_fn(|_| ms.next().expect("eight"));
    let moving = h[1..].iter().any(|x| *x != 0.0);
    let mut seen = g.live.clone();
    if moving {
        let t = table(layout, Sweep::Forward, Closed::No, &g.live, &live(h, l));
        bil(&t.runs, &sh.scale[FWD], [l; 3], 1.0, s, &g.m, h);
        seen.clone_from(&t.out);
    } else {
        for (o, x) in s.iter_mut().zip(&g.m) {
            *o = x * h[0];
        }
    }
    seen[0] |= 1;
    let tb = table(layout, Sweep::Forward, Closed::Both, &seen, &seen);
    let mul =
        |a: &[f64], b: &[f64], o: &mut [f64]| bil(&tb.runs, &sh.terms[FWD], [l; 3], 1.0, o, a, b);
    let eye = |m: &mut [f64], c: f64| sh.diag.iter().for_each(|&d| m[d * l] += c);
    mul(s, s, a2);
    mul(a2, a2, a4);
    mul(a4, a2, a6);
    let sum = |o: &mut [f64], c: [f64; 3]| {
        for (((o, x), y), w) in o.iter_mut().zip(&*a6).zip(&*a4).zip(&*a2) {
            *o = c[0] * x + c[1] * y + c[2] * w;
        }
    };
    // U = S·[A6·T1 + b7·A6 + b5·A4 + b3·A2 + b1·I], V = A6·T2 + b6·A6 + b4·A4 + b2·A2 + b0·I.
    sum(t1, [B[13], B[11], B[9]]);
    sum(t2, [B[12], B[10], B[8]]);
    sum(t, [B[7], B[5], B[3]]);
    eye(t, B[1]);
    mul(a6, t1, t);
    mul(s, t, u);
    sum(v, [B[6], B[4], B[2]]);
    eye(v, B[0]);
    mul(a6, t2, v);
    // (V − U)·R = V + U.
    for ((q, v), u) in q.iter_mut().zip(&mut *v).zip(&*u) {
        *q = *v - u;
        *v += u;
    }
    let p = v;
    let mut lu = vec![0.0; n * n];
    let mut rhs = vec![0.0; n * n];
    for (e, &(i, j)) in sh.ent.iter().enumerate() {
        lu[i * n + j] = q[e * l];
        rhs[i * n + j] = p[e * l];
    }
    let mut piv = vec![0.0; crate::sens::linsolve::lu_piv_len::<f64>(n)];
    if !crate::sens::linsolve::lu_factor_in_place_g(&mut lu, &mut piv, n) {
        return None;
    }
    let solved = |x: &mut [f64]| -> Vec<f64> {
        crate::sens::linsolve::lu_solve_rows(&lu, &piv, n, x);
        sh.ent.iter().map(|&(i, j)| x[i * n + j]).collect()
    };
    let r0 = solved(&mut rhs);
    let qi = if keep || l > 1 {
        rhs.fill(0.0);
        (0..n).for_each(|i| rhs[i * n + i] = 1.0);
        solved(&mut rhs)
    } else {
        Vec::new()
    };
    let r = if l == 1 {
        r0
    } else {
        let mut r = vec![0.0; w];
        for (e, x) in r0.iter().enumerate() {
            r[e * l] = *x;
        }
        // The value lane is the first level, alone: every other lane reads it.
        for (own, sub) in &tb.levels[1..] {
            bil(sub, &sh.terms[FWD], [l; 3], -1.0, p, q, &r);
            // `X = Q₀⁻¹·P` lane by lane: the lanes step in `X` and `P`, `Q₀⁻¹` stands still.
            let own: Vec<Run> =
                own.iter().map(|r| Run { still: Still::U, v: r.u, u: 0, ..*r }).collect();
            bil(&own, &sh.terms[FWD], [l, 1, l], 1.0, &mut r, &qi, p);
        }
        r
    };
    if !finite(&r) {
        return None;
    }
    k.truncate(if keep { 8 * w } else { 0 });
    Some(Fam { twin: g.twin, h: h.to_vec(), live: tb.out.clone(), k, qi, powers: vec![r] })
}

/// The transposed Padé formulas: `rb` the adjoint of `R`, the result `S`'s.
fn pade_rev(sh: &Shape, f: &Fam, tb: &Table, hl: usize, l: usize, rb: &[f64]) -> Vec<f64> {
    let (w, wk) = (sh.ent.len() * l, sh.ent.len() * hl);
    let k = |i: usize| &f.k[i * wk..][..wk];
    let mut all = vec![0.0; 11 * w];
    let mut ms = all.chunks_exact_mut(w);
    let [lam, done, rhs, qb, ub, b6, t1b, tb_, t2b, b4, b2] =
        std::array::from_fn(|_| ms.next().expect("eleven"));
    let st = [l, l, hl];
    // `Ā += C̄·B'`, `B̄ += A'·C̄` of `C = A·B`.
    let back = |a: usize, b: usize, c: &[f64], ab: &mut [f64], bb: &mut [f64]| {
        bil(&tb.runs, &sh.terms[ADJ_A], st, 1.0, ab, c, k(b));
        bil(&tb.runs, &sh.terms[ADJ_B], st, 1.0, bb, c, k(a));
    };
    // Q'·Λ = R̄; P̄ = Λ; Q̄ = −Λ·R'.
    rhs.copy_from_slice(rb);
    for (own, sub) in &tb.levels {
        // `C̄ = Λ` in the role of the product `Q·R`: its lanes step, `Q`'s value stands still.
        if !sub.is_empty() {
            done.copy_from_slice(lam);
            bil(sub, &sh.terms[ADJ_B], st, -1.0, rhs, done, k(Q));
        }
        bil(own, &sh.terms[ADJ_B], [l, l, 1], 1.0, lam, rhs, &f.qi);
    }
    bil(&tb.runs, &sh.terms[ADJ_A], st, -1.0, qb, lam, &f.powers[0]);
    // `Ū = Λ − Q̄`, `V̄ = Λ + Q̄`.
    for ((u, l), q) in ub.iter_mut().zip(&mut *lam).zip(&*qb) {
        *u = *l - q;
        *l += q;
    }
    let vb = lam;
    let mut sb = vec![0.0; w];
    back(S, T, ub, &mut sb, tb_);
    back(A6, T1, tb_, b6, t1b);
    back(A6, T2, vb, b6, t2b);
    for x in 0..w {
        let at =
            |i: usize| B[i] * vb[x] + B[i + 6] * t2b[x] + B[i + 1] * tb_[x] + B[i + 7] * t1b[x];
        b6[x] += at(6);
        b4[x] = at(4);
        b2[x] = at(2);
    }
    back(A4, A2, b6, b4, b2);
    square_back(sh, tb, st, b4, k(A2), b2);
    square_back(sh, tb, st, b2, k(S), &mut sb);
    sb
}

/// `X̄ += C̄·X' + X'·C̄` of `C = X·X`.
fn square_back(sh: &Shape, tb: &Table, st: [usize; 3], c: &[f64], x: &[f64], out: &mut [f64]) {
    bil(&tb.runs, &sh.terms[ADJ_A], st, 1.0, out, c, x);
    bil(&tb.runs, &sh.terms[ADJ_B], st, 1.0, out, c, x);
}

/// Whether every value of `m` is finite, without a branch per value.
fn finite(m: &[f64]) -> bool {
    // One more than an all-ones exponent carries into the sign.
    const EXP: u64 = 0x7ff << 52;
    m.iter().fold(0, |o, v| o | ((v.to_bits() & EXP) + (1 << 52))) >> 63 == 0
}

/// A plain vector's place in a call: its slots (none for a value run) and its lanes.
struct Gaps<'a> {
    from: &'a [Option<u16>],
    h: &'a [f64],
    slots: &'a [u32],
    /// Whether each depends on an input.
    moving: &'a [bool],
}

/// The states after every gap, into `out`; the gaps' groups and powers. `None` where a value is
/// not finite, a gap is negative, or no exponential exists.
fn flow(
    sys: &Arc<System>, layout: Layout, slots: &[u32], m: &[f64], x0: &[f64], gaps: &Gaps,
    store: &mut Store, keep: bool, out: &mut [f64],
) -> Option<Vec<(usize, usize)>> {
    let (l, n, nn) = (layout.lanes(), sys.n, sys.shape.n);
    store.l = l;
    let gen = store.gen(sys, slots, m, l)?;
    let (c, norm) = (store.gens[gen].c, store.gens[gen].norm);
    let call = store.calls.len();
    let mut steps = Vec::with_capacity(gaps.from.len());
    let mut x = vec![0.0; nn * l];
    let every = full(l);
    for (k, from) in gaps.from.iter().enumerate() {
        let h = &gaps.h[k * l..][..l];
        let s = crate::ode::linear::squarings(norm * h[0]).filter(|_| h[0] >= 0.0)?;
        let scale = 0.5f64.powi(s as i32);
        let hs: Vec<f64> = h.iter().map(|x| x * scale).collect();
        let fam = store.fam(gen, &hs, layout, keep)?;
        let f = &mut store.fams[fam];
        let sh = &sys.shape;
        while f.powers.len() <= s {
            let tb = table(layout, Sweep::Forward, Closed::No, &f.live, &f.live);
            let r = f.powers.last().expect("the approximant");
            let mut o = vec![0.0; r.len()];
            bil(&tb.runs, &sh.terms[FWD], [l; 3], 1.0, &mut o, r, r);
            if !finite(&o) {
                return None;
            }
            f.powers.push(o);
        }
        match from {
            Some(i) => x[..n * l].copy_from_slice(&x0[*i as usize * n * l..][..n * l]),
            None => x[..n * l].copy_from_slice(&out[(k - 1) * n * l..][..n * l]),
        }
        if nn > n {
            x[n * l] = c;
        }
        let to = &mut out[k * n * l..][..n * l];
        to.fill(0.0);
        let tb = table(layout, Sweep::Forward, Closed::No, &f.live, &every);
        bil(&tb.runs, &sh.apply[FWD], [l; 3], 1.0, to, &f.powers[s], &x);
        if keep {
            // A gap that depends on no input is its number, whichever slot holds it.
            let moves = gaps.moving.get(k).copied().unwrap_or(false);
            let h_slot = if moves { gaps.slots[k] } else { u32::MAX };
            let same = |g: &Group| (g.gen, g.fam, g.h_slot) == (gen, fam, h_slot);
            let group = store.groups.iter().position(same).unwrap_or_else(|| {
                store.groups.push(Group { gen, fam, h_slot, owner: call, step: k, scale });
                store.groups.len() - 1
            });
            steps.push((group, s));
        }
    }
    finite(out).then_some(steps)
}

/// The reverse of a [`flow`] at the lanes of `layout`, a prefix of the forward's: `out_adj` the
/// states' adjoints per seed, `in_adj` per seed the inputs' (added to), `sweeps` each seed's
/// pass. `x0` and `xs` are the start states and the states after every gap.
#[allow(clippy::too_many_arguments)]
fn flow_rev(
    sys: &System, layout: Layout, sweeps: &[Sweep], store: &Store, back: &mut Back, call: usize,
    from: &[Option<u16>], moving: &[bool], x0: &[f64], xs: &[f64], out_adj: &[f64],
    in_adj: &mut [f64],
) -> bool {
    let (l, hl) = (layout.lanes(), store.l);
    let (sh, n, nn, ns) = (&sys.shape, sys.n, sys.shape.n, from.len());
    let (na, z) = (sys.src.len(), sh.ent.len());
    let w = in_adj.len() / sweeps.len();
    let every = full(l);
    let cut = |m: &Mask| -> Mask { m.iter().zip(&every).map(|(a, b)| a & b).collect() };
    let terms = &sh.apply;
    back.0.resize_with(store.groups.len(), Vec::new);
    let (mut x, mut lam, mut to) = (vec![0.0; nn * l], vec![0.0; nn * l], vec![0.0; nn * l]);
    for (sd, &sweep) in sweeps.iter().enumerate() {
        let ob = &out_adj[sd * ns * n * l..][..ns * n * l];
        let ib = &mut in_adj[sd * w..][..w];
        let seeds = table(layout, sweep, Closed::No, &every, &every);
        lam.fill(0.0);
        for k in (0..ns).rev() {
            for (o, v) in lam.iter_mut().zip(&ob[k * n * l..][..n * l]) {
                *o += v;
            }
            let (g, p) = store.calls[call][k];
            let (g, f) = (&store.groups[g], (&mut back.0[g], &store.fams[store.groups[g].fam]));
            match from[k] {
                Some(i) => x[..n * l].copy_from_slice(&x0[i as usize * n * l..][..n * l]),
                None => x[..n * l].copy_from_slice(&xs[(k - 1) * n * l..][..n * l]),
            }
            if nn > n {
                x[n * l] = store.gens[g.gen].c;
            }
            let (seen, f) = f;
            if seen.len() <= p {
                seen.resize_with(p + 1, Vec::new);
            }
            if seen[p].is_empty() {
                seen[p] = take(sweeps.len() * z * l);
            }
            bil(
                &seeds.runs,
                &terms[ADJ_A],
                [l; 3],
                1.0,
                &mut seen[p][sd * z * l..][..z * l],
                &lam,
                &x,
            );
            let tb = table(layout, sweep, Closed::No, &every, &cut(&f.live));
            to.fill(0.0);
            bil(&tb.runs, &terms[ADJ_B], [l, l, hl], 1.0, &mut to, &lam, &f.powers[p]);
            std::mem::swap(&mut lam, &mut to);
            // The constant input has no adjoint to pass on.
            lam[n * l..].fill(0.0);
            if let Some(i) = from[k] {
                for (o, v) in ib[(na + i as usize * n) * l..][..n * l].iter_mut().zip(&lam) {
                    *o += v;
                }
                lam.fill(0.0);
            }
        }
    }
    for (gi, g) in store.groups.iter().enumerate().filter(|(_, g)| g.owner == call) {
        let (f, gen) = (&store.fams[g.fam], &store.gens[g.gen]);
        let seeds = std::mem::take(&mut back.0[gi]);
        for (sd, &sweep) in sweeps.iter().enumerate() {
            let ib = &mut in_adj[sd * w..][..w];
            let tb = table(layout, sweep, Closed::No, &every, &cut(&f.live));
            let mut rb = vec![0.0; z * l];
            for (p, w) in seeds.iter().enumerate().rev() {
                if !w.is_empty() {
                    for (o, v) in rb.iter_mut().zip(&w[sd * z * l..]) {
                        *o += v;
                    }
                }
                if p > 0 {
                    let mut o = vec![0.0; z * l];
                    square_back(sh, &tb, [l, l, hl], &rb, &f.powers[p - 1], &mut o);
                    rb = o;
                }
            }
            let sb = pade_rev(sh, f, &tb, hl, l, &rb);
            // `S = M·h`.
            let mb = if moving[g.step] {
                let (mut mb, mut hb) = (vec![0.0; z * l], vec![0.0; l]);
                let t = table(layout, sweep, Closed::No, &every, &every);
                let st = [l, l, hl];
                bil(&t.runs, &sh.scale[ADJ_A], st, 1.0, &mut mb, &sb, &f.h);
                bil(&t.runs, &sh.scale[ADJ_B], st, 1.0, &mut hb, &sb, &gen.m);
                let at = w - (ns - g.step) * l;
                for (o, v) in ib[at..][..l].iter_mut().zip(&hb) {
                    *o += v * g.scale;
                }
                mb
            } else {
                sb.iter().map(|v| v * f.h[0]).collect()
            };
            for (i, &e) in sys.src.iter().enumerate() {
                let k = if i < na - sys.n_b { 1.0 } else { 1.0 / gen.c };
                for (o, v) in ib[i * l..][..l].iter_mut().zip(&mb[e * l..]) {
                    *o += v * k;
                }
            }
        }
        seeds.into_iter().filter(|s| !s.is_empty()).for_each(give);
    }
    finite(in_adj)
}

impl LinSpec {
    pub(super) fn n_in(&self) -> usize {
        self.sys.src.len() + self.starts * self.sys.n + self.from.len()
    }
    pub(super) fn n_out(&self) -> usize {
        self.from.len() * self.sys.n
    }
    /// Each gap as a call of its own: where its inputs are (among this one's inputs, then its
    /// outputs, for the state the gap before left), which of them can carry derivatives, and
    /// where its results start.
    pub(super) fn gap_by_gap(&self) -> Vec<super::GapCall<LinSpec>> {
        let (na, n) = (self.sys.src.len(), self.sys.n);
        let gaps = na + self.starts * n;
        let one = |(g, from): (usize, &Option<u16>)| {
            let start = match from {
                Some(s) => na + *s as usize * n,
                None => self.n_in() + (g - 1) * n,
            };
            let ins = (0..na).chain(start..start + n).chain([gaps + g]);
            let moving = vec![self.moving[g]];
            super::GapCall {
                spec: LinSpec { sys: self.sys.clone(), from: vec![Some(0)], starts: 1, moving },
                ins: ins.map(|i| i as u32).collect(),
                dirs: (0..(na + n + usize::from(self.moving[g])) as u32).collect(),
                at: g * n,
            }
        };
        self.from.iter().enumerate().map(one).collect()
    }

    /// The call over `layout`, its exponentials shared through `store`. With `keep`, the call is
    /// kept there for its reverse, under the number returned.
    pub(super) fn run(
        &self, layout: Layout, args: &[u32], inputs: &[f64], store: &mut Store, keep: bool,
        out: &mut [f64],
    ) -> Option<usize> {
        let l = layout.lanes();
        let (na, nx) = (self.sys.src.len(), self.starts * self.sys.n);
        let (m, rest) = inputs.split_at(na * l);
        let (x0, h) = rest.split_at(nx * l);
        let gaps = Gaps { from: &self.from, h, slots: &args[na + nx..], moving: &self.moving };
        let steps = flow(&self.sys, layout, &args[..na], m, x0, &gaps, store, keep, out);
        if steps.is_none() && recording_open() && !finite(out) {
            // An overflowed result is a point the value path cannot score either; no
            // exponential at finite values stays the point's.
            note_nonfinite();
        }
        store.calls.push(steps?);
        Some(store.calls.len() - 1)
    }

    /// The reverse of the kept call `call`, one pass of `sweeps` per seed.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn run_rev(
        &self, layout: Layout, sweeps: &[Sweep], store: &Store, back: &mut Back, call: usize,
        inputs: &[f64], xs: &[f64], out_adj: &[f64], in_adj: &mut [f64],
    ) -> bool {
        let x0 = &inputs[self.sys.src.len() * layout.lanes()..];
        flow_rev(
            &self.sys,
            layout,
            sweeps,
            store,
            back,
            call,
            &self.from,
            &self.moving,
            x0,
            xs,
            out_adj,
            in_adj,
        )
    }
}

/// The states of `x' = A·x + b` after each gap `h[k]`, from the start state `x0[from[k]]` or,
/// where that is `None`, from the state after the gap before. `a` is `n×n` row-major, `x0` holds
/// `n` per start. Exact at every length `h ≥ 0`.
pub fn flow_f64(
    a: &[f64], b: &[f64], x0: &[f64], from: &[Option<u16>], h: &[f64],
) -> Option<Vec<f64>> {
    let n = b.len();
    let held = held(n, |i, j| a[i * n + j] != 0.0, |i| b[i] != 0.0);
    let sys = SYSTEMS.with(|c| {
        let mut c = c.borrow_mut();
        if let Some((_, s)) = c.iter().find(|(k, _)| *k == held) {
            return s.clone();
        }
        let s = Arc::new(System::of(n, &held));
        if c.len() >= 16 {
            c.clear();
        }
        c.push((held.clone(), s.clone()));
        s
    });
    let m: Vec<f64> = inputs(&held, a, b);
    let mut out = vec![0.0; from.len() * n];
    // Taken out for the call; a nested one starts empty.
    let mut store = VALUES.with(|c| std::mem::take(&mut *c.borrow_mut()));
    if store.fams.len() > KEPT || store.gens.len() > KEPT {
        store = Store::default();
    }
    let gaps = Gaps { from, h, slots: &[], moving: &[] };
    let ok = flow(&sys, Layout::F64, &[], &m, x0, &gaps, &mut store, false, &mut out);
    VALUES.with(|c| *c.borrow_mut() = store);
    ok.map(|_| out)
}

/// The held entries of `[A | b]`, row-major.
fn held(n: usize, a: impl Fn(usize, usize) -> bool, b: impl Fn(usize) -> bool) -> Vec<bool> {
    let w = n + 1;
    (0..n * w).map(|x| if x % w < n { a(x / w, x % w) } else { b(x / w) }).collect()
}

/// A call's matrix inputs in [`System::src`]'s order.
fn inputs<T: Copy>(held: &[bool], a: &[T], b: &[T]) -> Vec<T> {
    let n = b.len();
    let of = |last: bool| (0..held.len()).filter(move |&x| held[x] && (x % (n + 1) == n) == last);
    let a = of(false).map(|x| a[x / (n + 1) * n + x % (n + 1)]);
    a.chain(of(true).map(|x| b[x / (n + 1)])).collect()
}

/// Record [`flow_f64`] as one call. `None` fails the recording.
pub fn record_flow(
    a: &[Tr], b: &[Tr], x0: &[Tr], from: &[Option<u16>], h: &[Tr],
) -> Option<Vec<Tr>> {
    let n = b.len();
    let zero = |x: &Tr| crate::sens::linsolve::structural_zero(*x);
    let held = held(n, |i, j| !zero(&a[i * n + j]), |i| !zero(&b[i]));
    let spec = LinSpec {
        sys: Arc::new(System::of(n, &held)),
        from: from.to_vec(),
        starts: x0.len() / n,
        moving: h.iter().map(|x| x.dep).collect(),
    };
    let args: Vec<Tr> = inputs(&held, a, b)
        .into_iter()
        .chain(x0.iter().copied())
        .chain(h.iter().copied())
        .collect();
    let vals: Vec<f64> = args.iter().map(|v| v.v).collect();
    let regs: Vec<u32> = args.iter().map(|v| v.r as u32).collect();
    let mut out = vec![0.0; spec.n_out()];
    if spec.run(Layout::F64, &regs, &vals, &mut Store::default(), false, &mut out).is_none() {
        // The value path declines here on a value no guard watches, so a plan could not follow
        // it: the recording fails, which costs this point the fallback, never a wrong answer.
        fail_here("a linear segment's record-time run failed");
        return None;
    }
    Some(record_call(CallKind::Linear(Segment::Flow(Arc::new(spec))), regs.into_iter(), &out))
}

#[cfg(test)]
#[path = "kernel_jit_linear_tests.rs"]
mod tests;
