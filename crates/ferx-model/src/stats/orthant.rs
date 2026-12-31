//! `ln Pr(Z_1 < b_1, …, Z_m < b_m)` of a standard normal vector, for the residual correlations a
//! model can state: the joint likelihood of the M3-censored records of a correlated residual
//! given the observed ones ([`crate::sens::focei_kernel`]).
//!
//! Each structure is an iterated one-dimensional quadrature (own choice of the rules and of their
//! node counts, measured in the tests): the forward recursion of one Markov process or of two,
//! the integral over the common part of an equicorrelated vector (Dunnett and Sobel 1955,
//! *Biometrika* 42:258), or the nested integral of two or three variables ([`Few`]).
//!
//! **Derivatives.** The kernels need them along few directions, not over the rows. The family
//! `S_k(x; d_1, …, d_k) = Dᵏ ln Pr(x)[d_1, …, d_k]` is closed under differentiation along `ẋ, ḋ`:
//! `Ṡ_k = S_{k+1}(x; d, ẋ) + Σ_i S_k(x; …, ḋ_i, …)`, which is what a dual number takes
//! ([`dual`]). A plain or a recording type has `S_k` as a host function of all its arguments with
//! its derivative tensors at them, in the Taylor polynomial of `y − ŷ`, `ŷ` the arguments' values
//! ([`taylor`]). `y − ŷ` is zero in value and carries the derivatives of `y`.

use crate::math::PortableMath;
use crate::sens::jet::DualT;
use crate::sens::num::{BranchCmp, ByGradient, HostFn, JetFn, NonRecRead, PkNum};
use crate::stats::special::log_normal_cdf;

/// How the `m` limits are correlated, and with it the arguments after them.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Structure {
    /// One Markov process, or `two` ([`recursion`]): the correlation of each neighbouring pair,
    /// and for two the turn between their loadings. A bit of `observed` marks a row whose value
    /// is known: its density takes the place of its probability.
    Recursion { observed: u128, two: bool },
    /// One correlation of every pair, `≥ 0`.
    Common,
    /// One correlation of every pair in each of two processes ([`two_common`]): the angle of
    /// each row's loadings, then the correlation. `observed` as above.
    TwoCommon { observed: u128 },
    /// Three variables and their correlations `(1,2), (1,3), (2,3)`.
    Three,
}

/// The rows whose `observed` bits two `f64` hold exactly.
pub(crate) const MOST_ROWS: usize = 104;

/// The highest derivative any caller takes: the covariance step's second one of a Hessian.
const ORDERS: usize = 4;

/// `ln Pr(Z < b)`; `r` as `structure` reads it.
pub(crate) fn ln_orthant<T: PkNum>(structure: Structure, b: &[T], r: &[T]) -> T {
    match (b, structure) {
        ([b], Structure::Recursion { observed: 0, .. }) => b.jet_unary(JetFn::LogNormCdf),
        _ => T::ln_orthant(structure, b.len(), &[b, r].concat(), &[]),
    }
}

/// [`ln_orthant`] and its derivatives in `(b, r)`, in one sweep.
pub(crate) fn ln_orthant_gradient(structure: Structure, b: &[f64], r: &[f64]) -> (f64, Vec<f64>) {
    match (b, structure) {
        ([b], Structure::Recursion { observed: 0, .. }) => {
            let [v, d, ..] = JetFn::LogNormCdf.jet(*b);
            (v, vec![d])
        }
        _ => Of { structure, m: b.len(), k: 0 }.mixed(&[b, r].concat(), true),
    }
}

/// `S_k` on a dual number, from its base's.
pub(crate) fn dual<const N: usize, B: PkNum>(
    structure: Structure, m: usize, x: &[DualT<N, B>], along: &[Vec<DualT<N, B>>],
) -> DualT<N, B> {
    let value = |x: &[DualT<N, B>]| -> Vec<B> { x.iter().map(|x| x.v).collect() };
    let (xv, dv) = (value(x), along.iter().map(|d| value(d)).collect::<Vec<_>>());
    let g = std::array::from_fn(|l| {
        let part = |x: &[DualT<N, B>]| -> Option<Vec<B>> {
            let g: Vec<B> = x.iter().map(|x| x.g[l]).collect();
            let zero = |g: &B| g.is_constant() && g.br_cmp_c(BranchCmp::Eq, 0.0);
            (!g.iter().all(zero)).then_some(g)
        };
        let mut sum = B::from_f64(0.0);
        if let Some(d) = part(x) {
            sum = B::ln_orthant(structure, m, &xv, &[&dv[..], &[d]].concat());
        }
        for (i, d) in along.iter().enumerate() {
            if let Some(d) = part(d) {
                let mut dv = dv.clone();
                dv[i] = d;
                sum = sum + B::ln_orthant(structure, m, &xv, &dv);
            }
        }
        sum
    });
    DualT { v: B::ln_orthant(structure, m, &xv, &dv), g }
}

/// `S_k` on a plain or a recording type. `NaN` past the highest order, as a jet function's.
pub(crate) fn taylor<T: PkNum>(structure: Structure, m: usize, x: &[T], along: &[Vec<T>]) -> T {
    let k = along.len();
    if k > ORDERS - 1 {
        return T::from_f64(f64::NAN);
    }
    let y: Vec<T> = x.iter().chain(along.iter().flatten()).copied().collect();
    let at: Vec<T> = y.iter().map(|y| y.value_only()).collect();
    let d: Vec<T> = y.iter().zip(&at).map(|(&y, &at)| y - at).collect();
    let (code, observed) = match structure {
        Structure::Recursion { observed, two } => (two as u8, observed),
        Structure::Common => (2, 0),
        Structure::Three => (3, 0),
        Structure::TwoCommon { observed } => (4, observed),
    };
    let word = |shift: u32| (observed >> shift & ((1 << 52) - 1)) as f64;
    let tensor = |order: usize| {
        let head = [order as f64, k as f64, code as f64, m as f64, word(0), word(52)];
        // A recording's variant below the derivative order of a tensor has it multiplied by zero:
        // its first argument then differs from the second, and the call returns zeros.
        let first = at[0];
        let wanted = T::order_gate(order as u8, first + T::from_f64(1.0), first);
        let args: Vec<T> =
            (head.into_iter().map(T::from_f64).chain([wanted])).chain(at.iter().copied()).collect();
        T::host(HostFn::LnOrthant, &args)
    };
    let mut sum = tensor(0)[0];
    // The powers of `d` with a jet left: none on a plain number, `n` on one of order `n`.
    let mut power = d.clone();
    for order in 1..=ORDERS - k {
        if power.iter().all(|p| p.is_constant()) {
            break;
        }
        let terms = horner(&d, 0, order, &mut tensor(order).into_iter());
        sum = sum + terms.unwrap_or(T::from_f64(f64::NAN));
        power.iter_mut().zip(&d).for_each(|(p, &d)| *p = *p * d);
    }
    sum
}

/// `Σ c_α d^α` over the multi-indices of degree `order` in `d[from..]`, sorted, `c` in their order.
fn horner<T: PkNum>(
    d: &[T], from: usize, order: usize, c: &mut impl Iterator<Item = T>,
) -> Option<T> {
    if order == 0 {
        return c.next();
    }
    let mut sum = T::from_f64(0.0);
    for i in from..d.len() {
        sum = sum + d[i] * horner(d, i, order - 1, c)?;
    }
    Some(sum)
}

/// [`HostFn::LnOrthant`]: the derivatives of one order of `S_k`, each over its multi-index's
/// factorial.
pub(crate) fn ln_orthant_tensor(args: &[f64]) -> Vec<f64> {
    let [order, k, code, m] = [0, 1, 2, 3].map(|i| args[i] as usize);
    let observed = args[4] as u128 | (args[5] as u128) << 52;
    let structure = match code {
        2 => Structure::Common,
        3 => Structure::Three,
        4 => Structure::TwoCommon { observed },
        two => Structure::Recursion { observed, two: two == 1 },
    };
    let of = Of { structure, m, k };
    let (wanted, y) = (args[6], &args[7..]);
    if wanted != y[0] && !y[0].is_nan() {
        return vec![0.0; tensor_len(args).unwrap_or(1)];
    }
    let mut out = Vec::new();
    match order {
        0 => out.push(of.mixed(y, false).0),
        1 => out = of.mixed(y, true).1,
        2 => of.second(y, 0, &mut |i, j, v| out.push(v / factorial(&[i, j]))),
        3 => (0..y.len()).for_each(|i| {
            of.second(&seed(y, i), i, &mut |j, l, v| out.push(v.g[0] / factorial(&[i, j, l])))
        }),
        _ => (0..y.len()).for_each(|h| {
            (h..y.len()).for_each(|i| {
                of.second(&seed(&seed(y, h), i), i, &mut |j, l, v| {
                    out.push(v.g[0].g[0] / factorial(&[h, i, j, l]))
                })
            })
        }),
    }
    out
}

/// The number of entries of a derivative tensor, by the arguments of its call; `None` for the
/// value.
pub(crate) fn tensor_len(args: &[f64]) -> Option<usize> {
    let (order, n) = (args[0] as usize, args.len() - 7);
    (order > 0).then(|| (0..order).fold(1, |c, i| c * (n + i) / (i + 1)))
}

/// `α!` of the sorted multi-index with the entries `at`.
fn factorial(at: &[usize]) -> f64 {
    let (mut product, mut run) = (1.0, 1.0);
    for w in at.windows(2) {
        run = if w[0] == w[1] { run + 1.0 } else { 1.0 };
        product *= run;
    }
    product
}

/// `x` with the unit jet in direction `i`.
fn seed<T: PkNum>(x: &[T], i: usize) -> Vec<DualT<1, T>> {
    let unit = |k: usize| T::from_f64((k == i) as u8 as f64);
    x.iter().enumerate().map(|(k, &v)| DualT { v, g: [unit(k)] }).collect()
}

/// `S_k` of one structure as a function of `y = (x, d_1, …, d_k)`.
#[derive(Clone, Copy)]
struct Of {
    structure: Structure,
    m: usize,
    k: usize,
}

/// `(S_k, ∂S_k)` from the next lower one on a dual along `d_k`: the derivative by `d_k` is the
/// lower one's by `x`.
macro_rules! mixed {
    ($name:ident, $lower:ident) => {
        fn $name<T: PkNum>(&self, x: &[T], along: &[&[T]], sweep: bool) -> (T, Vec<T>) {
            let (last, rest) = along.split_last().expect("a direction");
            let zero = T::from_f64(0.0);
            let lift = |x: &[T], g: &dyn Fn(usize) -> T| -> Vec<DualT<1, T>> {
                x.iter().enumerate().map(|(i, &v)| DualT { v, g: [g(i)] }).collect()
            };
            let rest: Vec<_> = rest.iter().map(|d| lift(d, &|_| zero)).collect();
            let rest: Vec<_> = rest.iter().map(Vec::as_slice).collect();
            let (s, by) = self.$lower(&lift(x, &|i| last[i]), &rest, sweep);
            if !sweep {
                return (s.g[0], Vec::new());
            }
            let along = by.iter().map(|b| b.g[0]);
            (s.g[0], along.chain(by[..x.len()].iter().map(|b| b.v)).collect())
        }
    };
}

impl Of {
    /// `(S_k, ∂S_k)`, the derivatives only when `sweep` asks for them.
    fn mixed<T: PkNum>(&self, y: &[T], sweep: bool) -> (T, Vec<T>) {
        let parts: Vec<&[T]> = y.chunks(y.len() / (self.k + 1)).collect();
        match self.k {
            0 => self.mixed0(y, &[], sweep),
            1 => self.mixed1(parts[0], &parts[1..], sweep),
            2 => self.mixed2(parts[0], &parts[1..], sweep),
            _ => self.mixed3(parts[0], &parts[1..], sweep),
        }
    }

    mixed!(mixed3, mixed2);
    mixed!(mixed2, mixed1);
    mixed!(mixed1, mixed0);

    fn mixed0<T: PkNum>(&self, x: &[T], _: &[&[T]], sweep: bool) -> (T, Vec<T>) {
        match self.structure {
            Structure::Recursion { observed: 0, two: false } if self.m == 2 => few(x, sweep),
            Structure::Recursion { observed, two } => recursion(self.m, observed, two, x, sweep),
            Structure::Common => common(&x[..self.m], x[self.m], sweep),
            Structure::TwoCommon { observed } => {
                let (z, r) = x.split_at(self.m);
                two_common(z, &r[..self.m], r[self.m], observed, sweep)
            }
            Structure::Three => few(x, sweep),
        }
    }

    /// The second derivatives `(i, j)`, `from ≤ i ≤ j`, in order. `S_k` is linear in each of its
    /// directions, so only `x` is differentiated twice: the block of two directions is that of
    /// `x` with itself of the `S` of the others, and one direction's with itself is zero.
    fn second<T: PkNum>(&self, y: &[T], from: usize, each: &mut impl FnMut(usize, usize, T)) {
        let n = y.len() / (self.k + 1);
        for (i, row) in (from..n).zip(self.rows(y, from, n)) {
            row[i..].iter().enumerate().for_each(|(j, &v)| each(i, i + j, v));
        }
        for a in (1..=self.k).filter(|a| from < (a + 1) * n) {
            let block = |b: usize| {
                let others = y.chunks(n).enumerate().filter(|(c, _)| *c != a && *c != b);
                let others: Vec<T> = others.flat_map(|(_, part)| part.iter().copied()).collect();
                Of { k: self.k - 2, ..*self }.rows(&others, 0, n)
            };
            let blocks: Vec<Vec<Vec<T>>> = (a + 1..=self.k).map(block).collect();
            for i in from.max(a * n)..(a + 1) * n {
                (i..(a + 1) * n).for_each(|j| each(i, j, T::from_f64(0.0)));
                for (b, block) in (a + 1..).zip(&blocks) {
                    (0..n).for_each(|j| each(i, b * n + j, block[i - a * n][j]));
                }
            }
        }
    }

    /// The derivatives of the gradient in the inputs `from..to`, a few at a time.
    fn rows<T: PkNum>(&self, y: &[T], from: usize, to: usize) -> Vec<Vec<T>> {
        let mut rows = Vec::with_capacity(to.saturating_sub(from));
        for start in (from..to).step_by(LANES) {
            let by = self.mixed(&seeds(y, start), true).1;
            for l in 0..LANES.min(to - start) {
                rows.push(by.iter().map(|b| b.g[l]).collect());
            }
        }
        rows
    }
}

/// The directions one dual carries.
const LANES: usize = 4;

/// `x` with the unit jets of the [`LANES`] directions from `start`.
fn seeds<T: PkNum>(x: &[T], start: usize) -> Vec<DualT<LANES, T>> {
    let unit = |k: usize, l: usize| T::from_f64((k == start + l) as u8 as f64);
    let lift = |(k, &v): (usize, &T)| DualT { v, g: std::array::from_fn(|l| unit(k, l)) };
    x.iter().enumerate().map(lift).collect()
}

/// `−2 ln` of the density an integration range leaves out, relative to its largest.
const TAIL: f64 = 50.0;

/// The Gauss-Legendre rule on `[0, 1]` with `n` nodes (Golub and Welsch 1969).
fn legendre(n: usize) -> std::sync::Arc<[[f64; 2]]> {
    type Rules = std::collections::HashMap<usize, std::sync::Arc<[[f64; 2]]>>;
    static RULES: std::sync::OnceLock<std::sync::Mutex<Rules>> = std::sync::OnceLock::new();
    let mut rules = RULES.get_or_init(Default::default).lock().unwrap_or_else(|e| e.into_inner());
    let rule = rules.entry(n).or_insert_with(|| {
        let mut jacobi = nalgebra::DMatrix::<f64>::zeros(n, n);
        for k in 1..n {
            let beta = 0.5 / (1.0 - 1.0 / (4.0 * (k * k) as f64)).sqrt();
            jacobi[(k - 1, k)] = beta;
            jacobi[(k, k - 1)] = beta;
        }
        let eigen = jacobi.symmetric_eigen();
        let node =
            |k: usize| [0.5 * (1.0 + eigen.eigenvalues[k]), eigen.eigenvectors[(0, k)].powi(2)];
        (0..n).map(node).collect()
    });
    rule.clone()
}

/// A rule's nodes on `[0, 1]`, for an integrand that varies over a `1/lengths` part of the range.
/// `graded` gathers them at the upper end, where a negative correlation concentrates it.
fn unit_rule(lengths: f64, graded: bool) -> Vec<[f64; 2]> {
    let (base, slope) = if graded { (14.0, 1.5) } else { (12.0, 1.3) };
    let n = (base + slope * lengths).ceil();
    // An unusable limit reads as such, not as a rule of that many nodes.
    let nodes = legendre(if n.is_finite() { (n as usize).clamp(1, 400) } else { 1 });
    let at = |&[x, w]: &[f64; 2]| if graded { [1.0 - x * x, 2.0 * w * x] } else { [x, w] };
    nodes.iter().map(at).collect()
}

/// [`unit_rule`] on `[low, high]` for an integrand that varies over the length `scale`.
fn rule<T: PkNum>(low: T, high: T, scale: f64, graded: bool) -> Vec<(T, T)> {
    let width = high - low;
    let at = |[t, w]: [f64; 2]| (low + width * T::from_f64(t), width * T::from_f64(w));
    unit_rule(width.plain() / scale, graded).into_iter().map(at).collect()
}

/// The nodes of one row of a [`recursion`], each with its weight, and what both gain with the
/// row's limit: a limit's rule, or an observed row's one point.
struct Nodes<T> {
    at: Vec<[T; 2]>,
    gain: Vec<[f64; 2]>,
}

/// The transitions of a [`recursion`] from the nodes `(e, h)` of one `e`: per new `e` and old `h`,
/// and per old and new `h`, the factor and its scaled distance from the mean.
struct Step<T> {
    along: Vec<[T; 2]>,
    beside: Vec<[T; 2]>,
}

/// `exp(shift − ½(x + k·d)²)` with `x + k·d`, `k < n`, from the one nearest its peak outward: three
/// exponentials for a row of a transition on evenly spaced nodes.
fn ladder<T: PkNum>(x: T, d: T, n: usize, shift: f64, out: &mut Vec<[T; 2]>) {
    let c = T::from_f64;
    let half = c(0.5);
    let start = out.len();
    let at = |k: usize| x + d * c(k as f64);
    out.extend((0..n).map(|k| [c(0.0), at(k)]));
    let peak = (-x.plain() / d.plain()).round();
    let peak = if peak.is_finite() { (peak.max(0.0) as usize).min(n - 1) } else { 0 };
    let top = at(peak);
    let value = (c(shift) - half * top * top).exp();
    out[start + peak][0] = value;
    if n == 1 {
        return;
    }
    let square = d * d;
    let shrink = (-square).exp();
    let mut go = |to: &mut dyn Iterator<Item = usize>, d: T| {
        let (mut value, mut ratio) = (value, (-d * top - half * square).exp());
        for k in to {
            value = value * ratio;
            ratio = ratio * shrink;
            out[start + k][0] = value;
        }
    };
    go(&mut (peak + 1..n), d);
    go(&mut (0..peak).rev(), -d);
}

/// `(ln p, ∂ ln p)` over `x = [z, r, turn]` of a chain of `m` rows: the density of its `observed`
/// rows at `z` times the probability that the others lie below `z`. The forward recursion of a
/// hidden Markov likelihood, and its reverse sweep.
///
/// One process: `z_i` is standard normal with `Cor(z_i, z_{i+1}) = r_i`. Two (`turn` given): row
/// `i` reads `e = cos t·Z₁ + sin t·Z₂` of two independent such processes, and `turn_i` is
/// `t_{i+1} − t_i`. The state is then `(e, h)`, `h` the combination at right angles to `e`; no row
/// limits it, so a trapezoidal rule integrates it.
fn recursion<T: PkNum>(m: usize, observed: u128, two: bool, x: &[T], sweep: bool) -> (T, Vec<T>) {
    let c = T::from_f64;
    let (zero, one, half) = (c(0.0), c(1.0), c(0.5));
    let (z, rest) = x.split_at(m);
    let (r, turn) = rest.split_at(m - 1);
    let seen = |i: usize| observed >> i & 1 == 1;
    let top = chain_mode(m, observed, two, &x.iter().map(|x| x.plain()).collect::<Vec<_>>());
    let nodes = |i: usize| -> Nodes<T> {
        if seen(i) {
            return Nodes { at: vec![[z[i], one]], gain: vec![[1.0, 0.0]] };
        }
        let beside = || r[i.saturating_sub(1)..(i + 1).min(m - 1)].iter().map(|r| r.plain());
        let q = beside().map(f64::abs).fold(0.0, f64::max);
        let [top, _, a] = top[i];
        let low = top - ((a * a + TAIL).sqrt() - a);
        let far = top + TAIL.sqrt();
        let (high, moves) = if z[i].plain() >= far { (c(far), 0.0) } else { (z[i], 1.0) };
        let width = high - c(low);
        let rule = unit_rule(width.plain() / (1.0 - q * q).sqrt(), beside().any(|r| r < 0.0));
        Nodes {
            at: rule.iter().map(|&[t, w]| [c(low) + width * c(t), width * c(w)]).collect(),
            gain: rule.iter().map(|&[t, w]| [moves * t, moves * w]).collect(),
        }
    };
    let grid: Vec<Nodes<T>> = (0..m).map(nodes).collect();
    let spread: Vec<T> = r.iter().map(|&r| (one - r * r).sqrt()).collect();
    // The second coordinates' nodes, about their value at the mode, and their weight.
    let (across, h_step): (Vec<f64>, f64) = if two {
        let narrowest = spread.iter().map(|s| s.plain()).fold(1.0, f64::min);
        let n = (4.0 + 12.5 / narrowest).ceil().min(400.0) as usize;
        let step = 12.0 / (n - 1) as f64;
        ((0..n).map(|k| step * k as f64 - 6.0).collect(), step)
    } else {
        (vec![0.0], 1.0)
    };
    let (n_h, dims) = (across.len(), if two { 2.0 } else { 1.0 });
    let norm = (2.0 * std::f64::consts::PI).ppowf(-0.5 * dims);
    let turned: Vec<[T; 2]> = match two {
        true => turn.iter().map(|&t| [t.cos(), t.sin()]).collect(),
        false => vec![[one, zero]; m - 1],
    };
    // Each exponent is taken relative to its value at the mode.
    let first = 0.5 * (top[0][0] * top[0][0] + top[0][1] * top[0][1]);
    let base: Vec<[f64; 2]> = (0..m - 1)
        .map(|i| {
            let ([e, h, _], [cs, sn]) = (top[i], turned[i].map(|t| t.plain()));
            let to = [cs * e + sn * h, cs * h - sn * e];
            [0, 1].map(|l| {
                let u = (top[i + 1][l] - r[i].plain() * to[l]) / spread[i].plain();
                0.5 * u * u
            })
        })
        .collect();
    // The later rows' part of the density is log-concave in a row's `(e, h)`: at most its tangent
    // at the mode. Times that tangent a node's mass bounds its share of the whole, by which it
    // may be dropped, and stays near 1 beside an outlying row. The factors are taken out again
    // where the row passes on, so they enter no derivative.
    let tangent: Vec<Vec<f64>> = (0..m)
        .map(|i| {
            let slope = if i + 1 < m {
                let ([e, h, _], [cs, sn]) = (top[i], turned[i].map(|t| t.plain()));
                let (r, s) = (r[i].plain(), spread[i].plain());
                let to = [cs * e + sn * h, cs * h - sn * e];
                let u = [0, 1].map(|l| r * (top[i + 1][l] - r * to[l]) / (s * s));
                [cs * u[0] - sn * u[1], cs * u[1] + sn * u[0]]
            } else {
                [0.0; 2]
            };
            let nodes = grid[i].at.iter().flat_map(|e| across.iter().map(move |h| (e[0], h)));
            nodes.map(|(e, h)| (slope[0] * (e.plain() - top[i][0]) + slope[1] * h).pexp()).collect()
        })
        .collect();
    // The means of `(e, h)` after a step.
    let mean = |i: usize, e: T, h: f64| {
        let ([cs, sn], h) = (turned[i], c(h));
        [r[i] * (cs * e + sn * h), r[i] * (cs * h - sn * e)]
    };
    let step = |i: usize, e: T| -> Step<T> {
        let (sd, n_e) = (spread[i], grid[i + 1].at.len());
        let mut along = Vec::with_capacity(n_e * n_h);
        let rise = r[i] * turned[i][1] * c(h_step) / sd;
        for &[y, w] in &grid[i + 1].at {
            let from = along.len();
            let at = mean(i, e, top[i][1] + across[0])[0];
            ladder((y - at) / sd, -rise, n_h, base[i][0], &mut along);
            along[from..].iter_mut().for_each(|a| a[0] = a[0] * w);
        }
        let mut beside = Vec::with_capacity(n_h * n_h);
        for h in across.iter().map(|h| top[i][1] + h) {
            match two {
                true => {
                    let from = beside.len();
                    let x = (c(top[i + 1][1] + across[0]) - mean(i, e, h)[1]) / sd;
                    ladder(x, c(h_step) / sd, n_h, base[i][1], &mut beside);
                    beside[from..].iter_mut().for_each(|b| b[0] = b[0] * c(h_step));
                }
                false => beside.push([one, zero]),
            }
        }
        Step { along, beside }
    };
    let scale = |i: usize| match two {
        true => c(norm) / (spread[i] * spread[i]),
        false => c(norm) / spread[i],
    };
    let start = |&[e, w]: &[T; 2]| -> Vec<T> {
        let phi = |&h: &f64| {
            let h = top[0][1] + h;
            (c(first - 0.5 * h * h) - half * e * e).exp() * w * c(h_step * norm)
        };
        across.iter().map(phi).collect()
    };
    let mut log = c(-first);
    // Per row the density at its nodes times their weights, over its sum, and the sum.
    let mut rows: Vec<(Vec<T>, T)> = Vec::with_capacity(m);
    let mut f: Vec<T> = grid[0].at.iter().flat_map(start).collect();
    for i in 0..m {
        f.iter_mut().zip(&tangent[i]).for_each(|(f, &t)| *f = *f * c(t));
        let total = f.iter().fold(zero, |s, &f| s + f);
        f.iter_mut().for_each(|f| *f = *f / total);
        log = log + total.ln();
        let mut next = Vec::new();
        if i + 1 < m {
            next = vec![zero; grid[i + 1].at.len() * n_h];
            let by_e = f.chunks_exact(n_h).zip(tangent[i].chunks_exact(n_h));
            for (&[e, _], (f, tangent)) in grid[i].at.iter().zip(by_e) {
                if f.iter().all(|&f| negligible(f)) {
                    continue;
                }
                let s = step(i, e);
                for (b, &f) in f.iter().enumerate() {
                    if negligible(f) {
                        continue;
                    }
                    let f = f / c(tangent[b]);
                    let to = &s.beside[b * n_h..(b + 1) * n_h];
                    for (row, along) in next.chunks_exact_mut(n_h).zip(s.along.chunks_exact(n_h)) {
                        let fp = f * along[b][0];
                        row.iter_mut().zip(to).for_each(|(o, q)| *o = *o + fp * q[0]);
                    }
                }
            }
            let k = scale(i);
            next.iter_mut().for_each(|f| *f = *f * k);
            log = log - c(base[i][0] + base[i][1]);
        }
        rows.push((std::mem::replace(&mut f, next), total));
    }

    if !sweep {
        return (log, Vec::new());
    }
    // Reverse: `g` is `∂ ln p` by the row's density before its division by the sum, over which
    // it is `h/total`, `h` the derivative by the divided one.
    let mut grad = vec![zero; x.len()];
    let mut g = vec![one / rows[m - 1].1; rows[m - 1].0.len()];
    // What a row's nodes and weights give its limit.
    let limit = |i: usize, by_node: &[T], g: &[T], grad: &mut Vec<T>| {
        let (f, total) = &rows[i];
        for (k, (&[_, w], &[at, gain])) in grid[i].at.iter().zip(&grid[i].gain).enumerate() {
            let range = k * n_h..(k + 1) * n_h;
            let mass = f[range.clone()].iter().zip(&g[range]).fold(zero, |s, (&f, &g)| s + f * g);
            grad[i] = grad[i] + by_node[k] * c(at) + mass * *total / w * c(gain);
        }
    };
    for i in (0..m - 1).rev() {
        let (f, total) = (&rows[i].0, rows[i].1);
        let k = scale(i);
        let by_mass: Vec<T> = g.iter().zip(&tangent[i + 1]).map(|(&g, &t)| g * c(t)).collect();
        let mut by_next = vec![zero; grid[i + 1].at.len()];
        let mut by_node = vec![zero; grid[i].at.len()];
        let mut h_bar = vec![zero; f.len()];
        let (mut by_spread, mut by_r, mut by_turn) = (zero, zero, zero);
        for (a, &[e, _]) in grid[i].at.iter().enumerate() {
            if f[a * n_h..(a + 1) * n_h].iter().all(|&f| negligible(f)) {
                continue;
            }
            let s = step(i, e);
            for (b, h) in across.iter().map(|h| top[i][1] + h).enumerate() {
                if negligible(f[a * n_h + b]) {
                    continue;
                }
                let to = &s.beside[b * n_h..(b + 1) * n_h];
                let along = s.along.iter().skip(b).step_by(n_h);
                let k = k / c(tangent[i][a * n_h + b]);
                let weight = f[a * n_h + b] * k;
                // Sums over the new nodes of `g·p·q`, and with `u₁`, `u₂`, `u₁² + u₂²`.
                let mut sums = [zero; 4];
                for ((row, &[p, u]), by) in by_mass.chunks_exact(n_h).zip(along).zip(&mut by_next) {
                    let mut t = [zero; 3];
                    for (&g, &[q, v]) in row.iter().zip(to) {
                        let gq = g * q;
                        t = [t[0] + gq, t[1] + gq * v, t[2] + gq * v * v];
                    }
                    let [t0, t1, t2] = t.map(|t| t * p);
                    let u0 = u * t0;
                    sums = [sums[0] + t0, sums[1] + u0, sums[2] + t1, sums[3] + u * u0 + t2];
                    *by = *by - weight * u0 / spread[i];
                }
                h_bar[a * n_h + b] = sums[0] * k;
                let [m1, m2] = mean(i, e, h);
                let [d1, d2] = [weight * sums[1] / spread[i], weight * sums[2] / spread[i]];
                let [cs, sn] = turned[i];
                by_node[a] = by_node[a] + r[i] * (cs * d1 - sn * d2);
                by_turn = by_turn + m2 * d1 - m1 * d2;
                by_r = by_r + (cs * e + sn * c(h)) * d1 + (cs * c(h) - sn * e) * d2;
                by_spread = by_spread + weight * (sums[3] - c(dims) * sums[0]) / spread[i];
            }
        }
        limit(i + 1, &by_next, &g, &mut grad);
        grad[m + i] = grad[m + i] + by_r - by_spread * r[i] / spread[i];
        if two {
            grad[2 * m - 1 + i] = by_turn;
        }
        g = h_bar.into_iter().map(|h| h / total).collect();
        if i > 0 {
            // The node of row `i` is also the one its own transition goes to.
            carry(&mut grad[i], &by_node, &grid[i]);
        } else {
            let (f, total) = &rows[0];
            for (a, &[e, _]) in grid[0].at.iter().enumerate() {
                let range = a * n_h..(a + 1) * n_h;
                let of = f[range.clone()].iter().zip(&g[range]);
                let mass = of.fold(zero, |s, (&f, &g)| s + f * g);
                by_node[a] = by_node[a] - e * mass * *total;
            }
            limit(0, &by_node, &g, &mut grad);
        }
    }
    (log, grad)
}

/// The mode `(e, h)` of every row of a [`recursion`] and the slope of its log density in `e`
/// there, positive where the limit holds it: below the limit the row's density falls at least as
/// `exp(−slope·d − d²/2)`. An observed `e` is its limit, any other at most that. Given its neighbours a row is normal with one variance for both coordinates, so
/// projected Gauss-Seidel sweeps are explicit. It places the nodes only, for which 1e-3 will do.
fn chain_mode(m: usize, observed: u128, two: bool, x: &[f64]) -> Vec<[f64; 3]> {
    let (z, rest) = x.split_at(m);
    let (r, turn) = rest.split_at(m - 1);
    let turn = |i: usize| if two { turn[i].psin_cos() } else { (0.0, 1.0) };
    let precision = |i: usize| 1.0 / (1.0 - r[i] * r[i]);
    let seen = |i: usize| observed >> i & 1 == 1;
    let start = |i: usize| [if seen(i) { z[i] } else { z[i].min(0.0) }, 0.0, 0.0];
    let mut at: Vec<[f64; 3]> = (0..m).map(start).collect();
    for sweep in 0..1000 {
        let mut moved = 0.0f64;
        for k in 0..m {
            let i = if sweep % 2 == 0 { k } else { m - 1 - k };
            let (mut weight, mut sum) = (1.0, [0.0; 2]);
            if i > 0 {
                let (w, (sn, cs), [e, h, _]) = (precision(i - 1), turn(i - 1), at[i - 1]);
                weight = w;
                sum = [cs * e + sn * h, cs * h - sn * e].map(|v| w * r[i - 1] * v);
            }
            if i + 1 < m {
                let (w, (sn, cs), [e, h, _]) = (precision(i) * r[i], turn(i), at[i + 1]);
                weight += w * r[i];
                sum = [sum[0] + w * (cs * e - sn * h), sum[1] + w * (cs * h + sn * e)];
            }
            let e = if seen(i) { z[i] } else { z[i].min(sum[0] / weight) };
            let new = [e, sum[1] / weight, (sum[0] - weight * e).max(0.0)];
            moved = moved.max((new[0] - at[i][0]).abs()).max((new[1] - at[i][1]).abs());
            at[i] = new;
        }
        if moved < 1e-3 {
            break;
        }
    }
    at
}

/// Whether a node's share of the whole mass is below what the tails leave out.
fn negligible<T: PkNum>(f: T) -> bool {
    f.plain() < 1e-13
}

/// The share of a row's limit in its nodes' derivatives.
fn carry<T: PkNum>(grad: &mut T, by_node: &[T], nodes: &Nodes<T>) {
    for (&d, g) in by_node.iter().zip(&nodes.gain) {
        *grad = *grad + d * T::from_f64(g[0]);
    }
}

/// Rows that are independent given the common parts `u`: a censored one contributes `ln Φ(x)`, an
/// observed one its density, at `x = (z − frame·u)/own`.
struct Shared<'a, T> {
    z: &'a [T],
    frame: &'a [[T; 2]],
    own: T,
    observed: u128,
}

impl<T: PkNum> Shared<'_, T> {
    /// The log of the integrand at `u`, without the `2π`s; per row `each(x, its score in x)`.
    fn ln(&self, u: [T; 2], mut each: impl FnMut(T, T)) -> T {
        let half = T::from_f64(0.5);
        let start = -half * (u[0] * u[0] + u[1] * u[1]);
        self.z.iter().zip(self.frame).enumerate().fold(start, |s, (i, (&z, a))| {
            let x = (z - a[0] * u[0] - a[1] * u[1]) / self.own;
            if self.observed >> i & 1 == 1 {
                each(x, -x);
                return s - half * x * x - self.own.ln();
            }
            let l = DualT::<1, T> { v: x, g: [T::from_f64(1.0)] }.jet_unary(JetFn::LogNormCdf);
            each(x, l.g[0]);
            s + l.v
        })
    }
}

/// The integral of [`Shared`] over its nodes, and what its derivatives take: per row the means of
/// the score times `1`, `u_1`, `u_2`, and of the scores times their `x`.
struct Means<T> {
    sum: T,
    rows: Vec<[T; 3]>,
    scaled: T,
    at: Vec<[T; 2]>,
}

impl<T: PkNum> Means<T> {
    fn new(rows: usize) -> Self {
        let zero = T::from_f64(0.0);
        Means { sum: zero, rows: vec![[zero; 3]; rows], scaled: zero, at: Vec::with_capacity(rows) }
    }
    fn add(&mut self, of: &Shared<T>, u: [T; 2], shift: T, weight: T, sweep: bool) {
        self.at.clear();
        let at = &mut self.at;
        let ln = of.ln(u, |x, score| at.push([x, score]));
        let p = weight * (ln - shift).exp();
        self.sum = self.sum + p;
        if sweep {
            for (row, &[x, score]) in self.rows.iter_mut().zip(&self.at) {
                let q = p * score;
                *row = [row[0] + q, row[1] + q * u[0], row[2] + q * u[1]];
                self.scaled = self.scaled + q * x;
            }
        }
    }
    /// The derivatives of the integral's log in the limits, in the angles of `frame`, and in the
    /// correlation `r`, whose root scales the frame and `√(1 − r)` the rows' own part.
    fn finish(self, of: &Shared<T>, r: T) -> (Vec<T>, Vec<T>, T) {
        let c = T::from_f64;
        let scale = c(1.0) / (self.sum * of.own);
        let own = c(0.5) / (c(1.0) - r);
        let mut by_r = (self.scaled / self.sum + c(of.observed.count_ones() as f64)) * own;
        let (mut limits, mut angles) = (Vec::new(), Vec::new());
        for (&[one, first, second], a) in self.rows.iter().zip(of.frame) {
            limits.push(one * scale);
            angles.push((a[1] * first - a[0] * second) * scale);
            by_r = by_r - (a[0] * first + a[1] * second) * scale * c(0.5) / r;
        }
        (limits, angles, by_r)
    }
}

/// Equal correlations `r ≥ 0`: independent limits given the common part `u`,
/// `∫ φ(u) Π Φ((b_i − √r u)/√(1 − r)) du`. The log of the integrand is concave with a second
/// derivative of `−1` at most, so its top and the tail around it are found on the values.
fn common<T: PkNum>(b: &[T], r: T, sweep: bool) -> (T, Vec<T>) {
    let c = T::from_f64;
    // `√r` has no derivative at 0, where the integral is even in it: the first terms of its
    // expansion there are those of any small `r`.
    let r = if r.plain() < 1e-12 { r + c(1e-12) } else { r };
    let (load, own) = (r.sqrt(), (c(1.0) - r).sqrt());
    let frame = vec![[load, c(0.0)]; b.len()];
    let of = Shared { z: b, frame: &frame, own, observed: 0 };
    let limits: Vec<f64> = b.iter().map(|b| b.plain()).collect();
    let values = vec![[load.plain(), 0.0]; b.len()];
    let plain = Shared { z: &limits, frame: &values, own: own.plain(), observed: 0 };
    let at = |u: f64| plain.ln([u, 0.0], |_, _| {});
    let (mut low, mut high) = (-60.0, 10.0);
    for _ in 0..80 {
        let (p, q) = (low + (high - low) / 3.0, high - (high - low) / 3.0);
        if at(p) < at(q) {
            low = p;
        } else {
            high = q;
        }
    }
    let top = 0.5 * (low + high);
    let peak = at(top);
    let edge = |side: f64| {
        let (mut inside, mut outside) = (0.0, TAIL.sqrt());
        for _ in 0..30 {
            let mid = 0.5 * (inside + outside);
            if peak - at(top + side * mid) < 0.5 * TAIL {
                inside = mid;
            } else {
                outside = mid;
            }
        }
        side * outside
    };
    let scale = (own / load).plain().min(1.0);
    let shift = of.ln([c(top), c(0.0)], |_, _| {});
    let mut means = Means::new(b.len());
    for (u, w) in rule(c(top + edge(-1.0)), c(top + edge(1.0)), scale, false) {
        means.add(&of, [u, c(0.0)], shift, w, sweep);
    }
    let value = shift + means.sum.ln() - c(0.5 * (2.0 * std::f64::consts::PI).pln());
    if !sweep {
        return (value, Vec::new());
    }
    let (mut by, _, by_r) = means.finish(&of, r);
    by.push(by_r);
    (value, by)
}

/// Rows that read `cos t·Z₁ + sin t·Z₂` of two processes, each with the correlation `r ≥ 0` of
/// every pair of rows: independent rows given the two common parts `u`. The integrand is
/// log-concave with a curvature of 1 or more, so its mode is Newton's, and a trapezoidal grid in
/// the frame of the curvature there integrates it. Mode, frame and range are found on the values.
fn two_common<T: PkNum>(z: &[T], angle: &[T], r: T, observed: u128, sweep: bool) -> (T, Vec<T>) {
    type D2 = DualT<1, DualT<2, f64>>;
    let c = T::from_f64;
    let r = if r.plain() < 1e-12 { r + c(1e-12) } else { r };
    let ln_2pi = (2.0 * std::f64::consts::PI).pln();
    let own = (c(1.0) - r).sqrt();
    let frame: Vec<[T; 2]> =
        angle.iter().map(|&t| [r.sqrt() * t.cos(), r.sqrt() * t.sin()]).collect();
    // Value, gradient and Hessian on the values.
    let zv: Vec<D2> = z.iter().map(|z| D2::from_f64(z.plain())).collect();
    let fv: Vec<[D2; 2]> = frame.iter().map(|a| a.map(|a| D2::from_f64(a.plain()))).collect();
    let jet = |u: [f64; 2], d: [f64; 2]| {
        let at = |k: usize| {
            let unit = std::array::from_fn(|l| (l == k) as u8 as f64);
            D2 { v: DualT { v: u[k], g: unit }, g: [DualT { v: d[k], g: [0.0; 2] }] }
        };
        let of = Shared { z: &zv, frame: &fv, own: D2::from_f64(own.plain()), observed };
        of.ln([at(0), at(1)], |_, _| {})
    };
    let limits: Vec<f64> = z.iter().map(|z| z.plain()).collect();
    let loads: Vec<[f64; 2]> = frame.iter().map(|a| a.map(|a| a.plain())).collect();
    let plain = Shared { z: &limits, frame: &loads, own: own.plain(), observed };
    let value = |u: [f64; 2]| plain.ln(u, |_, _| {});
    let of = Shared { z, frame: &frame, own, observed };
    let mut mode = [0.0; 2];
    let mut factor = [[1.0, 0.0], [0.0, 1.0]];
    for _ in 0..60 {
        let [a, b] = [jet(mode, [1.0, 0.0]), jet(mode, [0.0, 1.0])];
        let g = a.v.g;
        // `−H = L Lᵀ`, and `L⁻ᵀ` is the frame.
        let l00 = (-a.g[0].g[0]).sqrt();
        let l10 = -b.g[0].g[0] / l00;
        let l11 = (-b.g[0].g[1] - l10 * l10).sqrt();
        factor = [[1.0 / l00, -l10 / (l00 * l11)], [0.0, 1.0 / l11]];
        let w = [g[0] / l00, (g[1] - l10 * g[0] / l00) / l11];
        let step = [factor[0][0] * w[0] + factor[0][1] * w[1], factor[1][1] * w[1]];
        let mut t = 1.0;
        while t > 1e-9 && value([0, 1].map(|k| mode[k] + t * step[k])) < a.v.v {
            t *= 0.5;
        }
        mode = [0, 1].map(|k| mode[k] + t * step[k]);
        if step[0].hypot(step[1]) < 1e-9 {
            break;
        }
    }
    let point = |v: [f64; 2]| {
        [mode[0] + factor[0][0] * v[0] + factor[0][1] * v[1], mode[1] + factor[1][1] * v[1]]
    };
    let peak = value(mode);
    // 0.7 gives the same integrals to 3e-11 (`two_common_parts_match_the_general_integral`).
    const STEP: f64 = 0.5;
    let shift = of.ln(mode.map(c), |_, _| {});
    let mut means = Means::new(z.len());
    // Along each line of the grid out from the middle, until the integrand is in its tail. It is
    // unimodal along every line, and largest on a line at the ridge of the middle ones.
    let mut line = |j: f64, from: f64| -> f64 {
        let at = |i: f64| value(point([i * STEP, j * STEP]));
        let mut top = from;
        while at(top + 1.0) > at(top) {
            top += 1.0;
        }
        while at(top - 1.0) > at(top) {
            top -= 1.0;
        }
        for side in [1.0, -1.0] {
            let mut i = if side > 0.0 { top } else { top - 1.0 };
            while peak - at(i) < 0.5 * TAIL {
                let u = point([i * STEP, j * STEP]).map(c);
                means.add(&of, u, shift, c(1.0), sweep);
                i += side;
            }
        }
        if peak - at(top) < 0.5 * TAIL {
            top
        } else {
            f64::NAN
        }
    };
    for side in [1.0, -1.0] {
        let (mut j, mut top) = (if side > 0.0 { 0.0 } else { -1.0 }, 0.0);
        while !f64::is_nan(top) {
            top = line(j, top);
            j += side;
        }
    }
    let area = STEP * STEP * factor[0][0] * factor[1][1];
    let seen = observed.count_ones() as f64;
    let value = shift + means.sum.ln() + c(area.pln() - ln_2pi - 0.5 * seen * ln_2pi);
    if !sweep {
        return (value, Vec::new());
    }
    let (mut by, angles, by_r) = means.finish(&of, r);
    by.extend(angles);
    by.push(by_r);
    (value, by)
}

/// `ln Pr` of two or three variables from their limits and correlations `(1,2), (1,3), (2,3)`,
/// with its gradient when `sweep` asks for it.
fn few<T: PkNum>(x: &[T], sweep: bool) -> (T, Vec<T>) {
    let value = T::by_gradient(&Few, x);
    (value, if sweep { Few.gradient(x, value) } else { Vec::new() })
}

/// The function of [`few`]. Its derivative in a limit is that variable's density there times the
/// probability of the others given it, and in a correlation the density of the two at their
/// limits times that of the third given them (Plackett 1954, *Biometrika* 41:351): integrals of
/// one variable less, whose derivatives go the same way.
struct Few;

impl ByGradient for Few {
    /// The integral over the first variable of the density times the probability of the others
    /// given it.
    fn value(&self, x: &[f64]) -> f64 {
        let (b, given, scale): (f64, Box<dyn Fn(f64) -> f64>, f64) = match *x {
            [b, b2, r] => {
                let s = (1.0 - r * r).sqrt();
                (b, Box::new(move |z| log_normal_cdf((b2 - r * z) / s)), s)
            }
            [b, b2, b3, r12, r13, r23] => {
                let (s2, s3) = ((1.0 - r12 * r12).sqrt(), (1.0 - r13 * r13).sqrt());
                let r = (r23 - r12 * r13) / (s2 * s3);
                let given = move |z| Few.value(&[(b2 - r12 * z) / s2, (b3 - r13 * z) / s3, r]);
                (b, Box::new(given), s2.min(s3))
            }
            _ => return f64::NAN,
        };
        let (top, high) = (b.min(0.0), b.min(TAIL.sqrt()));
        let mut sum = 0.0;
        let mut shift = None;
        for (z, w) in rule(top - TAIL.sqrt(), high, scale, true) {
            let ln = 0.5 * (top * top - z * z) + given(z);
            let shift = *shift.get_or_insert(ln);
            sum += w * (ln - shift).pexp();
        }
        let shift = shift.unwrap_or(f64::NAN);
        shift + sum.pln() - 0.5 * top * top - 0.5 * (2.0 * std::f64::consts::PI).pln()
    }

    fn gradient<T: PkNum>(&self, x: &[T], value: T) -> Vec<T> {
        let c = T::from_f64;
        let (one, half) = (c(1.0), c(0.5));
        let ln_2pi = c((2.0 * std::f64::consts::PI).pln());
        let ln_cdf = |x: T| x.jet_unary(JetFn::LogNormCdf);
        // The log density of two variables at `a` and `b` with the correlation `r`.
        let pair = |a: T, b: T, r: T| {
            let v = one - r * r;
            -half * (a * a - c(2.0) * r * a * b + b * b) / v - ln_2pi - half * v.ln()
        };
        let ln = match *x {
            [b1, b2, r] => {
                let s = (one - r * r).sqrt();
                let limit = |b: T, other: T| -half * (b * b + ln_2pi) + ln_cdf((other - r * b) / s);
                vec![limit(b1, b2), limit(b2, b1), pair(b1, b2, r)]
            }
            [b1, b2, b3, r12, r13, r23] => {
                let limit = |b: T, [b2, b3]: [T; 2], [r2, r3, r23]: [T; 3]| {
                    let (s2, s3) = ((one - r2 * r2).sqrt(), (one - r3 * r3).sqrt());
                    let given =
                        [(b2 - r2 * b) / s2, (b3 - r3 * b) / s3, (r23 - r2 * r3) / (s2 * s3)];
                    -half * (b * b + ln_2pi) + T::by_gradient(&Few, &given)
                };
                let det = one - r12 * r12 - r13 * r13 - r23 * r23 + c(2.0) * r12 * r13 * r23;
                let third = |[a, b]: [T; 2], other: T, [r, ra, rb]: [T; 3]| {
                    let v = one - r * r;
                    let mean = ((ra - r * rb) * a + (rb - r * ra) * b) / v;
                    pair(a, b, r) + ln_cdf((other - mean) / (det / v).sqrt())
                };
                vec![
                    limit(b1, [b2, b3], [r12, r13, r23]),
                    limit(b2, [b1, b3], [r12, r23, r13]),
                    limit(b3, [b1, b2], [r13, r23, r12]),
                    third([b1, b2], b3, [r12, r13, r23]),
                    third([b1, b3], b2, [r13, r12, r23]),
                    third([b2, b3], b1, [r23, r12, r13]),
                ]
            }
            _ => vec![c(f64::NAN); x.len()],
        };
        ln.into_iter().map(|ln| (ln - value).exp()).collect()
    }
}

#[cfg(test)]
#[path = "orthant_tests.rs"]
mod tests;
