//! `ln Pr(Z_1 < b_1, …, Z_m < b_m)` of a standard normal vector, for the residual correlations a
//! model can state: the joint likelihood of the M3-censored records of a correlated residual
//! given the observed ones ([`crate::sens::focei_kernel`]).
//!
//! Two or three rows of any structure: one quadrature, with every derivative in closed form
//! ([`Few`]). A Markov process: a forward recursion on a grid ([`recursion`]). Two of them: the
//! same recursion in Hermite functions ([`hermite`]), and on the grid between rows too strongly
//! correlated for those. Equal correlations: the integral over the common part (Dunnett and Sobel
//! 1955, *Biometrika* 42:258; [`common`]). The rules and their node counts are an own choice,
//! measured in the tests.
//!
//! **Derivatives.** The kernels need them along few directions, not over the rows. The family
//! `S_k(x; d_1, …, d_k) = Dᵏ ln Pr(x)[d_1, …, d_k]` is closed under differentiation along `ẋ, ḋ`:
//! `Ṡ_k = S_{k+1}(x; d, ẋ) + Σ_i S_k(x; …, ḋ_i, …)`, which is what a dual number takes
//! ([`dual`]). A plain or a recording type has `S_k` and its gradient as one host call
//! ([`taylor`]). There is no second derivative past that.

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
    /// One correlation of every pair in each of two processes ([`common`]): the angle of
    /// each row's loadings, then the correlation. `observed` as above.
    TwoCommon { observed: u128 },
    /// Three variables and their correlations `(1,2), (1,3), (2,3)`.
    Three,
}

/// The rows whose `observed` bits two `f64` hold exactly.
pub(crate) const MOST_ROWS: usize = 104;

/// The most directions `S_k` is written for: those of a Hessian.
const DIRECTIONS: usize = 2;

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
        _ => Of { structure, m: b.len(), k: 0 }.plain(&[b, r].concat(), true),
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

/// `S_k` on a plain or a recording type, with its first derivatives. `NaN` past the highest order,
/// as a jet function's, and `NaN` in a second derivative: the covariance step differences the
/// gradient where censored rows share a probability.
pub(crate) fn taylor<T: PkNum>(structure: Structure, m: usize, x: &[T], along: &[Vec<T>]) -> T {
    let k = along.len();
    if k > DIRECTIONS {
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
    let head = [k as f64, code as f64, m as f64, word(0), word(52)].map(T::from_f64);
    // A gate is open where it equals `at[0]`: the first at a derivative of any order, which a
    // plain number has not, the second at a higher one.
    let (open, shut) = (at[0], at[0] + T::from_f64(1.0));
    let plain = d.iter().all(|d| d.is_constant());
    let gate = |order: u8, open: T| if plain { shut } else { T::order_gate(order, shut, open) };
    let second = if T::RECORDS_BRANCHES || T::JET_ORDER > 1 { open } else { shut };
    let gates = [gate(1, open), gate(2, second)];
    let args: Vec<T> = head.into_iter().chain(gates).chain(at.iter().copied()).collect();
    let out = T::host(HostFn::LnOrthant, &args);
    if plain {
        return out[0];
    }
    let sum = out[2..].iter().zip(&d).fold(out[0], |s, (&by, &d)| s + by * d);
    sum + out[1] * d[0] * d[0]
}

/// [`HostFn::LnOrthant`]: `S_k`, a `NaN` where [`taylor`]'s second gate is open, and the
/// derivatives in all arguments where its first is; zeros elsewhere.
pub(crate) fn ln_orthant_tensor(args: &[f64]) -> Vec<f64> {
    let [k, code, m] = [0, 1, 2].map(|i| args[i] as usize);
    let observed = args[3] as u128 | (args[4] as u128) << 52;
    let structure = match code {
        2 => Structure::Common,
        3 => Structure::Three,
        4 => Structure::TwoCommon { observed },
        two => Structure::Recursion { observed, two: two == 1 },
    };
    let y = &args[7..];
    let (value, by) = Of { structure, m, k }.plain(y, args[5] == y[0]);
    let mut out = vec![value, if args[6] == y[0] { f64::NAN } else { 0.0 }];
    out.extend(by);
    out.resize(2 + y.len(), 0.0);
    out
}

/// `args` of [`ln_orthant_tensor`] with both gates shut.
pub(crate) fn value_only(args: &mut [f64]) {
    (args[5], args[6]) = (args[7] + 1.0, args[7] + 1.0);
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
    /// [`Self::mixed`] on plain numbers, `NaN` where a probability is too small for its log.
    fn plain(&self, y: &[f64], sweep: bool) -> (f64, Vec<f64>) {
        let finite = |v: f64| if v.is_finite() { v } else { f64::NAN };
        let (value, by) = self.mixed(y, sweep);
        (finite(value), by.into_iter().map(finite).collect())
    }

    /// `(S_k, ∂S_k)`, the derivatives only when `sweep` asks for them.
    fn mixed<T: PkNum>(&self, y: &[T], sweep: bool) -> (T, Vec<T>) {
        let parts: Vec<&[T]> = y.chunks(y.len() / (self.k + 1)).collect();
        match self.k {
            0 => self.mixed0(y, &[], sweep),
            1 => self.mixed1(parts[0], &parts[1..], sweep),
            _ => self.mixed2(parts[0], &parts[1..], sweep),
        }
    }

    mixed!(mixed2, mixed1);
    mixed!(mixed1, mixed0);

    fn mixed0<T: PkNum>(&self, x: &[T], _: &[&[T]], sweep: bool) -> (T, Vec<T>) {
        match self.structure {
            Structure::Recursion { observed: 0, two: false } if self.m == 2 => few(x, sweep),
            Structure::Recursion { observed, two: true } => {
                two_processes(self.m, observed, x, sweep)
            }
            Structure::Recursion { observed, .. } => recursion(self.m, observed, false, x, sweep),
            Structure::Common => common(&x[..self.m], None, x[self.m], 0, sweep),
            Structure::TwoCommon { observed } => {
                let (z, r) = x.split_at(self.m);
                common(z, Some(&r[..self.m]), r[self.m], observed, sweep)
            }
            Structure::Three => few(x, sweep),
        }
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

/// Where a node of a [`recursion`] leads in the next row: the nodes `e` it reaches, each with the
/// density there times the node's weight and its deviation `u`; the range `near` of second
/// coordinates, and the same along it.
struct Step<T> {
    along: Vec<(usize, [T; 2])>,
    near: std::ops::Range<usize>,
    beside: Vec<[T; 2]>,
}

/// `exp(shift − ½(x + k·d)²)` with `x + k·d`, `k < n`, from the one nearest its peak outward: three
/// exponentials for a row of a transition on evenly spaced nodes.
fn ladder<T: PkNum>(x: T, d: T, n: usize, shift: f64, out: &mut Vec<[T; 2]>) {
    let c = T::from_f64;
    let half = c(0.5);
    if n == 0 {
        return;
    }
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
    let slopes: Vec<[f64; 2]> = (0..m)
        .map(|i| {
            if i + 1 == m {
                return [0.0; 2];
            }
            let ([e, h, _], [cs, sn]) = (top[i], turned[i].map(|t| t.plain()));
            let (r, s) = (r[i].plain(), spread[i].plain());
            let to = [cs * e + sn * h, cs * h - sn * e];
            let u = [0, 1].map(|l| r * (top[i + 1][l] - r * to[l]) / (s * s));
            [cs * u[0] - sn * u[1], cs * u[1] + sn * u[0]]
        })
        .collect();
    let tangent: Vec<Vec<f64>> = (0..m)
        .map(|i| {
            let nodes = grid[i].at.iter().flat_map(|e| across.iter().map(move |h| (e[0], h)));
            let at = |(e, h): (T, &f64)| {
                let t = (slopes[i][0] * (e.plain() - top[i][0]) + slopes[i][1] * h).pexp();
                // So far from the mode that the node has no share.
                if t.is_finite() {
                    t
                } else {
                    0.0
                }
            };
            nodes.map(at).collect()
        })
        .collect();
    // A node of row `i` at `(e, h)` leads to a normal density of the step's deviation, which the
    // next row's tangent moves to another centre. Of the next row's nodes those within
    // `√TAIL` deviations of it are kept; or as far beyond the nearest, where none is.
    let ends: Vec<[f64; 2]> = (grid.iter())
        .map(|g| {
            let e = g.at.iter().map(|e| e[0].plain());
            [e.clone().fold(f64::INFINITY, f64::min), e.fold(f64::NEG_INFINITY, f64::max)]
        })
        .collect();
    // The means of `(e, h)` after a step.
    let mean = |i: usize, e: T, h: f64| {
        let ([cs, sn], h) = (turned[i], c(h));
        [r[i] * (cs * e + sn * h), r[i] * (cs * h - sn * e)]
    };
    let step = |i: usize, e: T, h: f64| -> Step<T> {
        let sd = spread[i];
        let width = sd.plain();
        let to = mean(i, e, h);
        let centre = [0, 1].map(|l| to[l].plain() + width * width * slopes[i + 1][l]);
        let reach = |c: f64, [low, high]: [f64; 2]| {
            let beyond = (low - c).max(c - high).max(0.0);
            (beyond * beyond + TAIL * width * width).sqrt()
        };
        let far = reach(centre[0], ends[i + 1]);
        let along = (grid[i + 1].at.iter().enumerate())
            .filter(|(_, e)| (e[0].plain() - centre[0]).abs() <= far)
            .map(|(k, &[y, w])| {
                let u = (y - to[0]) / sd;
                (k, [(c(base[i][0]) - half * u * u).exp() * w, u])
            })
            .collect();
        if !two {
            return Step { along, near: 0..1, beside: vec![[one, zero]] };
        }
        let low = top[i + 1][1] + across[0];
        let far = reach(centre[1], [low, low + h_step * (n_h - 1) as f64]);
        let from = ((centre[1] - far - low) / h_step).ceil().max(0.0) as usize;
        let end = (((centre[1] + far - low) / h_step).floor() + 1.0).max(0.0) as usize;
        let near = from.min(n_h)..end.clamp(from.min(n_h), n_h);
        let mut beside = Vec::with_capacity(near.len());
        let first = (c(low + h_step * near.start as f64) - to[1]) / sd;
        ladder(first, c(h_step) / sd, near.len(), base[i][1], &mut beside);
        beside.iter_mut().for_each(|b| b[0] = b[0] * c(h_step));
        Step { along, near, beside }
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
                for (b, &f) in f.iter().enumerate().filter(|(_, &f)| !negligible(f)) {
                    let f = f / c(tangent[b]);
                    let s = step(i, e, top[i][1] + across[b]);
                    for &(k, [p, _]) in &s.along {
                        let fp = f * p;
                        let row = &mut next[k * n_h..(k + 1) * n_h][s.near.clone()];
                        row.iter_mut().zip(&s.beside).for_each(|(o, q)| *o = *o + fp * q[0]);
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
            for (b, h) in across.iter().map(|h| top[i][1] + h).enumerate() {
                if negligible(f[a * n_h + b]) {
                    continue;
                }
                let s = step(i, e, h);
                let k = k / c(tangent[i][a * n_h + b]);
                let weight = f[a * n_h + b] * k;
                // Sums over the new nodes of `g·p·q`, and with `u₁`, `u₂`, `u₁² + u₂²`.
                let mut sums = [zero; 4];
                for &(next, [p, u]) in &s.along {
                    let row = &by_mass[next * n_h..(next + 1) * n_h][s.near.clone()];
                    let mut t = [zero; 3];
                    for (&g, &[q, v]) in row.iter().zip(&s.beside) {
                        let gq = g * q;
                        t = [t[0] + gq, t[1] + gq * v, t[2] + gq * v * v];
                    }
                    let [t0, t1, t2] = t.map(|t| t * p);
                    let u0 = u * t0;
                    sums = [sums[0] + t0, sums[1] + u0, sums[2] + t1, sums[3] + u * u0 + t2];
                    by_next[next] = by_next[next] - weight * u0 / spread[i];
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

/// [`recursion`] over two processes: in Hermite functions where every step allows it.
fn two_processes<T: PkNum>(m: usize, observed: u128, x: &[T], sweep: bool) -> (T, Vec<T>) {
    let rows = condition(m, observed, x);
    let degrees: Vec<usize> =
        rows.links.iter().map(|l| degree(&l.map(|l| l.map(|l| l.plain())))).collect();
    if rows.zeta.is_empty() || degrees.iter().any(|&n| n > MOST_DEGREE) {
        return recursion(m, observed, true, x, sweep);
    }
    let (log, by_zeta, by_link) = hermite(&rows, &degrees, sweep);
    let mut grad = Vec::with_capacity(x.len());
    for start in (0..if sweep { x.len() } else { 0 }).step_by(LANES) {
        let rows = condition(m, observed, &seeds(x, start));
        for l in 0..LANES.min(x.len() - start) {
            let limits = rows.zeta.iter().zip(&by_zeta).map(|(z, &by)| z.g[l] * by);
            let links = rows.links.iter().flatten().flatten();
            let links = links.zip(by_link.iter().flatten().flatten()).map(|(c, &by)| c.g[l] * by);
            grad.push(limits.chain(links).fold(rows.observed.g[l], |s, by| s + by));
        }
    }
    (rows.observed + log, grad)
}

/// What [`condition`] leaves of a chain of two processes: the log density of its observed rows,
/// and for the others, given those, the limits `zeta` of their standardised first coordinates and
/// the correlations `C_ab = Cor(u'_a, u_b)` of each pair `u'` with the one before it.
struct Censored<T> {
    observed: T,
    zeta: Vec<T>,
    links: Vec<[[T; 2]; 2]>,
}

/// The rows of a [`recursion`] over two processes that are not `observed`, given those that are.
/// A row's pair `(e, h)` is standard normal, and `Cov((e, h)_j, (e, h)_i)`, `i < j`, is the
/// product of the correlations between them times the rotation by the sum of the turns.
fn condition<T: PkNum>(m: usize, observed: u128, x: &[T]) -> Censored<T> {
    let c = T::from_f64;
    let (zero, one, half) = (c(0.0), c(1.0), c(0.5));
    let (z, rest) = x.split_at(m);
    let (r, turn) = rest.split_at(m - 1);
    // `[[ee, eh], [he, hh]]` of the later row `j` with row `i`.
    let mut cov = vec![[[zero; 2]; 2]; m * m];
    for i in 0..m {
        let (mut damp, mut angle) = (one, zero);
        for j in i..m {
            if j > i {
                (damp, angle) = (damp * r[j - 1], angle + turn[j - 1]);
            }
            let (cs, sn) = (damp * angle.cos(), damp * angle.sin());
            cov[j * m + i] = [[cs, sn], [zero - sn, cs]];
            cov[i * m + j] = [[cs, zero - sn], [sn, cs]];
        }
    }
    let seen = |i: &usize| observed >> *i & 1 == 1;
    let (given, rows): (Vec<usize>, Vec<usize>) = (0..m).partition(seen);
    let mut low: Vec<Vec<T>> = Vec::with_capacity(given.len());
    let mut log = zero;
    for &i in &given {
        let mut row = solve_low(&low, |b| cov[i * m + given[b]][0][0]);
        let v = row.iter().fold(one, |s, &l| s - l * l);
        row.push(v.sqrt());
        log = log - half * (v * c(2.0 * std::f64::consts::PI)).ln();
        low.push(row);
    }
    let y = solve_low(&low, |b| z[given[b]]);
    log = log - half * y.iter().fold(zero, |s, &y| s + y * y);
    let dot = |a: &[T], b: &[T]| a.iter().zip(b).fold(zero, |s, (&a, &b)| s + a * b);
    let on: Vec<[Vec<T>; 2]> = (rows.iter())
        .map(|&i| [0, 1].map(|p| solve_low(&low, |b| cov[i * m + given[b]][p][0])))
        .collect();
    let left = |a: usize, b: usize| {
        let prior = cov[rows[a] * m + rows[b]];
        [0, 1].map(|p| [0, 1].map(|q| prior[p][q] - dot(&on[a][p], &on[b][q])))
    };
    // The factor of a row's own covariance, first coordinate first.
    let factor: Vec<[T; 3]> = (0..rows.len())
        .map(|a| {
            let v = left(a, a);
            let first = v[0][0].sqrt();
            let cross = v[1][0] / first;
            [first, cross, (v[1][1] - cross * cross).sqrt()]
        })
        .collect();
    let zeta = (0..rows.len()).map(|a| (z[rows[a]] - dot(&on[a][0], &y)) / factor[a][0]).collect();
    let links = (1..rows.len())
        .map(|a| {
            let (v, [p, q, s], [f, g, h]) = (left(a, a - 1), factor[a], factor[a - 1]);
            let first = [v[0][0] / p, v[0][1] / p];
            let second = [(v[1][0] - q * first[0]) / s, (v[1][1] - q * first[1]) / s];
            [first, second].map(|[a, b]| [a / f, (b - a / f * g) / h])
        })
        .collect();
    Censored { observed: log, zeta, links }
}

/// `L⁻¹v` for the rows of a lower triangular `L`.
fn solve_low<T: PkNum>(low: &[Vec<T>], v: impl Fn(usize) -> T) -> Vec<T> {
    let mut x: Vec<T> = Vec::with_capacity(low.len() + 1);
    for (i, row) in low.iter().enumerate() {
        let s = x.iter().zip(row).fold(v(i), |s, (&x, &l)| s - l * x);
        x.push(s / row[i]);
    }
    x
}

/// The relative size of the terms a [`hermite`] step leaves out.
const LEFT_OUT: f64 = 1e-8;

/// The degree up to which a step with the correlations `link` keeps Hermite functions: it damps
/// degree `g` by `σᵍ`, `σ` its largest singular value.
fn degree(link: &[[f64; 2]; 2]) -> usize {
    let [[a, b], [c, d]] = *link;
    let (s, t) = (a * a + b * b + c * c + d * d, a * d - b * c);
    let sigma = (0.5 * (s + (s * s - 4.0 * t * t).max(0.0).sqrt())).sqrt();
    let n = (LEFT_OUT.pln() / sigma.pln()).ceil();
    // A correlation of 1 has no finite degree.
    if (0.0..1e6).contains(&n) {
        n as usize
    } else {
        usize::MAX
    }
}

/// The highest degree of [`hermite`]. A step that leaves out more than [`LEFT_OUT`] there goes to
/// the grid of [`recursion`], whose error does not grow with the correlation.
const MOST_DEGREE: usize = 64;

/// The coefficients of a function of a pair in products `ψ_j ψ_k` of normalised Hermite
/// polynomials up to a total degree, `j` along a row.
#[derive(Clone)]
struct Terms<T> {
    degree: usize,
    c: Vec<T>,
}

impl<T: PkNum> Terms<T> {
    fn zero(degree: usize) -> Self {
        Terms { degree, c: vec![T::from_f64(0.0); (degree + 1) * (degree + 1)] }
    }
    fn row(&self, k: usize) -> &[T] {
        let from = k * (self.degree + 1);
        &self.c[from..from + self.degree + 1 - k]
    }
    fn at(&self, j: usize, k: usize) -> T {
        self.c[k * (self.degree + 1) + j]
    }
    fn at_mut(&mut self, j: usize, k: usize) -> &mut T {
        &mut self.c[k * (self.degree + 1) + j]
    }
    fn dot(&self, other: &Self) -> T {
        let rows = 0..=self.degree.min(other.degree);
        rows.flat_map(|k| self.row(k).iter().zip(other.row(k)))
            .fold(T::from_f64(0.0), |s, (&a, &b)| s + a * b)
    }
    /// The derivative in coordinate `p`, plus `shift` times the function.
    fn lowered(&self, p: usize, shift: T, root: &[f64]) -> Self {
        let mut out = Terms::zero(self.degree);
        for k in 0..=self.degree {
            for j in 0..=self.degree - k {
                let mut v = shift * self.at(j, k);
                if j + k < self.degree {
                    let (up, by) = if p == 0 { ((j + 1, k), j + 1) } else { ((j, k + 1), k + 1) };
                    v = v + self.at(up.0, up.1) * T::from_f64(root[by]);
                }
                *out.at_mut(j, k) = v;
            }
        }
        out
    }
}

/// A row's limit on the first coordinate: row `j` of the matrix has the integrals of `ψ_j ψ_l`.
struct Limit<T>(Vec<Vec<T>>);

fn hermite_at<T: PkNum>(x: T, degree: usize, root: &[f64]) -> Vec<T> {
    let mut psi = Vec::with_capacity(degree + 1);
    psi.push(T::from_f64(1.0));
    for j in 1..=degree {
        let two = if j > 1 { psi[j - 2] * T::from_f64(root[j - 1]) } else { T::from_f64(0.0) };
        psi.push((x * psi[j - 1] - two) * T::from_f64(1.0 / root[j]));
    }
    psi
}

impl<T: PkNum> Limit<T> {
    /// `M_jl = ∫ ψ_j ψ_l φ(δ) e^{slope·δ} dδ` over `δ < end`, for degrees up to `n` and `l`.
    fn new(end: T, slope: T, (n, l): (usize, usize), root: &[f64]) -> Self {
        let c = T::from_f64;
        let most = n.max(l);
        // `ψ_n √φ` has decayed beyond `2√n` and a few units.
        let far = 2.0 * (most as f64).sqrt() + 5.0;
        let high = if end.plain() < far { end } else { c(far) };
        let mut out = vec![vec![c(0.0); most + 1]; most + 1];
        let length = (high.plain() + far).min(40.0 / slope.plain().max(1e-9));
        // A product of two `ψ_n √φ` has wave numbers up to `far`, of which a Gauss rule needs
        // `far·length/4` nodes; the weight takes a few more.
        let nodes = legendre((12.0 + 0.25 * far * length).ceil() as usize);
        let norm = length / (2.0 * std::f64::consts::PI).sqrt();
        for &[t, w] in nodes.iter() {
            let x = high - c(length * t);
            let w = (slope * x - c(0.5) * x * x).exp() * c(w * norm);
            let psi = hermite_at(x, most, root);
            for (j, row) in out.iter_mut().enumerate() {
                let w = w * psi[j];
                row[j..].iter_mut().zip(&psi[j..]).for_each(|(o, &p)| *o = *o + w * p);
            }
        }
        for j in 1..=most {
            let (above, below) = out.split_at_mut(j);
            below[0][..j].iter_mut().zip(above).for_each(|(o, row)| *o = row[j]);
        }
        Limit(out)
    }
    fn apply(&self, f: &Terms<T>, degree: usize) -> Terms<T> {
        let mut out = Terms::zero(degree);
        for k in 0..=degree.min(f.degree) {
            let from = k * (degree + 1);
            let to = &mut out.c[from..from + degree + 1 - k];
            for (&f, row) in f.row(k).iter().zip(&self.0) {
                to.iter_mut().zip(row).for_each(|(o, &m)| *o = *o + f * m);
            }
        }
        out
    }
}

/// A step from one pair to the next, by total degree `g`: the image of `ψ_j ψ_{g−j}` is row `j`.
struct Link<T>(Vec<Vec<T>>);

impl<T: PkNum> Link<T> {
    /// `E[f(u) | u']` for `u = Cᵀu' + noise` (Mehler 1866): raising the degree of `f` in `u_b`
    /// raises that of its image in `Σ_a C_ab u'_a`.
    fn new(link: &[[T; 2]; 2], degree: usize, root: &[f64]) -> Self {
        let c = T::from_f64;
        let mut by_degree = vec![vec![c(1.0)]];
        for g in 1..=degree {
            let old = &by_degree[g - 1];
            let mut new = Vec::with_capacity((g + 1) * (g + 1));
            for j in 0..=g {
                // Along the coordinate with the higher degree, whose root divides.
                let (b, from) = if 2 * j >= g { (0, j - 1) } else { (1, j) };
                let by = 1.0 / root[if b == 0 { j } else { g - j }];
                let (first, second) = (link[0][b], link[1][b]);
                let old = &old[from * g..(from + 1) * g];
                for l in 0..=g {
                    let up = if l > 0 { first * old[l - 1] * c(root[l] * by) } else { c(0.0) };
                    let side = if l < g { second * old[l] * c(root[g - l] * by) } else { c(0.0) };
                    new.push(up + side);
                }
            }
            by_degree.push(new);
        }
        Link(by_degree)
    }
    fn apply(&self, f: &Terms<T>, back: bool) -> Terms<T> {
        let mut out = Terms::zero(f.degree);
        for (g, step) in self.0.iter().enumerate().take(f.degree + 1) {
            let of: Vec<T> = (0..=g).map(|j| f.at(j, g - j)).collect();
            let mut to = vec![T::from_f64(0.0); g + 1];
            for (j, image) in step.chunks_exact(g + 1).enumerate() {
                match back {
                    true => to[j] = image.iter().zip(&of).fold(to[j], |s, (&i, &f)| s + i * f),
                    false => to.iter_mut().zip(image).for_each(|(o, &i)| *o = *o + i * of[j]),
                }
            }
            to.into_iter().enumerate().for_each(|(j, v)| *out.at_mut(j, g - j) = v);
        }
        out
    }
}

/// `ln Pr` of the rows of [`Censored`] by a forward recursion in Hermite functions, with its
/// derivatives in the limits and in the links by the backward one when `sweep` asks for them.
///
/// Every density is taken relative to a normal one about the mode `u*` of the rows under their
/// limits. The parts linear in the distance from it cancel, for the mode is stationary, but for
/// the slope at a limit that holds it, so nothing is large beside an outlying observed row or a
/// deep limit. `u*` is solved for in `T`, which keeps that so in the derivatives.
fn hermite<T: PkNum>(
    rows: &Censored<T>, degrees: &[usize], sweep: bool,
) -> (T, Vec<T>, Vec<[[T; 2]; 2]>) {
    let c = T::from_f64;
    let (zero, one, half) = (c(0.0), c(1.0), c(0.5));
    let m = rows.zeta.len();
    let mode = PairMode::new(rows);
    let most = degrees.iter().copied().max().unwrap_or(0);
    let root: Vec<f64> = (0..=most + 1).map(|k| (k as f64).sqrt()).collect();
    let around = |i: usize| (if i > 0 { degrees[i - 1] } else { 0 }, *degrees.get(i).unwrap_or(&0));
    let end = |i: usize| rows.zeta[i] - mode.at[i][0];
    let limits: Vec<Limit<T>> =
        (0..m).map(|i| Limit::new(end(i), mode.slope[i], around(i), &root)).collect();
    let steps: Vec<Link<T>> =
        rows.links.iter().zip(degrees).map(|(l, &n)| Link::new(l, n, &root)).collect();
    let mut log = zero - half * mode.square;
    let mut before = vec![Terms { degree: 0, c: vec![one] }];
    let mut after: Vec<Terms<T>> = Vec::with_capacity(m);
    for i in 0..m {
        let mut f = limits[i].apply(&before[i], around(i).1);
        let mass = f.c[0];
        log = log + mass.ln();
        f.c.iter_mut().for_each(|c| *c = *c / mass);
        if i + 1 < m {
            before.push(steps[i].apply(&f, false));
        }
        after.push(f);
    }
    if !sweep {
        return (log, Vec::new(), Vec::new());
    }
    let (mut by_zeta, mut by_link) = (vec![zero; m], vec![[[zero; 2]; 2]; m - 1]);
    let mut later = Terms { degree: 0, c: vec![one] };
    for i in (0..m).rev() {
        let mut now = limits[i].apply(&later, around(i).0);
        let all = now.dot(&before[i]);
        now.c.iter_mut().for_each(|c| *c = *c / all);
        // The density at the limit.
        let x = end(i);
        let psi = hermite_at(x, before[i].degree.max(later.degree), &root);
        let along =
            |f: &Terms<T>, k: usize| f.row(k).iter().zip(&psi).fold(zero, |s, (&f, &p)| s + f * p);
        let both = (0..=before[i].degree.min(later.degree))
            .fold(zero, |s, k| s + along(&before[i], k) * along(&later, k));
        let phi = (mode.slope[i] * x - half * x * x).exp() * c((0.5 / std::f64::consts::PI).sqrt());
        by_zeta[i] = phi * both / all;
        if i > 0 {
            // Price (1958): the expectation of the product of the derivatives of the two sides.
            let (link, pull) = (&rows.links[i - 1], mode.pull[i - 1]);
            for b in 0..2 {
                let shift = mode.at[i - 1][b] - link[0][b] * pull[0] - link[1][b] * pull[1];
                let image = steps[i - 1].apply(&after[i - 1].lowered(b, shift, &root), false);
                for a in 0..2 {
                    by_link[i - 1][a][b] = now.lowered(a, pull[a], &root).dot(&image);
                }
            }
            later = steps[i - 1].apply(&now, true);
        }
    }
    (log, by_zeta, by_link)
}

/// The mode of the pairs of [`Censored`] under their limits.
struct PairMode<T> {
    at: Vec<[T; 2]>,
    /// The slope of the log density in the first coordinate where the limit holds it, else zero.
    slope: Vec<T>,
    /// `Σ⁻¹(u' − Cu)` of each step, `Σ = I − CCᵀ`.
    pull: Vec<[T; 2]>,
    /// `−2 ln` of the density there, but for its constant.
    square: T,
}

impl<T: PkNum> PairMode<T> {
    fn new(rows: &Censored<T>) -> Self {
        let c = T::from_f64;
        let zero = c(0.0);
        let m = rows.zeta.len();
        let inverse: Vec<[T; 3]> = (rows.links.iter())
            .map(|[a, b]| {
                let one = c(1.0);
                let (p, q, r) = (
                    one - a[0] * a[0] - a[1] * a[1],
                    zero - a[0] * b[0] - a[1] * b[1],
                    one - b[0] * b[0] - b[1] * b[1],
                );
                let det = p * r - q * q;
                [r / det, zero - q / det, p / det]
            })
            .collect();
        let pull = |at: &[[T; 2]]| -> Vec<[T; 2]> {
            let one = |i: usize| {
                let (l, [p, q, r], u) = (&rows.links[i], inverse[i], at[i]);
                let d = [0, 1].map(|a| at[i + 1][a] - l[a][0] * u[0] - l[a][1] * u[1]);
                [p * d[0] + q * d[1], q * d[0] + r * d[1]]
            };
            (0..m - 1).map(one).collect()
        };
        // Half the gradient of the square.
        let gradient = |at: &[[T; 2]]| -> Vec<[T; 2]> {
            let w = pull(at);
            let mut g = vec![[zero; 2]; m];
            g[0] = at[0];
            for (i, w) in w.iter().enumerate() {
                let l = &rows.links[i];
                for b in 0..2 {
                    g[i][b] = g[i][b] - l[0][b] * w[0] - l[1][b] * w[1];
                    g[i + 1][b] = g[i + 1][b] + w[b];
                }
            }
            g
        };
        // The precision matrix on the values, from the gradient at the unit vectors.
        let n = 2 * m;
        let mut precision = nalgebra::DMatrix::<f64>::zeros(n, n);
        for k in 0..n {
            let unit = |i: usize| [0, 1].map(|p| c((2 * i + p == k) as u8 as f64));
            let g = gradient(&(0..m).map(unit).collect::<Vec<_>>());
            (0..n).for_each(|l| precision[(l, k)] = g[l / 2][l % 2].plain());
        }
        let limits: Vec<f64> = rows.zeta.iter().flat_map(|z| [z.plain(), f64::INFINITY]).collect();
        let (held, inverse) = held_mode(&precision, &limits, &vec![false; n]);
        let start = |i: usize| [if held[2 * i] { rows.zeta[i] } else { zero }, zero];
        let mut at: Vec<[T; 2]> = (0..m).map(start).collect();
        // Exact on the values at once, and one order of derivatives more each time.
        for _ in 0..=T::JET_ORDER + 1 {
            let g = gradient(&at);
            for k in (0..n).filter(|&k| !held[k]) {
                let step = (0..n).fold(zero, |s, l| s + g[l / 2][l % 2] * c(inverse[(k, l)]));
                at[k / 2][k % 2] = at[k / 2][k % 2] - step;
            }
        }
        let g = gradient(&at);
        let slope = (0..m).map(|i| if held[2 * i] { zero - g[i][0] } else { zero }).collect();
        let square = (g.iter().zip(&at)).fold(zero, |s, (g, u)| s + g[0] * u[0] + g[1] * u[1]);
        PairMode { pull: pull(&at), at, slope, square }
    }
}

/// Which coordinates of a normal density with the `precision` are at their limits at its mode under
/// `z ≤ limits`, where a `fixed` one always is, and the inverse of the others' block, zero in the
/// held rows and columns; `NaN` where the search does not end.
///
/// Block principal pivoting: every coordinate on the wrong side changes sides at once, and the
/// last one alone while that does not lower their number, which ends on every positive definite
/// matrix (Júdice and Pires 1994, *Comput. Oper. Res.* 21:587).
fn held_mode(
    precision: &nalgebra::DMatrix<f64>, limits: &[f64], fixed: &[bool],
) -> (Vec<bool>, nalgebra::DMatrix<f64>) {
    let n = limits.len();
    let mut held: Vec<bool> = (0..n).map(|k| fixed[k] || limits[k] < 0.0).collect();
    let (mut fewest, mut patience) = (n + 1, 3);
    for _ in 0..20 * n + 100 {
        let block = |k: usize, l: usize| {
            if held[k] || held[l] {
                (k == l) as u8 as f64
            } else {
                precision[(k, l)]
            }
        };
        let Some(mut inverse) = nalgebra::DMatrix::from_fn(n, n, block).try_inverse() else {
            break;
        };
        (0..n).filter(|&k| held[k]).for_each(|k| inverse[(k, k)] = 0.0);
        let at_limit = |k: usize| if held[k] { limits[k] } else { 0.0 };
        let mut z = nalgebra::DVector::from_fn(n, |k, _| at_limit(k));
        z -= &inverse * (precision * &z);
        let slope = precision * &z;
        if slope.iter().any(|s| s.is_nan()) {
            break;
        }
        let wrong =
            |&k: &usize| !fixed[k] && if held[k] { slope[k] > 0.0 } else { z[k] > limits[k] };
        let wrong: Vec<usize> = (0..n).filter(wrong).collect();
        let Some(&last) = wrong.last() else {
            return (held, inverse);
        };
        if wrong.len() < fewest {
            (fewest, patience) = (wrong.len(), 3);
        } else {
            patience = usize::saturating_sub(patience, 1);
        }
        let change = if patience > 0 { &wrong[..] } else { &[last] };
        change.iter().for_each(|&k| held[k] = !held[k]);
    }
    (held, nalgebra::DMatrix::from_element(n, n, f64::NAN))
}

/// The mode `(e, h)` of every row of a [`recursion`] and the slope of its log density in `e`
/// there, positive where the limit holds it: below the limit the row's density falls at least as
/// `exp(−slope·d − d²/2)`. An observed `e` is its limit.
fn chain_mode(m: usize, observed: u128, two: bool, x: &[f64]) -> Vec<[f64; 3]> {
    let (z, rest) = x.split_at(m);
    let (r, turn) = rest.split_at(m - 1);
    let n = 2 * m;
    let mut precision = nalgebra::DMatrix::<f64>::zeros(n, n);
    (precision[(0, 0)], precision[(1, 1)]) = (1.0, 1.0);
    for i in 0..m - 1 {
        let (sn, cs) = if two { turn[i].psin_cos() } else { (0.0, 1.0) };
        let w = 1.0 / (1.0 - r[i] * r[i]);
        let step = [[r[i] * cs, r[i] * sn], [-r[i] * sn, r[i] * cs]];
        for p in 0..2 {
            precision[(2 * i + p, 2 * i + p)] += w * r[i] * r[i];
            precision[(2 * i + 2 + p, 2 * i + 2 + p)] += w;
            for q in 0..2 {
                precision[(2 * i + 2 + p, 2 * i + q)] = -w * step[p][q];
                precision[(2 * i + q, 2 * i + 2 + p)] = -w * step[p][q];
            }
        }
    }
    let limits: Vec<f64> = z.iter().flat_map(|&z| [z, f64::INFINITY]).collect();
    let fixed: Vec<bool> = (0..n).map(|k| k % 2 == 0 && observed >> (k / 2) & 1 == 1).collect();
    let (held, inverse) = held_mode(&precision, &limits, &fixed);
    let mut at = nalgebra::DVector::from_fn(n, |k, _| if held[k] { limits[k] } else { 0.0 });
    at -= &inverse * (&precision * &at);
    let slope = &precision * &at;
    (0..m).map(|i| [at[2 * i], at[2 * i + 1], (-slope[2 * i]).max(0.0)]).collect()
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
/// observed one its density, at `x = (z − frame·u)/own`. Everything is taken from a `centre`: at a
/// limit of many deviations the logs themselves have no digits left for their differences.
struct Shared<T> {
    centre: [f64; 2],
    /// Per row `x` at the centre, its `[ln Φ, h, a]` ([`PkNum::ln_cdf`]), and `frame/own`.
    rows: Vec<(T, [T; 3], [T; 2])>,
    observed: u128,
}

impl<T: PkNum> Shared<T> {
    fn new(z: &[T], frame: &[[T; 2]], own: T, observed: u128, centre: [f64; 2]) -> Self {
        let c = T::from_f64;
        let row = |(&z, a): (&T, &[T; 2])| {
            let x = (z - a[0] * c(centre[0]) - a[1] * c(centre[1])) / own;
            (x, x.ln_cdf(), a.map(|a| a / own))
        };
        Shared { centre, rows: z.iter().zip(frame).map(row).collect(), observed }
    }
    fn seen(&self, i: usize) -> bool {
        self.observed >> i & 1 == 1
    }
    /// The log of the integrand at the centre, without the `2π`s and the observed rows' `ln own`.
    fn at_centre(&self) -> T {
        let [u, v] = self.centre;
        let half = T::from_f64(0.5);
        self.rows.iter().enumerate().fold(T::from_f64(-0.5 * (u * u + v * v)), |s, (i, r)| {
            s + if self.seen(i) { T::from_f64(0.0) - half * r.0 * r.0 } else { r.1[0] }
        })
    }
    /// The gradient and the negative Hessian `[00, 10, 11]` in `u` of the log at the centre.
    fn slopes(&self) -> ([f64; 2], [f64; 3]) {
        let (mut g, mut h) = (self.centre.map(|u| -u), [1.0, 0.0, 1.0]);
        for (i, (x, [_, score, a], s)) in self.rows.iter().enumerate() {
            let s = s.map(|s| s.plain());
            let (score, w) = match self.seen(i) {
                true => (-x.plain(), 1.0),
                false => (score.plain(), score.plain() * a.plain()),
            };
            g = [g[0] - score * s[0], g[1] - score * s[1]];
            h = [h[0] + w * s[0] * s[0], h[1] + w * s[0] * s[1], h[2] + w * s[1] * s[1]];
        }
        (g, h)
    }
    /// The log of the integrand at `centre + by`, less that at the centre; per row
    /// `each(x, its score in x)`.
    fn ln(&self, by: [f64; 2], mut each: impl FnMut(T, T)) -> T {
        let c = T::from_f64;
        let half = c(0.5);
        let [u, v] = self.centre;
        let start = c(-0.5 * (by[0] * by[0] + by[1] * by[1]) - u * by[0] - v * by[1]);
        self.rows.iter().enumerate().fold(start, |sum, (i, (x0, [l0, h0, _], s))| {
            let d = s[0] * c(by[0]) + s[1] * c(by[1]);
            let x = *x0 - d;
            let square = d * (*x0 - half * d);
            if self.seen(i) {
                each(x, c(0.0) - x);
                return sum + square;
            }
            let [l, h, _] = x.ln_cdf();
            each(x, h);
            // `ln Φ = ln φ − ln h`.
            sum + if x0.plain() < -5.0 { square + (*h0 / h).ln() } else { l - *l0 }
        })
    }
}

/// The most nodes [`common`] visits, past which the integral is `NaN` (own choice). Only an `r` next
/// to 1 needs as many, and two-sided limits under two processes the most.
const MOST_NODES: i64 = 100_000;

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
    /// Add the integrand at `centre + by`, over its value at the centre; its log there.
    fn add(&mut self, of: &Shared<T>, by: [f64; 2], sweep: bool) -> f64 {
        self.at.clear();
        let at = &mut self.at;
        let ln = of.ln(by, |x, score| at.push([x, score]));
        let p = ln.exp();
        self.sum = self.sum + p;
        if sweep {
            let u = [0, 1].map(|k| T::from_f64(of.centre[k] + by[k]));
            for (row, &[x, score]) in self.rows.iter_mut().zip(&self.at) {
                let q = p * score;
                *row = [row[0] + q, row[1] + q * u[0], row[2] + q * u[1]];
                self.scaled = self.scaled + q * x;
            }
        }
        ln.plain()
    }
    /// The derivatives of the integral's log in the limits, in the angles of `frame`, and in the
    /// correlation `r`, whose root scales the frame and `√(1 − r)` the rows' own part.
    fn finish(self, seen: f64, frame: &[[T; 2]], own: T, r: T) -> (Vec<T>, Vec<T>, T) {
        let c = T::from_f64;
        let scale = c(1.0) / (self.sum * own);
        let own = c(0.5) / (c(1.0) - r);
        let mut by_r = (self.scaled / self.sum + c(seen)) * own;
        let (mut limits, mut angles) = (Vec::new(), Vec::new());
        for (&[one, first, second], a) in self.rows.iter().zip(frame) {
            limits.push(one * scale);
            angles.push((a[1] * first - a[0] * second) * scale);
            by_r = by_r - (a[0] * first + a[1] * second) * scale * c(0.5) / r;
        }
        (limits, angles, by_r)
    }
}

/// Equal correlations `r ≥ 0` in one process, or in two with the angles of the rows' loadings:
/// independent rows given the common parts `u`,
/// `∫ φ(u) Π Φ((z_i − √r a_i·u)/√(1 − r)) du`, an `observed` row's factor its density.
///
/// The log of the integrand is concave. A trapezoidal grid about its top, in the frame of its
/// curvature, takes it to its tails.
fn common<T: PkNum>(
    z: &[T], angle: Option<&[T]>, r: T, observed: u128, sweep: bool,
) -> (T, Vec<T>) {
    let c = T::from_f64;
    // `√r` has no derivative at 0, where the integral is even in it: the first terms of its
    // expansion there are those of any small `r`.
    let r = if r.plain() < 1e-12 { r + c(1e-12) } else { r };
    let ln_2pi = (2.0 * std::f64::consts::PI).pln();
    let own = (c(1.0) - r).sqrt();
    let load = |i: usize| match angle {
        Some(angle) => [r.sqrt() * angle[i].cos(), r.sqrt() * angle[i].sin()],
        None => [r.sqrt(), c(0.0)],
    };
    let frame: Vec<[T; 2]> = (0..z.len()).map(load).collect();
    let limits: Vec<f64> = z.iter().map(|z| z.plain()).collect();
    let loads: Vec<[f64; 2]> = frame.iter().map(|a| a.map(|a| a.plain())).collect();
    let plain = |centre: [f64; 2]| Shared::new(&limits, &loads, own.plain(), observed, centre);
    let nan = || {
        (
            c(f64::NAN),
            vec![c(f64::NAN); if sweep { z.len() + angle.map_or(0, |a| a.len()) + 1 } else { 0 }],
        )
    };
    let mut mode = [0.0; 2];
    let mut found = None;
    for _ in 0..60 {
        let at = plain(mode);
        let (g, h) = at.slopes();
        // The negative Hessian is `L Lᵀ`, and `L⁻ᵀ` is the frame.
        let l00 = h[0].sqrt();
        let l10 = h[1] / l00;
        let l11 = (h[2] - l10 * l10).sqrt();
        let factor = [[1.0 / l00, -l10 / (l00 * l11)], [0.0, 1.0 / l11]];
        let w = [g[0] / l00, (g[1] - l10 * g[0] / l00) / l11];
        // Newton's next error is of the order of this step's square: the grid needs no more.
        if w[0].phypot(w[1]) < 1e-5 {
            found = Some((at, factor));
            break;
        }
        let step = [factor[0][0] * w[0] + factor[0][1] * w[1], factor[1][1] * w[1]];
        let part = |t: f64| step.map(|s| t * s);
        let t = (0..30).map(|k| 0.5f64.powi(k)).find(|&t| at.ln(part(t), |_, _| {}) >= 0.0);
        let Some(t) = t else { return nan() };
        mode = [0, 1].map(|k| mode[k] + part(t)[k]);
    }
    let Some((plain, factor)) = found else { return nan() };
    let of = Shared::new(z, &frame, own, observed, mode);
    // On a normal density a step of `h` deviations leaves `e^{−2π²/h²}`, 3e-18; the integrand is
    // less smooth. It has the deviation of its top and, off it, a row's own, `√(1 − r)/√r` along
    // the row's loading.
    const STEP: f64 = 0.7;
    let steps = [0, 1].map(|k| {
        let along = |a: &[f64; 2]| (a[0] * factor[0][k] + a[1] * factor[1][k]).abs() / own.plain();
        STEP / loads.iter().map(along).fold(1.0, f64::max)
    });
    // The log falls from its top at least as `−|by|²/2`, its curvature being 1 or more: beyond
    // `reach` lies its tail, and no walk goes there.
    let reach = TAIL.sqrt();
    let point = |i: i64, j: i64| {
        let v = [i as f64 * steps[0], j as f64 * steps[1]];
        [factor[0][0] * v[0] + factor[0][1] * v[1], factor[1][1] * v[1]]
    };
    let lines = if angle.is_some() { (reach / (factor[1][1] * steps[1])) as i64 } else { 0 };
    let nodes = |j: i64| {
        let (across, unit) = (point(0, j)[0], factor[0][0] * steps[0]);
        [((-reach - across) / unit) as i64, ((reach - across) / unit) as i64]
    };
    let mut means = Means::new(z.len());
    // Along each line of the grid out from the middle, until the integrand is in its tail. It is
    // unimodal along every line, and largest on a line at the ridge of the middle ones.
    let left = std::cell::Cell::new(MOST_NODES);
    let mut line = |j: i64, from: i64| -> Option<i64> {
        // Out of nodes, every walk ends.
        let visit = || {
            left.set(left.get() - 1);
            left.get() > 0
        };
        let at = |i: i64| if visit() { plain.ln(point(i, j), |_, _| {}) } else { f64::NAN };
        let [low, high] = nodes(j);
        let mut top = from.clamp(low, high.max(low));
        while top < high && at(top + 1) > at(top) {
            top += 1;
        }
        while top > low && at(top - 1) > at(top) {
            top -= 1;
        }
        let inside = |ln: f64| ln > -0.5 * TAIL;
        let _ = (top..=high).find(|&i| !(visit() && inside(means.add(&of, point(i, j), sweep))));
        let _ =
            (low..top).rev().find(|&i| !(visit() && inside(means.add(&of, point(i, j), sweep))));
        inside(at(top)).then_some(top)
    };
    if let Some(top) = line(0, 0) {
        for side in [1, -1] {
            let _ = (1..=lines).try_fold(top, |top, j| line(side * j, top));
        }
    }
    if left.get() <= 0 {
        return nan();
    }
    let (area, dims) = match angle {
        Some(_) => (steps[0] * steps[1] * factor[0][0] * factor[1][1], 2.0),
        None => (steps[0] * factor[0][0], 1.0),
    };
    let seen = observed.count_ones() as f64;
    let value = of.at_centre() + means.sum.ln() - c(seen) * own.ln()
        + c(area.pln() - 0.5 * (dims + seen) * ln_2pi);
    if !sweep {
        return (value, Vec::new());
    }
    let (mut by, angles, by_r) = means.finish(seen, &frame, own, r);
    if angle.is_some() {
        by.extend(angles);
    }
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
    /// given it. Its log is concave with a curvature of 1 or more, so it lies about its top, which
    /// is near the first coordinate of the mode of all under their limits ([`first_at_mode`]).
    fn value(&self, x: &[f64]) -> f64 {
        let (given, scale): (Box<dyn Fn(f64) -> f64>, f64) = match *x {
            [_, b2, r] => {
                let s = (1.0 - r * r).sqrt();
                (Box::new(move |z| log_normal_cdf((b2 - r * z) / s)), s)
            }
            [_, b2, b3, r12, r13, r23] => {
                let (s2, s3) = ((1.0 - r12 * r12).sqrt(), (1.0 - r13 * r13).sqrt());
                let r = (r23 - r12 * r13) / (s2 * s3);
                let given = move |z| Few.value(&[(b2 - r12 * z) / s2, (b3 - r13 * z) / s3, r]);
                (Box::new(given), s2.min(s3) * (1.0 - r * r).sqrt())
            }
            _ => return f64::NAN,
        };
        let [top, slope] = first_at_mode(x);
        let high = x[0].min(top + TAIL.sqrt());
        let low = top - ((slope * slope + TAIL).sqrt() - slope);
        let nodes: Vec<[f64; 2]> = rule(low, high, scale, true)
            .into_iter()
            .map(|(z, w)| [0.5 * (top - z) * (top + z) + given(z), w])
            .collect();
        let most = nodes.iter().fold(
            f64::NEG_INFINITY,
            |m, &[ln, _]| {
                if ln > m || ln.is_nan() {
                    ln
                } else {
                    m
                }
            },
        );
        let sum: f64 = nodes.iter().map(|&[ln, w]| w * (ln - most).pexp()).sum();
        most + sum.pln() - 0.5 * top * top - 0.5 * (2.0 * std::f64::consts::PI).pln()
    }

    fn gradient<T: PkNum>(&self, x: &[T], value: T) -> Vec<T> {
        let c = T::from_f64;
        let (one, half) = (c(1.0), c(0.5));
        let ln_2pi = c((2.0 * std::f64::consts::PI).pln());
        let ln_cdf = |x: T| x.ln_cdf()[0];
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

/// The first coordinate of the mode of two or three normal variables under their limits, `x` as
/// [`Few`] reads it, and the slope of the log density in it there, positive where its limit
/// holds it.
///
/// With the limits of a set `A` holding, the mode is `R_·A y`, `y = R_AA⁻¹ b_A`, and the slopes are
/// `−y`. Every set whose slopes are not negative bounds the least `zᵀR⁻¹z` from below by `b_A·y`,
/// and the mode's own attains it: the largest is the mode.
fn first_at_mode(x: &[f64]) -> [f64; 2] {
    let n = x.len() / 2 + 1 - (x.len() == 6) as usize;
    let r = |i: usize, j: usize| if i == j { 1.0 } else { x[n + i + j - 1] };
    let (mut best, mut mode) = (0.0, [0.0; 2]);
    for set in 1usize..1 << n {
        let rows = || (0..n).filter(|i| set >> i & 1 == 1);
        // Gauss-Jordan on `R_AA`, the other rows left alone.
        let mut a = [[0.0; 4]; 3];
        for i in rows() {
            rows().for_each(|j| a[i][j] = r(i, j));
            a[i][3] = x[i];
        }
        for p in rows() {
            let row = a[p].map(|v| v / a[p][p]);
            a[p] = row;
            for i in rows().filter(|&i| i != p) {
                let by = a[i][p];
                (0..4).for_each(|k| a[i][k] -= by * row[k]);
            }
        }
        let y = |i: usize| a[i][3];
        let square: f64 = rows().map(|i| x[i] * y(i)).sum();
        if rows().all(|i| y(i) <= 0.0) && square > best {
            let slope = if set & 1 == 1 { -y(0) } else { 0.0 };
            (best, mode) = (square, [rows().map(|i| r(0, i) * y(i)).sum(), slope]);
        }
    }
    mode
}

#[cfg(test)]
#[path = "orthant_tests.rs"]
mod tests;
