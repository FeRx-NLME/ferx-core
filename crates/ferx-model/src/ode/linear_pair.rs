//! The mean and the covariance of a linear stochastic system over a time `h`, exactly.
//!
//! For `dX = (A·X + b)dt + dW`, `dW` of variance `Q·dt`, and `Φ = exp(A·h)`:
//! `u(h) = Φ·u + ∫₀ʰ exp(A·s)·b ds` and `P(h) = Φ·P·Φᵀ + W`, `W = ∫₀ʰ exp(A·s)·Q·exp(Aᵀ·s) ds`.
//!
//! With the spectral form `exp(A·s) = Σ e^{λ_k s} P_k` of [`super::linear`] the integral is closed,
//! `W = Σ_kl φ(λ_k + λ_l, h)·P_k Q P_lᵀ`, `φ(λ, h) = (e^{λh} − 1)/λ`. A matrix without one (a
//! transit chain of equal rates) takes the series of all three over a short time and doubles it:
//! `Φ(2h) = Φ²`, `W(2h) = Φ·W·Φᵀ + W`. Van Loan's (1978) single exponential of
//! `[−A, Q; 0, Aᵀ]` would do in exact arithmetic; it holds `exp(−A·h)`, in which a fast state
//! leaves no digit.

use super::linear::{spectral, Spectral};
use crate::sens::linsolve::structural_zero;
use crate::sens::num::{BranchCmp, PkNum};

/// Where `P_ij` is in the pair `z = [u; P]`: `P` symmetric, its lower triangle by rows.
pub(super) fn at(n: usize, i: usize, j: usize) -> usize {
    let (i, j) = (i.max(j), i.min(j));
    n + i * (i + 1) / 2 + j
}

pub(super) struct LinearPair<T> {
    n: usize,
    b: Vec<T>,
    q: Vec<T>,
    /// The entries of `A` but its structural zeros, by rows.
    rows: Vec<Vec<(usize, T)>>,
    /// The spectral form, and per `k ≥ l` the lower triangle of `P_k Q P_lᵀ` and its transpose,
    /// added up.
    modes: Option<(Spectral<T>, Vec<Vec<T>>)>,
}

/// The pair's move over one time: `Φ`, the forced response and the lower triangle of `W`, whole
/// rows.
pub(super) struct Flow<T> {
    phi: Vec<T>,
    forced: Vec<T>,
    noise: Vec<T>,
}

impl<T: PkNum> Flow<T> {
    pub(super) fn of(&self, z: &[T]) -> Vec<T> {
        let n = self.forced.len();
        let times = |x: &dyn Fn(usize) -> T, i: usize| {
            (0..n).fold(T::from_f64(0.0), |sum, k| sum + self.phi[i * n + k] * x(k))
        };
        let mut out: Vec<T> = (0..n).map(|i| times(&|k| z[k], i) + self.forced[i]).collect();
        let half: Vec<T> = (0..n * n).map(|x| times(&|k| z[at(n, k, x % n)], x / n)).collect();
        for i in 0..n {
            for j in 0..=i {
                out.push(times(&|k| half[i * n + k], j) + self.noise[i * n + j]);
            }
        }
        // Columns beyond the pair, which only `Φ` moves.
        for c in z[at(n, n, 0)..].chunks_exact(n) {
            out.extend((0..n).map(|i| times(&|k| c[k], i)));
        }
        out
    }
}

impl<T: PkNum> LinearPair<T> {
    /// `a` is `n × n` by rows, `q` the diagonal of `Q`.
    pub(super) fn new(a: &[T], b: Vec<T>, q: &[T]) -> Self {
        let n = b.len();
        let zero = T::from_f64(0.0);
        let modes = spectral(a, n).map(|s| {
            let p = |k: usize, i: usize, j: usize| s.proj[(k * n + i) * n + j];
            let mut noise = Vec::with_capacity(n * (n + 1) / 2);
            for k in 0..n {
                for l in 0..=k {
                    let part = |i: usize, j: usize| {
                        (0..n).fold(zero, |sum, c| {
                            let both = p(k, i, c) * p(l, j, c);
                            let both = if k == l { both } else { both + p(l, i, c) * p(k, j, c) };
                            sum + both * q[c]
                        })
                    };
                    noise.push(
                        (0..n)
                            .flat_map(|i| (0..=i).map(move |j| (i, j)))
                            .map(|(i, j)| part(i, j))
                            .collect(),
                    );
                }
            }
            (s, noise)
        });
        let rows = a.chunks_exact(n);
        let rows = rows.map(|row| {
            row.iter().copied().enumerate().filter(|&(_, x)| !structural_zero(x)).collect()
        });
        LinearPair { n, b, q: q.to_vec(), rows: rows.collect(), modes }
    }

    /// The move over `h ≥ 0` with the `rates` into their states.
    pub(super) fn over(&self, h: T, rates: &[(usize, T)]) -> Flow<T> {
        // One flow a chunk: every interval of a subject runs the same code.
        T::chunk_mark();
        let mut b = self.b.clone();
        for &(state, rate) in rates.iter().filter(|r| r.0 < self.n) {
            b[state] = b[state] + rate;
        }
        match &self.modes {
            Some((s, noise)) => self.by_modes(s, noise, &b, h),
            None => self.by_doubling(&b, h),
        }
    }

    fn by_modes(&self, s: &Spectral<T>, parts: &[Vec<T>], b: &[T], h: T) -> Flow<T> {
        let n = self.n;
        let zero = T::from_f64(0.0);
        // `h` may carry derivatives of any order the type has.
        let orders = if T::JET_ORDER == 0 { 4 } else { T::JET_ORDER };
        let integral = |rate: T| h * (rate * h).exprel(orders);
        let (mut phi, mut forced) = (vec![zero; n * n], vec![zero; n]);
        let mut noise = vec![zero; n * n];
        let mut parts = parts.iter();
        for k in 0..n {
            let (grown, summed) = ((s.lambda[k] * h).exp(), integral(s.lambda[k]));
            let p = &s.proj[k * n * n..(k + 1) * n * n];
            for (i, row) in p.chunks_exact(n).enumerate() {
                let pb = row.iter().zip(b).fold(zero, |sum, (&p, &b)| sum + p * b);
                forced[i] = forced[i] + summed * pb;
                for (phi, &p) in phi[i * n..].iter_mut().zip(row) {
                    *phi = *phi + grown * p;
                }
            }
            for l in 0..=k {
                let summed = integral(s.lambda[k] + s.lambda[l]);
                let mut part = parts.next().expect("one per pair").iter();
                for i in 0..n {
                    for (w, &g) in noise[i * n..=i * n + i].iter_mut().zip(&mut part) {
                        *w = *w + summed * g;
                    }
                }
            }
        }
        Flow { phi, forced, noise }
    }

    fn by_doubling(&self, b: &[T], h: T) -> Flow<T> {
        let n = self.n;
        let c = T::from_f64;
        let zero = c(0.0);
        // The halvings after which `‖A‖h ≤ 1/4`: the series of `W`, in powers of
        // `X ↦ A·X + X·Aᵀ`, then goes as `(1/2)ᵏ/(k + 1)!`.
        let mut halvings = 0;
        for row in &self.rows {
            let size = row.iter().fold(zero, |sum, (_, a)| sum + a.abs()) * h;
            while halvings < MOST_HALVINGS
                && size.br_cmp_c(BranchCmp::Gt, 0.25 * 2f64.powi(halvings))
            {
                halvings += 1;
            }
        }
        let short = h * c(0.5f64.powi(halvings));
        // `A·X` of `n` rows of `width`.
        let drift = |x: &[T], width: usize| -> Vec<T> {
            let entry = |k: usize| {
                let (i, j) = (k / width, k % width);
                self.rows[i].iter().fold(zero, |sum, &(l, a)| sum + a * x[l * width + j])
            };
            (0..n * width).map(entry).collect()
        };
        let mut phi: Vec<T> = (0..n * n).map(|k| c((k % (n + 1) == 0) as u8 as f64)).collect();
        let mut forced: Vec<T> = b.iter().map(|&b| b * short).collect();
        let mut noise: Vec<T> = (0..n * n)
            .map(|k| if k % (n + 1) == 0 { self.q[k / n] * short } else { zero })
            .collect();
        let mut terms = [phi.clone(), forced.clone(), noise.clone()];
        for k in 1..=TERMS {
            let (first, later) = (short * c(1.0 / k as f64), short * c(1.0 / (k + 1) as f64));
            let moved = drift(&terms[2], n);
            terms = [
                drift(&terms[0], n).into_iter().map(|x| x * first).collect(),
                drift(&terms[1], 1).into_iter().map(|x| x * later).collect(),
                (0..n * n).map(|x| (moved[x] + moved[x % n * n + x / n]) * later).collect(),
            ];
            for (sum, term) in [&mut phi, &mut forced, &mut noise].into_iter().zip(&terms) {
                sum.iter_mut().zip(term).for_each(|(s, &t)| *s = *s + t);
            }
        }
        let product = |x: &[T], y: &dyn Fn(usize, usize) -> T, width: usize| -> Vec<T> {
            let entry = |k: usize| {
                let (i, j) = (k / width, k % width);
                (0..n).fold(zero, |sum, l| sum + x[i * n + l] * y(l, j))
            };
            (0..n * width).map(entry).collect()
        };
        for _ in 0..halvings {
            T::chunk_mark();
            let again = product(&phi, &|l, _| forced[l], 1);
            forced.iter_mut().zip(again).for_each(|(f, a)| *f = *f + a);
            let half = product(&phi, &|l, j| noise[l * n + j], n);
            let again = product(&half, &|l, j| phi[j * n + l], n);
            noise.iter_mut().zip(again).for_each(|(w, a)| *w = *w + a);
            phi = product(&phi, &|l, j| phi[l * n + j], n);
        }
        Flow { phi, forced, noise }
    }
}

/// The terms of [`LinearPair::by_doubling`]'s series after the first: `(1/2)¹²/13!` is 4e-14.
const TERMS: usize = 12;
/// Past it `‖A‖h` is not that of a model, and the flow is left to overflow.
const MOST_HALVINGS: i32 = 64;

#[cfg(test)]
#[path = "linear_pair_tests.rs"]
mod tests;
