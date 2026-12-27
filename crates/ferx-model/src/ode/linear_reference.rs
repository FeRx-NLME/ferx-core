//! The textbook formulas of a linear segment over any number type, one exponential per gap with
//! nothing shared and nothing skipped: what the tests hold `kernel_jit::linear`, which every
//! model runs, against (its values, and its derivatives at the dual types).

use super::linear::{squarings, PADE13};
use crate::sens::linsolve::{lu_factor_in_place_g, lu_piv_len, lu_solve_in_place_g};
use crate::sens::num::{NonRecRead, PkNum};

/// [`RecHooks::linear_flow`](crate::sens::num::RecHooks::linear_flow).
pub fn flow<T: PkNum>(a: &[T], b: &[T], x0: &[T], from: &[Option<u16>], h: &[T]) -> Option<Vec<T>> {
    let (n, m) = (b.len(), b.len() + 1);
    let zero = T::from_f64(0.0);
    let a_max = a.iter().fold(0.0_f64, |acc, x| acc.max(x.plain().abs()));
    let b_max = b.iter().fold(0.0_f64, |acc, x| acc.max(x.magnitude_hint()));
    let c = (b_max / a_max.max(1.0)).max(1.0);
    let mut out: Vec<T> = Vec::new();
    for (k, &h) in h.iter().enumerate() {
        let mut g = vec![zero; m * m];
        for i in 0..n {
            for j in 0..n {
                g[i * m + j] = a[i * n + j] * h;
            }
            g[i * m + n] = b[i] * T::from_f64(1.0 / c) * h;
        }
        let e = exp(&g, m)?;
        let x: Vec<T> = match from[k] {
            Some(s) => x0[s as usize * n..][..n].to_vec(),
            None => out[(k - 1) * n..].to_vec(),
        };
        for i in 0..n {
            let mut acc = e[i * m + n] * T::from_f64(c);
            for j in 0..n {
                acc = acc + e[i * m + j] * x[j];
            }
            out.push(acc);
        }
    }
    out.iter().all(|x| crate::sens::linsolve::all_finite(*x)).then_some(out)
}

fn mul<T: PkNum>(x: &[T], y: &[T], n: usize) -> Vec<T> {
    let mut out = vec![T::from_f64(0.0); n * n];
    for i in 0..n {
        for k in 0..n {
            for j in 0..n {
                out[i * n + j] = out[i * n + j] + x[i * n + k] * y[k * n + j];
            }
        }
    }
    out
}

/// `exp(A)` by scaling and squaring with the degree-13 Padé approximant (Higham 2005).
pub fn exp<T: PkNum>(a: &[T], n: usize) -> Option<Vec<T>> {
    let sum = |j: usize| (0..n).map(|i| a[i * n + j].plain().abs()).sum::<f64>();
    let s = squarings((0..n).map(sum).fold(0.0, f64::max))?;
    let a: Vec<T> = a.iter().map(|&x| x * T::from_f64(0.5_f64.powi(s as i32))).collect();
    // `Σ_k c_k·M_k + c_i·I`.
    let lin = |c: &[f64], m: &[&[T]], ci: f64| -> Vec<T> {
        (0..n * n)
            .map(|x| {
                let i = T::from_f64(if x / n == x % n { ci } else { 0.0 });
                c.iter().zip(m).fold(i, |acc, (&c, m)| acc + T::from_f64(c) * m[x])
            })
            .collect()
    };
    let b = &PADE13;
    let a2 = mul(&a, &a, n);
    let a4 = mul(&a2, &a2, n);
    let a6 = mul(&a4, &a2, n);
    let p = [&a6[..], &a4, &a2];
    let u = mul(&a6, &lin(&[b[13], b[11], b[9]], &p, 0.0), n);
    let u = mul(&a, &lin(&[1.0, b[7], b[5], b[3]], &[&u, &a6, &a4, &a2], b[1]), n);
    let v = mul(&a6, &lin(&[b[12], b[10], b[8]], &p, 0.0), n);
    let v = lin(&[1.0, b[6], b[4], b[2]], &[&v, &a6, &a4, &a2], b[0]);
    let mut q = lin(&[1.0, -1.0], &[&v, &u], 0.0);
    let p = lin(&[1.0, 1.0], &[&v, &u], 0.0);
    let mut piv = vec![T::from_f64(0.0); lu_piv_len::<T>(n)];
    if !lu_factor_in_place_g(&mut q, &mut piv, n) {
        return None;
    }
    let mut r = vec![T::from_f64(0.0); n * n];
    for j in 0..n {
        let mut col: Vec<T> = (0..n).map(|i| p[i * n + j]).collect();
        lu_solve_in_place_g(&q, &piv, n, &mut col);
        (0..n).for_each(|i| r[i * n + j] = col[i]);
    }
    for _ in 0..s {
        r = mul(&r, &r, n);
    }
    Some(r)
}
