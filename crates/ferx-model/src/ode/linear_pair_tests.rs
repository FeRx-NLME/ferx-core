use super::*;
use crate::sens::dual2::Dual2;

/// `z(h)` of `dz = [A·u + b; A·P + P·Aᵀ + Q]` by classical Runge-Kutta steps.
fn stepped(a: &[f64], b: &[f64], q: &[f64], z: &[f64], h: f64, steps: usize) -> Vec<f64> {
    let n = b.len();
    let f = |z: &[f64]| -> Vec<f64> {
        let row =
            |i: usize, x: &dyn Fn(usize) -> f64| (0..n).map(|k| a[i * n + k] * x(k)).sum::<f64>();
        let mut d: Vec<f64> = (0..n).map(|i| row(i, &|k| z[k]) + b[i]).collect();
        for i in 0..n {
            for j in 0..=i {
                let moved = row(i, &|k| z[at(n, k, j)]) + row(j, &|k| z[at(n, k, i)]);
                d.push(moved + if i == j { q[i] } else { 0.0 });
            }
        }
        d
    };
    let add = |z: &[f64], d: &[f64], s: f64| -> Vec<f64> {
        z.iter().zip(d).map(|(z, d)| z + s * d).collect()
    };
    let (mut z, s) = (z.to_vec(), h / steps as f64);
    for _ in 0..steps {
        let k1 = f(&z);
        let k2 = f(&add(&z, &k1, s / 2.0));
        let k3 = f(&add(&z, &k2, s / 2.0));
        let k4 = f(&add(&z, &k3, s));
        for (i, z) in z.iter_mut().enumerate() {
            *z += s / 6.0 * (k1[i] + 2.0 * k2[i] + 2.0 * k3[i] + k4[i]);
        }
    }
    z
}

fn chain<T: PkNum>(n: usize, k: T, out: T) -> Vec<T> {
    let rate = |i: usize| if i + 1 == n { out } else { k };
    let zero = T::from_f64(0.0);
    (0..n * n)
        .map(|x| match (x / n, x % n) {
            (i, j) if i == j => zero - rate(i),
            (i, j) if i == j + 1 => k,
            _ => zero,
        })
        .collect()
}

/// Against small steps: a matrix with a spectral form, a chain of equal rates without one, one
/// state without a drain, more states than the spectral form takes.
#[test]
fn a_flow_is_the_integrated_pair() {
    let cases: [(&str, usize, Vec<f64>, bool); 5] = [
        ("one state", 1, vec![-0.3], true),
        (
            "absorption and two compartments",
            3,
            vec![-1.1, 0.0, 0.0, 1.1, -0.5, 0.2, 0.0, 0.3, -0.2],
            true,
        ),
        ("no drain", 2, vec![0.0, 0.0, 0.7, -0.7], true),
        ("equal rates", 3, chain(3, 0.8, 0.8), false),
        ("eight states", 8, chain(8, 0.8, 0.1), false),
    ];
    for (name, n, a, spectral) in cases {
        let b: Vec<f64> = (0..n).map(|i| 0.5 * i as f64).collect();
        let q: Vec<f64> = (0..n).map(|i| [0.3, 0.0, 1.2][i % 3]).collect();
        let pair = LinearPair::new(&a, b.clone(), &q);
        assert_eq!(pair.modes.is_some(), spectral, "{name}");
        let mut z: Vec<f64> = (0..at(n, n, 0)).map(|k| 1.0 + 0.1 * k as f64).collect();
        (0..n).for_each(|i| z[at(n, i, i)] += 5.0);
        for h in [1e-6, 0.4, 5.0] {
            let got = pair.over(h, &[(0, 2.0)]).of(&z);
            let mut b = b.clone();
            b[0] += 2.0;
            let want = stepped(&a, &b, &q, &z, h, 4000);
            let gap = got.iter().zip(&want).map(|(g, w)| (g - w).abs() / (1.0 + w.abs()));
            let gap = gap.fold(0.0, |m: f64, g| if g > m || g.is_nan() { g } else { m });
            println!("{name}, {h}: {gap:.1e}");
            assert!(gap < 1e-11, "{name}, {h}: {gap:e}");
        }
    }
}

/// A fast state over a long time, where `exp(−A·h)` is 1e434: the slow state's variance is the
/// stationary one of its own noise plus what the fast one hands on.
#[test]
fn a_stiff_flow_keeps_its_digits() {
    let (ka, k, q0, q1) = (20.0, 0.05, 0.4, 0.3);
    let a = [-ka, 0.0, ka, -k];
    let pair = LinearPair::new(&a, vec![0.0; 2], &[q0, q1]);
    let mut by_doubling = LinearPair::new(&a, vec![0.0; 2], &[q0, q1]);
    by_doubling.modes = None;
    let (p00, p01) = (q0 / (2.0 * ka), q0 / (2.0 * ka) * ka / (ka + k));
    let p11 = (2.0 * ka * p01 + q1) / (2.0 * k);
    for (name, pair) in [("modes", pair), ("doubling", by_doubling)] {
        let z = pair.over(1000.0, &[]).of(&[0.0; 5]);
        for (got, want) in z[2..].iter().zip([p00, p01, p11]) {
            assert!((got / want - 1.0).abs() < 1e-11, "{name}: {got} against {want}");
        }
    }
}

/// First and second derivatives in a rate, a noise variance and the time, both routes, against
/// differences.
#[test]
fn a_flow_carries_its_derivatives() {
    fn run<T: PkNum>(x: [T; 3], doubling: bool) -> Vec<T> {
        let zero = T::from_f64(0.0);
        let a = [zero - x[0], zero, x[0], T::from_f64(-0.2)];
        let mut pair = LinearPair::new(&a, vec![zero, T::from_f64(0.3)], &[x[1], T::from_f64(0.1)]);
        if doubling {
            pair.modes = None;
        }
        pair.over(x[2], &[]).of(&[2.0, 1.0, 0.5, 0.1, 0.7].map(T::from_f64))
    }
    let x = [1.3, 0.4, 2.0];
    for doubling in [false, true] {
        let dual = run::<Dual2<3>>(std::array::from_fn(|i| Dual2::var(x[i], i)), doubling);
        for i in 0..3 {
            let moved = |h: f64| {
                let mut y = x;
                y[i] += h;
                run::<Dual2<3>>(std::array::from_fn(|k| Dual2::var(y[k], k)), doubling)
            };
            let (up, down) = (moved(1e-5), moved(-1e-5));
            for (d, (u, v)) in dual.iter().zip(up.iter().zip(&down)) {
                let first = (u.value - v.value) / 2e-5;
                assert!((d.grad[i] - first).abs() < 1e-8, "{doubling}, {i}: {} {first}", d.grad[i]);
                for j in 0..3 {
                    let second = (u.grad[j] - v.grad[j]) / 2e-5;
                    let gap = (d.hess[i][j] - second).abs();
                    assert!(gap < 1e-7, "{doubling}, {i}, {j}: {} {second}", d.hess[i][j]);
                }
            }
        }
    }
}
