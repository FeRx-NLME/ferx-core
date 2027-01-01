use super::*;

const CHAIN: Structure = Structure::Recursion { observed: 0, two: false };
const PAIR: Structure = Structure::Recursion { observed: 0, two: true };

/// The plain nested integral of a chain or an equicorrelated vector on a fine uniform grid.
fn brute(
    b: &[f64], span: f64, transition: &dyn Fn(f64, f64) -> f64, start: &dyn Fn(f64) -> f64,
) -> f64 {
    const N: usize = 3000;
    // Simpson's nodes below the limit, over what the density there spans.
    let grid = |high: f64| -> Vec<(f64, f64)> {
        let (low, high) = (high.min(0.0) - span, high.min(9.0));
        let h = (high - low) / N as f64;
        let w = |i: usize| {
            if i == 0 || i == N {
                1.0
            } else if i % 2 == 1 {
                4.0
            } else {
                2.0
            }
        };
        (0..=N).map(|i| (low + h * i as f64, w(i) * h / 3.0)).collect()
    };
    let mut at = grid(b[0]);
    let mut f: Vec<f64> = at.iter().map(|&(z, w)| w * start(z)).collect();
    let mut log = 0.0;
    for &b in &b[1..] {
        let total: f64 = f.iter().sum();
        log += total.ln();
        let next = grid(b);
        let sum = |y: f64| -> f64 {
            at.iter().zip(&f).map(|(&(z, _), f)| f / total * transition(y, z)).sum()
        };
        f = next.iter().map(|&(y, w)| w * sum(y)).collect();
        at = next;
    }
    log + f.iter().sum::<f64>().ln()
}

fn normal(x: f64, sd: f64) -> f64 {
    (-0.5 * (x / sd).powi(2)).exp() / (sd * (2.0 * std::f64::consts::PI).sqrt())
}

/// `−2 ln Pr` to 1e-6 for runs of up to 20 limits, from the deep tail to above the median.
#[test]
fn a_chain_matches_a_fine_grid() {
    let mut worst = 0.0f64;
    for m in [2, 3, 7, 20] {
        for r in [-0.6, 0.0, 0.4, 0.8, 0.95] {
            for (from, to) in [(-6.0, -6.0), (-1.0, -1.0), (0.3, 0.3), (2.0, -4.0), (-3.0, 1.5)] {
                let b: Vec<f64> =
                    (0..m).map(|i| from + (to - from) * i as f64 / (m - 1) as f64).collect();
                let s = (1.0f64 - r * r).sqrt();
                // A negative correlation falls off fast below a deep limit.
                let span = if r < 0.0 && from < -4.0 { 2.5 } else { 11.0 };
                let want = brute(&b, span, &|y, z| normal(y - r * z, s), &|z| normal(z, 1.0));
                let got = ln_orthant(CHAIN, &b, &vec![r; m - 1]);
                let gap = 2.0 * (got - want).abs();
                assert!(gap <= 1e-6, "m {m}, r {r}, {from} to {to}: {got} against {want}");
                assert!(gap.is_finite());
                worst = worst.max(gap);
            }
        }
    }
    println!("chain: {worst:.1e}");
}

/// Two equal correlations, or a third of the product form, are chains and common parts alike.
#[test]
fn the_structures_agree_where_they_meet() {
    for b in [[-5.0, -4.0, -6.0], [-1.0, 0.2, 0.6], [1.5, -2.0, -0.4], [1.0, 1.3, 0.8]] {
        for r in [0.0, 0.3, 0.8, 0.95] {
            let chain = ln_orthant(CHAIN, &b, &[r, r]);
            let three = ln_orthant(Structure::Three, &b, &[r, r * r, r]);
            assert!((chain - three).abs() <= 5e-7, "{b:?}, {r}: {chain} against {three}");
            let common = ln_orthant(Structure::Common, &b, &[r]);
            let three = ln_orthant(Structure::Three, &b, &[r, r, r]);
            assert!((common - three).abs() <= 5e-7, "{b:?}, {r}: {common} against {three}");
            let two = ln_orthant(Structure::Common, &b[..2], &[r]);
            let chain = ln_orthant(CHAIN, &b[..2], &[r]);
            assert!((two - chain).abs() <= 5e-7, "{b:?}, {r}: {two} against {chain}");
        }
    }
    let independent = ln_orthant(Structure::Common, &[-1.0; 20], &[0.0]);
    let one = ln_orthant(CHAIN, &[-1.0], &[]);
    assert!((independent - 20.0 * one).abs() <= 1e-9, "{independent} against {}", 20.0 * one);
}

/// Every `S_k` and each order of its tensors: the derivatives of `ln Pr` along one line to the
/// fourth order, by nested duals (`S_k`) and by one dual over a plain number (the reverse sweep),
/// against differences of the order below.
#[test]
fn the_derivatives_are_those_of_the_value() {
    let seen = Structure::Recursion { observed: 0b00101, two: true };
    let cases = [
        (CHAIN, 4, vec![-2.0, -0.3, 0.8, -1.1, 0.6, 0.35, 0.8]),
        (CHAIN, 3, vec![-0.5, 0.4, -1.2, -0.5, 0.3]),
        (PAIR, 3, vec![-0.5, 0.4, -1.2, 0.5, 0.3, 0.2, -0.4]),
        (seen, 5, vec![-0.5, 0.4, -1.2, 0.3, -0.8, 0.5, 0.3, 0.6, 0.4, 0.2, -0.4, 0.1, 0.3]),
        (Structure::Common, 4, vec![-2.0, -0.3, 0.8, -1.1, 0.4]),
        (Structure::Three, 3, vec![-1.0, 0.4, -0.7, 0.5, 0.2, -0.3]),
        (
            Structure::TwoCommon { observed: 0b0010 },
            4,
            vec![-1.0, 0.4, -0.7, 0.2, 0.3, 0.6, 0.1, 0.4, 0.5],
        ),
    ];
    for (structure, m, x) in cases {
        type D<T> = DualT<1, T>;
        let line = [0.7, -0.4, 0.9, 0.3, 0.05, -0.08, 0.03, 0.06, 0.02, 0.5, -0.3, 0.2, 0.4];
        let along: Vec<f64> = line[..x.len()].to_vec();
        let at = |t: f64| -> Vec<f64> { x.iter().zip(&along).map(|(x, a)| x + t * a).collect() };
        let s = |k: usize, t: f64| f64::ln_orthant(structure, m, &at(t), &vec![along.clone(); k]);
        let h = 1e-3;
        for k in 0..2 {
            let d = |h: f64| (s(k, h) - s(k, -h)) / (2.0 * h);
            let fd = (4.0 * d(h) - d(2.0 * h)) / 3.0;
            // `S_{k+1}`, and the dual of `S_k` along the line, directions held.
            let up = s(k + 1, 0.0);
            let lift = |x: &[f64], g: &[f64]| -> Vec<D<f64>> {
                x.iter().zip(g).map(|(&v, &g)| D { v, g: [g] }).collect()
            };
            let zeros = vec![0.0; along.len()];
            let dirs = vec![lift(&along, &zeros); k];
            let dual = D::<f64>::ln_orthant(structure, m, &lift(&x, &along), &dirs).g[0];
            assert_eq!(up.to_bits(), dual.to_bits(), "{structure:?}, {k}");
            // The reverse sweep's gradient along the line.
            let y: Vec<f64> = x.iter().chain(along.repeat(k).iter()).copied().collect();
            let by = Of { structure, m, k }.mixed(&y, true).1;
            let swept: f64 = by.iter().zip(&along).map(|(b, a)| b * a).sum();
            for (what, got) in [("S", up), ("sweep", swept)] {
                let gap = (got - fd).abs() / (1.0 + fd.abs());
                assert!(gap <= 1e-7, "{structure:?}, order {}, {what}: {got} against {fd}", k + 1);
            }
        }
    }
}

/// Two processes against the nested integral of three rows, and with a quantified row between.
#[test]
fn two_processes_match_the_general_integral() {
    for (b, angle, r) in [
        ([-1.0, 0.4, -0.7], [0.2, 0.5, 1.1], [0.6, 0.4]),
        ([-3.0, -2.0, -2.5], [0.1, 0.05, 0.3], [0.9, 0.8]),
        ([0.5, 1.0, -0.2], [1.2, 0.1, 1.3], [0.3, 0.7]),
    ] {
        let turn = [angle[1] - angle[0], angle[2] - angle[1]];
        let cor = |r: f64, a: f64| r * a.cos();
        let c = [cor(r[0], turn[0]), cor(r[0] * r[1], turn[0] + turn[1]), cor(r[1], turn[1])];
        let rest = [r[0], r[1], turn[0], turn[1]];
        let got = ln_orthant(PAIR, &b, &rest);
        let want = ln_orthant(Structure::Three, &b, &c);
        println!("two processes: {:.1e}", 2.0 * (got - want));
        assert!((got - want).abs() <= 2.5e-7, "{b:?}: {got} against {want}");
        // The middle row quantified: its density times two rows' probability given it.
        let seen = Structure::Recursion { observed: 0b010, two: true };
        let got = ln_orthant(seen, &b, &rest);
        let sd = |c: f64| (1.0 - c * c).sqrt();
        let (s1, s3) = (sd(c[0]), sd(c[2]));
        let limits = [(b[0] - c[0] * b[1]) / s1, (b[2] - c[2] * b[1]) / s3];
        let given = ln_orthant(CHAIN, &limits, &[(c[1] - c[0] * c[2]) / (s1 * s3)]);
        let want = given - 0.5 * (b[1] * b[1] + (2.0 * std::f64::consts::PI).ln());
        assert!((got - want).abs() <= 2.5e-7, "{b:?}, seen: {got} against {want}");
    }
}

/// A quantified row far out drags the second process with it, up or down: the nodes follow.
/// Dies under: the second coordinate's nodes about zero.
#[test]
fn an_outlying_quantified_row_is_followed() {
    let (angle, r) = ([0.2, 0.7, 1.3], [0.8, 0.7]);
    let turn = [angle[1] - angle[0], angle[2] - angle[1]];
    let c = [r[0] * turn[0].cos(), r[0] * r[1] * (turn[0] + turn[1]).cos(), r[1] * turn[1].cos()];
    let seen = Structure::Recursion { observed: 0b010, two: true };
    for out in [-20.0, -12.0, -5.0, 5.0, 12.0, 20.0] {
        for (low, high) in [(-1.0, 0.4), (3.0, -2.0), (15.0, 9.0)] {
            let got = ln_orthant(seen, &[low, out, high], &[r[0], r[1], turn[0], turn[1]]);
            let (s1, s3) = ((1.0 - c[0] * c[0]).sqrt(), (1.0 - c[2] * c[2]).sqrt());
            let limits = [(low - c[0] * out) / s1, (high - c[2] * out) / s3];
            let given = ln_orthant(CHAIN, &limits, &[(c[1] - c[0] * c[2]) / (s1 * s3)]);
            let want = given - 0.5 * (out * out + (2.0 * std::f64::consts::PI).ln());
            println!("{out}, {low}, {high}: {:.1e}", 2.0 * (got - want));
            assert!((got - want).abs() <= 5e-7, "{out}, {low}, {high}: {got} against {want}");
        }
    }
}

/// Without turns the second process integrates out, whatever is observed.
#[test]
fn two_processes_without_turns_are_one() {
    let (z, r) = ([-0.4, 0.3, -1.5, -0.8, 1.2, -2.0], [0.4, 0.4, 0.7, 0.2, 0.9]);
    let rest: Vec<f64> = r.iter().copied().chain([0.0; 5]).collect();
    for observed in [0, 0b000001, 0b010010, 0b111000] {
        let two = ln_orthant(Structure::Recursion { observed, two: true }, &z, &rest);
        let one = ln_orthant(Structure::Recursion { observed, two: false }, &z, &r);
        println!("{observed:b}: {:.1e}", 2.0 * (two - one));
        assert!((two - one).abs() <= 1e-7, "{observed:b}: {two} against {one}");
    }
}

/// Two common parts against the nested integral of three rows, and with a quantified one.
#[test]
fn two_common_parts_match_the_general_integral() {
    for (b, t, r) in [
        ([-1.0, 0.4, -0.7], [0.2, 0.5, 1.1], 0.5f64),
        ([-4.0, -3.0, -3.5], [0.1, 0.05, 0.3], 0.9),
        ([0.5, 1.0, -0.2], [1.2, 0.1 + std::f64::consts::PI, 1.3], 0.3),
        // The rows' edges are sharp and off the top, where the curvature does not show them.
        ([1.0, 1.3, 0.8], [0.2, 0.3, 0.5], 0.97),
    ] {
        let cor = |i: usize, j: usize| r * f64::cos(t[i] - t[j]);
        let c = [cor(0, 1), cor(0, 2), cor(1, 2)];
        let rest = [t[0], t[1], t[2], r];
        let got = ln_orthant(Structure::TwoCommon { observed: 0 }, &b, &rest);
        let want = ln_orthant(Structure::Three, &b, &c);
        println!("two common parts: {:.1e}", 2.0 * (got - want));
        assert!((got - want).abs() <= 2.5e-7, "{b:?}: {got} against {want}");
        let got = ln_orthant(Structure::TwoCommon { observed: 0b010 }, &b, &rest);
        let sd = |c: f64| (1.0 - c * c).sqrt();
        let (s1, s3) = (sd(c[0]), sd(c[2]));
        let limits = [(b[0] - c[0] * b[1]) / s1, (b[2] - c[2] * b[1]) / s3];
        let given = ln_orthant(CHAIN, &limits, &[(c[1] - c[0] * c[2]) / (s1 * s3)]);
        let want = given - 0.5 * (b[1] * b[1] + (2.0 * std::f64::consts::PI).ln());
        assert!((got - want).abs() <= 2.5e-7, "{b:?}, seen: {got} against {want}");
    }
}

/// What one evaluation of each order costs (printed).
#[test]
fn the_cost_of_the_derivatives() {
    // One process, two, and three variables of any correlations.
    for (two, m) in [(0.0, 2usize), (3.0, 3), (0.0, 5), (0.0, 10), (1.0, 5), (1.0, 8)] {
        let mut x: Vec<f64> = (0..m).map(|i| -1.0 - 0.1 * i as f64).collect();
        x.extend(if two == 3.0 { vec![0.6, 0.36, 0.6] } else { vec![0.6; m - 1] });
        if two == 1.0 {
            x.extend(vec![0.1; m - 1]);
        }
        for (k, order) in (0..=2).flat_map(|k| [(k, 0.0), (k, 1.0)]) {
            let mut args = vec![k as f64, two, m as f64, 0.0, 0.0, x[0] + 1.0 - order, x[0] + 1.0];
            (0..=k).for_each(|_| args.extend(&x));
            let t = std::time::Instant::now();
            (0..20).for_each(|_| assert!(ln_orthant_tensor(&args)[0].is_finite()));
            println!("two {two}, m {m}, S_{k}, order {order}: {:.1?}", t.elapsed() / 20);
        }
    }
    for r in [0.9, 0.97, 0.99] {
        let x = [&[-1.0, 0.5, -1.2, -0.3, -1.4][..], &[r; 4], &[0.1; 4]].concat();
        let t = std::time::Instant::now();
        assert!(two_processes(5, 0, &x, true).0.is_finite());
        println!("grid, m 5, r {r}: {:.1?}", t.elapsed());
    }
}

/// The two forms of a chain of two processes, value and gradient, with observed rows between the
/// censored ones, in their middle and beside outliers.
#[test]
fn hermite_functions_match_the_grid() {
    let z = [1.0, -0.4, 0.3, -1.5, -0.8, 0.2, -2.0];
    let turn = [0.2, 0.15, 0.4, 0.2, 0.9, 0.15];
    let mut worst = [0.0f64; 2];
    for observed in [0u128, 0b0010011, 0b0101000] {
        for r in [0.05, 0.33, 0.6, 0.72] {
            for shift in [0.0, -6.0, 6.0, 15.0] {
                let mut x = z.to_vec();
                x[3] += shift;
                x.extend([r; 6]);
                x.extend(turn);
                let links = condition(7, observed, &x).links;
                assert!(links.iter().all(|l| degree(l) <= MOST_DEGREE), "the grid took it");
                let (v, by) = two_processes(7, observed, &x, true);
                let (want, want_by) = recursion(7, observed, true, &x, true);
                let gap = by.iter().zip(&want_by).map(|(a, b)| (a - b).abs() / (1.0 + b.abs()));
                let gap = gap.fold(0.0, |s: f64, g| if g.is_nan() { g } else { s.max(g) });
                println!("{observed:b}, r {r}, {shift}: {:.1e}, gradient {gap:.1e}", v - want);
                assert!((v - want).abs() < 1e-6 && gap < 1e-6);
                worst = [worst[0].max((v - want).abs()), worst[1].max(gap)];
            }
        }
    }
    println!("worst {:.1e}, gradient {:.1e}", worst[0], worst[1]);
}

/// A limit's matrix at the highest degrees, from no limit to a deep one.
#[test]
fn a_limits_matrix_is_its_integral() {
    let root: Vec<f64> = (0..=41).map(|k| (k as f64).sqrt()).collect();
    for (end, slope) in [(0.0, 0.0), (1.3, 0.0), (30.0, 0.0), (0.0, 1.5), (0.0, 4.5), (0.0, 6.0)] {
        let Limit(got) = Limit::new(end, slope, (40, 40), &root);
        let mut worst = 0.0f64;
        for (j, l) in [(0, 0), (3, 2), (17, 17), (40, 3), (40, 40), (25, 39)] {
            let low = -18.0;
            let high = f64::min(end, 18.0);
            let mut want = 0.0;
            for panel in 0..40 {
                let width = (high - low) / 40.0;
                for &[t, w] in legendre(20).iter() {
                    let x = low + width * (panel as f64 + t);
                    let psi = hermite_at(x, 40, &root);
                    want += w * width * psi[j] * psi[l] * (slope * x - 0.5 * x * x).exp();
                }
            }
            want /= (2.0 * std::f64::consts::PI).sqrt();
            let gap = (got[j][l] - want).abs();
            assert!(
                gap.is_finite() && gap < 1e-9,
                "end {end}, slope {slope}, {j}, {l}: {} {want}",
                got[j][l]
            );
            worst = worst.max(gap);
        }
        println!("limit {end}, slope {slope}: {worst:.1e}");
    }
}

/// Numbers in `[0, 1)` from a fixed start.
fn uniform(seed: u64) -> impl FnMut() -> f64 {
    let mut state = seed;
    move || {
        state = state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        (state >> 11) as f64 / (1u64 << 53) as f64
    }
}

/// The worst of `gaps`, a `NaN` not lost.
fn worst(gaps: &[f64]) -> f64 {
    gaps.iter().fold(0.0, |m: f64, &g| if g > m || g.is_nan() { g } else { m })
}

/// Three rows by [`Few`] against the recursion along a chain, and by [`common`] against [`Few`] at
/// equal correlations: strong correlations of either sign, one limit far deeper than the others.
/// Relative to `1 + |ln p|`.
/// Dies under: a range about the first limit where a later one is deeper (an error of .2 at 7 and
/// 0.9, of 80 at 9 and 0.97), and exponents taken from the first node (overflow near −1).
#[test]
fn few_rows_match_the_other_routines_far_out() {
    let mut u = uniform(1);
    let (mut chain, mut equal) = (Vec::new(), Vec::new());
    let near = [([0.0, -7.0, 1.0], [0.9, 0.5]), ([-1.0, -0.5, -9.0], [0.6, 0.97])];
    let far = |u: &mut dyn FnMut() -> f64| {
        [0; 3].map(|_| if u() < 0.4 { -9.0 * u() } else { 3.0 * u() - 1.0 })
    };
    let drawn: Vec<([f64; 3], [f64; 2])> =
        (0..150).map(|_| (far(&mut u), [0; 2].map(|_| 1.94 * u() - 0.97))).collect();
    for (b, [r, s]) in near.into_iter().chain(drawn) {
        let three = ln_orthant(Structure::Three, &b, &[r, r * s, s]);
        let by_chain = recursion(3, 0, false, &[b[0], b[1], b[2], r, s], false).0;
        let gap = (three - by_chain).abs() / (1.0 + by_chain.abs());
        if !(gap < 1e-7) {
            println!("{b:.2?}, {r:.3}, {s:.3}: {three} against {by_chain}");
        }
        chain.push(gap);
        let r = r.abs();
        let by_common = common(&b, None, r, 0, false).0;
        let three = ln_orthant(Structure::Three, &b, &[r; 3]);
        let gap = (three - by_common).abs() / (1.0 + three.abs());
        if !(gap < 1e-7) {
            println!("equal {b:.2?}, {r:.3}: {by_common} against {three}");
        }
        equal.push(gap);
    }
    println!("chain {:.1e}, equal {:.1e}", worst(&chain), worst(&equal));
    assert!(worst(&chain) < 1e-6 && worst(&equal) < 1e-6);
}

/// Values and gradients of every routine at correlations up to ±0.995 and limits up to 40 and, as
/// a proportional error gives them at a prediction near zero, up to 1e12: a number or `NaN`, never
/// infinite, and every walk ends.
#[test]
fn wild_arguments_end_in_a_number_or_nan() {
    let mut u = uniform(2);
    let (mut nans, mut calls) = (0, 0);
    let clock = std::time::Instant::now();
    for round in 0..400 {
        let far = if round % 4 == 0 { 10f64.powf(12.0 * u()) } else { 40.0 };
        let m = 2 + round % 4;
        let b: Vec<f64> = (0..m).map(|_| far * (2.0 * u() - 1.0)).collect();
        let r: Vec<f64> = (0..m).map(|_| 1.99 * u() - 0.995).collect();
        let turn: Vec<f64> = (0..m).map(|_| 6.0 * u() - 3.0).collect();
        let observed = (u() * (1u64 << m) as f64) as u128 & !1;
        let mut args = vec![
            (Structure::Common, vec![r[0].abs()]),
            (Structure::TwoCommon { observed }, [&turn[..], &[r[0].abs()]].concat()),
            (CHAIN, r[1..].to_vec()),
            (Structure::Recursion { observed, two: true }, [&r[1..], &turn[1..]].concat()),
        ];
        if m == 3 {
            args.push((Structure::Three, vec![r[0], r[0] * r[1], r[1]]));
        }
        // Correlations next to 1: an end, whatever it is.
        let next = 1.0 - 10f64.powf(-3.0 - 6.0 * u());
        args.push((Structure::Common, vec![next]));
        args.push((Structure::TwoCommon { observed }, [&turn[..], &[next]].concat()));
        for (structure, rest) in args {
            let (v, by) = ln_orthant_gradient(structure, &b, &rest);
            assert!(!v.is_infinite(), "{structure:?}, {b:?}, {rest:?}: {v}");
            assert!(!by.iter().any(|g| g.is_infinite()), "{structure:?}, {b:?}, {rest:?}: {by:?}");
            calls += 1;
            nans += usize::from(v.is_nan() && far <= 40.0 && rest.iter().all(|r| *r < 0.999));
        }
    }
    println!("{calls} calls, {nans} NaN within 40, {:.1?}", clock.elapsed());
}
