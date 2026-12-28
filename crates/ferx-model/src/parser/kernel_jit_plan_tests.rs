//! Compiled plans against derivatives derived independently, by hand, in `f64` (no finite
//! differences): the recording type's linear solve (values factored at run time, derivatives by
//! refinement against that factorization) and its steady-state call (the implicit function
//! theorem), each to second order in η.
use super::*;
use crate::sens::num::vm::VmArith;
use crate::sens::num::PkNum;

/// `reset()` forgets every unregistered plan, bad mark and template — every test's, not only its
/// caller's. The tests here assert on those tables across several steps, so a `reset()` on
/// another thread between two of them reads as a lost entry: `a_bad_mark_outlives_…` saw its
/// mark vanish in about one run in seven of the ferx-model lib tests (#3041). The two tests that
/// call `reset()` hold this exclusively; every other test in this file holds it shared.
static RESETS: std::sync::RwLock<()> = std::sync::RwLock::new(());

fn resets_shared() -> std::sync::RwLockReadGuard<'static, ()> {
    RESETS.read().unwrap_or_else(std::sync::PoisonError::into_inner)
}

fn resets_exclusive() -> std::sync::RwLockWriteGuard<'static, ()> {
    RESETS.write().unwrap_or_else(std::sync::PoisonError::into_inner)
}

/// The second-order layout over 2 η: value, `∂_0`, `∂_1`, `∂²_00`, `∂²_10`, `∂²_11`.
fn l2() -> Layout {
    Layout { n: 2, m: 3, th: false, wide: false, tan: 0 }
}

/// Record `f` over 2 η, build its plan, run it at `l2` at `eta`: each output's 6 lanes.
fn run2(f: impl Fn(&[Tr]) -> Vec<Tr>, record_at: [f64; 2], eta: [f64; 2]) -> Vec<[f64; 6]> {
    let _rec = begin();
    let et: Vec<Tr> = (0..2).map(|k| Tr::eta(k, record_at[k])).collect();
    let y = f(&et);
    let rec = end(Some(y.iter().map(|v| v.reg()).collect())).expect("records");
    let plan = rec.plan(l2(), 2, 0).expect("plans");
    let l = l2().lanes();
    let mut u = vec![0.0; 2 * l];
    for k in 0..2 {
        u[k * l] = eta[k];
        u[k * l + 1 + k] = 1.0;
    }
    let mut du = vec![0.0; (y.len() + 1) * l];
    plan.forward_layout(l2(), &u, &[], &mut du).expect("runs");
    assert_eq!(du[y.len() * l], 1.0, "the plan's checks hold at {eta:?}");
    (0..y.len()).map(|j| std::array::from_fn(|c| du[j * l + c])).collect()
}

fn close(got: f64, want: f64, what: &str) {
    assert!(got.is_finite() && want.is_finite(), "{what}: {got} vs {want}");
    let rel = (got - want).abs() / (1.0 + want.abs());
    assert!(rel < 1e-12, "{what}: {got} vs {want} (rel {rel:e})");
}

/// `A(η)·x = b(η)`, 3×3, its first column small in the first row (so the solve pivots) and
/// the pivot row changing between the recording point and the evaluation point.
#[test]
fn a_recorded_linear_solve_is_exact_to_second_order_across_pivot_changes() {
    let _resets = resets_shared();
    // A(η): entries affine and bilinear in η, so A′ and A″ are exact by hand.
    let a_of = |e: [f64; 2]| -> ([f64; 9], [[f64; 9]; 2], [[[f64; 9]; 2]; 2]) {
        let a = [
            1e-3 + e[0],
            2.0,
            1.0, //
            0.5,
            1.0 + e[1],
            -1.0, //
            2.0 + e[0] * e[1],
            0.25,
            3.0,
        ];
        let mut d = [[0.0; 9]; 2];
        d[0][0] = 1.0;
        d[1][4] = 1.0;
        d[0][6] = e[1];
        d[1][6] = e[0];
        let mut dd = [[[0.0; 9]; 2]; 2];
        dd[0][1][6] = 1.0;
        dd[1][0][6] = 1.0;
        (a, d, dd)
    };
    let b_of = |e: [f64; 2]| -> ([f64; 3], [[f64; 3]; 2], [[[f64; 3]; 2]; 2]) {
        let b = [1.0 + e[0] * e[0], e[1], 2.0];
        let mut d = [[0.0; 3]; 2];
        d[0][0] = 2.0 * e[0];
        d[1][1] = 1.0;
        let mut dd = [[[0.0; 3]; 2]; 2];
        dd[0][0][0] = 2.0;
        (b, d, dd)
    };
    let f = |e: &[Tr]| -> Vec<Tr> {
        let k = |c: f64| Tr::from_f64(c);
        let a = [
            k(1e-3) + e[0],
            k(2.0),
            k(1.0),
            k(0.5),
            k(1.0) + e[1],
            k(-1.0),
            k(2.0) + e[0] * e[1],
            k(0.25),
            k(3.0),
        ];
        let b = [k(1.0) + e[0] * e[0], e[1], k(2.0)];
        crate::sens::linsolve::solve_linear_system_g(&a, &b, 3).expect("nonsingular")
    };
    // Recorded where row 2 pivots first; evaluated where row 0 does as well.
    for eta in [[0.1, -0.2], [3.0, 0.5]] {
        let got = run2(f, [0.1, -0.2], eta);
        let (a, da, dda) = a_of(eta);
        let (b, db, ddb) = b_of(eta);
        let am = nalgebra::Matrix3::from_row_slice(&a);
        let inv = am.try_inverse().expect("nonsingular");
        let mv =
            |m: &[f64; 9], v: &nalgebra::Vector3<f64>| nalgebra::Matrix3::from_row_slice(m) * v;
        let x = inv * nalgebra::Vector3::from_row_slice(&b);
        let dx: Vec<nalgebra::Vector3<f64>> = (0..2)
            .map(|k| inv * (nalgebra::Vector3::from_row_slice(&db[k]) - mv(&da[k], &x)))
            .collect();
        // x_kl = A⁻¹(b_kl − A_kl·x − A_k·x_l − A_l·x_k).
        let ddx = |k: usize, l: usize| {
            inv * (nalgebra::Vector3::from_row_slice(&ddb[k][l])
                - mv(&dda[k][l], &x)
                - mv(&da[k], &dx[l])
                - mv(&da[l], &dx[k]))
        };
        for i in 0..3 {
            let what = |c: &str| format!("x[{i}] {c} at {eta:?}");
            close(got[i][0], x[i], &what("value"));
            close(got[i][1], dx[0][i], &what("∂0"));
            close(got[i][2], dx[1][i], &what("∂1"));
            close(got[i][3], ddx(0, 0)[i], &what("∂00"));
            close(got[i][4], ddx(1, 0)[i], &what("∂10"));
            close(got[i][5], ddx(1, 1)[i], &what("∂11"));
        }
    }
}

/// `u = P(u, η)`, `P_i = 0.3·e^{−u_i} + 0.1·u_{1−i} + c_i(η)`: a contraction whose fixed point
/// the call finds at run time (Picard on the values) and differentiates implicitly. Oracle:
/// `F(u, η) = u − P(u, η) = 0`, `F_u·u′ = c′`, `F_u·u″_kl = c_kl − F_uu[u_k, u_l]`, with
/// `F_u = I + diag(0.3e^{−u}) − 0.1·swap` and `F_uu` the diagonal `−0.3e^{−u}` terms.
#[test]
fn a_recorded_fixed_point_has_its_implicit_derivatives_to_second_order() {
    let _resets = resets_shared();
    let c_of = |e: [f64; 2]| -> ([f64; 2], [[f64; 2]; 2], [[[f64; 2]; 2]; 2]) {
        let c = [e[0] * e[0] + 2.0 * e[1], e[0] * e[1] - 0.5];
        let d = [[2.0 * e[0], e[1]], [2.0, e[0]]];
        let mut dd = [[[0.0; 2]; 2]; 2];
        dd[0][0][0] = 2.0;
        dd[0][1][1] = 1.0;
        dd[1][0][1] = 1.0;
        (c, d, dd)
    };
    let f = |e: &[Tr]| -> Vec<Tr> {
        let k = |c: f64| Tr::from_f64(c);
        let c = [e[0] * e[0] + k(2.0) * e[1], e[0] * e[1] - k(0.5)];
        let p = |u: &[Tr]| -> Option<Vec<Tr>> {
            Some((0..2).map(|i| k(0.3) * (-u[i]).exp() + k(0.1) * u[1 - i] + c[i]).collect())
        };
        let solve: Box<SolveFn> = Box::new(|maps| {
            let mut u = vec![0.0; 2];
            for _ in 0..200 {
                let v = maps[0](&u)?;
                let done = v.iter().zip(&u).all(|(a, b)| (a - b).abs() <= 1e-15 * (1.0 + a.abs()));
                u = v;
                if done {
                    break;
                }
            }
            Some((u, Found::Fixed(0)))
        });
        let maps: [&dyn Fn(&[Tr]) -> Option<Vec<Tr>>; 1] = [&p];
        record_fixed(2, &[], &[0.0, 0.0], &maps, solve).expect("records")
    };
    for eta in [[0.2, 0.1], [0.4, -0.3]] {
        let got = run2(f, [0.2, 0.1], eta);
        let (c, dc, ddc) = c_of(eta);
        // The value: Picard to convergence, as the call's search.
        let mut u = [0.0; 2];
        for _ in 0..200 {
            u = std::array::from_fn(|i| 0.3 * (-u[i]).exp() + 0.1 * u[1 - i] + c[i]);
        }
        let g = [0.3 * (-u[0]).exp(), 0.3 * (-u[1]).exp()];
        let fu = nalgebra::Matrix2::new(1.0 + g[0], -0.1, -0.1, 1.0 + g[1]);
        let fi = fu.try_inverse().expect("regular");
        let du: Vec<nalgebra::Vector2<f64>> =
            (0..2).map(|k| fi * nalgebra::Vector2::new(dc[k][0], dc[k][1])).collect();
        // F_uu[a, b]_i = −0.3e^{−u_i}·a_i·b_i.
        let ddu = |k: usize, l: usize| {
            let rhs = nalgebra::Vector2::new(
                ddc[k][l][0] + g[0] * du[k][0] * du[l][0],
                ddc[k][l][1] + g[1] * du[k][1] * du[l][1],
            );
            fi * rhs
        };
        for i in 0..2 {
            let what = |s: &str| format!("u[{i}] {s} at {eta:?}");
            close(got[i][0], u[i], &what("value"));
            close(got[i][1], du[0][i], &what("∂0"));
            close(got[i][2], du[1][i], &what("∂1"));
            close(got[i][3], ddu(0, 0)[i], &what("∂00"));
            close(got[i][4], ddu(1, 0)[i], &what("∂10"));
            close(got[i][5], ddu(1, 1)[i], &what("∂11"));
        }
    }
}

/// `exp(A)` by scaling and squaring with the squarings a run-time repeat call: `A` diagonal
/// with a norm that needs several squarings, its count different at the evaluation point from
/// the recording's. Oracle: `∂ e^{a} = a′e^{a}`, `∂² e^{a} = (a″ + a′a′)e^{a}`, per entry.
#[test]
fn a_recorded_matrix_exponential_squares_as_often_as_the_values_ask() {
    let _resets = resets_shared();
    // a = −4η₀² − 6, d = −3η₀η₁ − 5: ‖A‖ ≈ 10–40, two to four squarings.
    let f = |e: &[Tr]| -> Vec<Tr> {
        let k = |c: f64| Tr::from_f64(c);
        let a = [k(-4.0) * e[0] * e[0] - k(6.0), k(0.0), k(0.0), k(-3.0) * e[0] * e[1] - k(5.0)];
        let p = crate::ode::linear::expm_g(&a, 2).expect("exponentiates");
        vec![p[0], p[3]]
    };
    for eta in [[0.3, 0.2], [1.5, 1.8]] {
        let got = run2(f, [0.3, 0.2], eta);
        let parts = [
            (-4.0 * eta[0] * eta[0] - 6.0, [-8.0 * eta[0], 0.0], [[-8.0, 0.0], [0.0, 0.0]]),
            (
                -3.0 * eta[0] * eta[1] - 5.0,
                [-3.0 * eta[1], -3.0 * eta[0]],
                [[0.0, -3.0], [-3.0, 0.0]],
            ),
        ];
        for (i, (a, d, dd)) in parts.iter().enumerate() {
            let e = a.exp();
            let what = |s: &str| format!("exp[{i}] {s} at {eta:?}");
            let rel = |g: f64, w: f64, s: &str| {
                assert!(g.is_finite() && w.is_finite(), "{}", what(s));
                assert!((g - w).abs() <= 1e-13 * w.abs().max(1e-300), "{}: {g} vs {w}", what(s));
            };
            rel(got[i][0], e, "value");
            rel(got[i][1], d[0] * e, "∂0");
            rel(got[i][2], d[1] * e, "∂1");
            rel(got[i][3], (dd[0][0] + d[0] * d[0]) * e, "∂00");
            rel(got[i][4], (dd[1][0] + d[1] * d[0]) * e, "∂10");
            rel(got[i][5], (dd[1][1] + d[1] * d[1]) * e, "∂11");
        }
    }
}

/// The reverse of `f`'s plan at the first-order layout, per output seeded on its value: the
/// η-gradient each reverse returns, which must be the forward's first-order lanes (a call's
/// sub-plans reverse inside the outer reverse — re-entrant).
fn rev_grads(f: impl Fn(&[Tr]) -> Vec<Tr>, record_at: [f64; 2], eta: [f64; 2]) -> Vec<[f64; 2]> {
    let _rec = begin();
    let et: Vec<Tr> = (0..2).map(|k| Tr::eta(k, record_at[k])).collect();
    let y = f(&et);
    let rec = end(Some(y.iter().map(|v| v.reg()).collect())).expect("records");
    let l1 = Layout { n: 2, m: 0, th: false, wide: false, tan: 0 };
    let plan = rec.plan(l1, 2, 0).expect("plans");
    let l = l1.lanes();
    let mut u = vec![0.0; 2 * l];
    for k in 0..2 {
        u[k * l] = eta[k];
        u[k * l + 1 + k] = 1.0;
    }
    let fwd = plan.forward_kept(l1, &u, &[]).expect("runs");
    (0..y.len())
        .map(|j| {
            let mut du_bar = vec![0.0; y.len() * l];
            du_bar[j * l] = 1.0;
            let mut ub = vec![0.0; 2 * l];
            assert!(plan.reverse_from(&fwd, l1, 1, &mut ub, &mut [], &du_bar), "reverses");
            [ub[0], ub[l]]
        })
        .collect()
}

/// `exp` of a 2×2 matrix in η, large enough to need squarings: the Padé solve and the repeat call.
fn case_expm(e: &[Tr]) -> Vec<Tr> {
    let k = |c: f64| Tr::from_f64(c);
    let a = [k(-4.0) * e[0] * e[0] - k(6.0), k(0.5) * e[1], k(0.0), k(-3.0) * e[0] * e[1] - k(5.0)];
    crate::ode::linear::expm_g(&a, 2).expect("exponentiates")
}

/// The fixed point of a contraction whose constant term depends on η: the fixed-point call.
fn case_fixed(e: &[Tr]) -> Vec<Tr> {
    let k = |c: f64| Tr::from_f64(c);
    let c = [e[0] * e[0] + k(2.0) * e[1], e[0] * e[1] - k(0.5)];
    let p = |u: &[Tr]| -> Option<Vec<Tr>> {
        Some((0..2).map(|i| k(0.3) * (-u[i]).exp() + k(0.1) * u[1 - i] + c[i]).collect())
    };
    let solve: Box<SolveFn> = Box::new(|maps| {
        let mut u = vec![0.0; 2];
        for _ in 0..200 {
            u = maps[0](&u)?;
        }
        Some((u, Found::Fixed(0)))
    });
    let maps: [&dyn Fn(&[Tr]) -> Option<Vec<Tr>>; 1] = [&p];
    record_fixed(2, &[], &[0.0, 0.0], &maps, solve).expect("records")
}

/// A 2×2 solve with `A` and `b` in η: the recorded LU solve.
fn case_solve(e: &[Tr]) -> Vec<Tr> {
    let k = |c: f64| Tr::from_f64(c);
    let a = [k(1e-3) + e[0], k(2.0), k(0.5), k(1.0) + e[1]];
    let b = [k(1.0) + e[0] * e[1], e[1]];
    crate::sens::linsolve::solve_linear_system_g(&a, &b, 2).expect("nonsingular")
}

/// The flagged factorization of a matrix with two blocks, `[c0]` and the 2×2 `[c1, 1; 1, 2]`
/// coupled below it, where one is singular at the evaluation point and not at the recording's
/// (and the other way round): the verdict is the matrix's own, the regular solve is exact, and
/// a singular one leaves finite values — a Rosenbrock attempt rejected on the flag reads them.
#[test]
fn a_singular_block_is_flagged_and_leaves_finite_values() {
    use crate::sens::linsolve::{lu_factor_flag_g, lu_piv_len, lu_solve_in_place_g};
    let _resets = resets_shared();
    let f = |e: &[Tr]| -> Vec<Tr> {
        let k = |c: f64| Tr::from_f64(c);
        let mut m = [e[0], k(0.0), k(0.0), k(3.0), e[1], k(1.0), k(4.0), k(1.0), k(2.0)];
        let mut piv = vec![k(0.0); lu_piv_len::<Tr>(3)];
        let ok = lu_factor_flag_g(&mut m, &mut piv, 3, &[]);
        let mut x = [k(1.0), k(2.0), k(3.0)];
        lu_solve_in_place_g(&m, &piv, 3, &mut x);
        vec![ok, x[0], x[1], x[2]]
    };
    let regular = [0.5, 3.0];
    for (at, eta, ok) in [
        (regular, [0.25, 2.0], 1.0),
        (regular, [0.0, 3.0], 0.0),
        (regular, [0.5, 0.5], 0.0),
        ([0.0, 3.0], regular, 1.0),
        ([0.5, 0.5], regular, 1.0),
    ] {
        let got = run2(f, at, eta);
        assert_eq!(got[0][0], ok, "recorded at {at:?}, run at {eta:?}");
        assert!(got.iter().flatten().all(|x| x.is_finite()), "at {eta:?}: {got:?}");
        if ok == 1.0 {
            let a = nalgebra::Matrix3::new(eta[0], 0.0, 0.0, 3.0, eta[1], 1.0, 4.0, 1.0, 2.0);
            let inv = a.try_inverse().expect("regular");
            let x = inv * nalgebra::Vector3::new(1.0, 2.0, 3.0);
            for i in 0..3 {
                close(got[1 + i][0], x[i], &format!("x[{i}] at {eta:?}"));
                // ∂x/∂a_kk = −A⁻¹e_k·x_k.
                for k in 0..2 {
                    close(got[1 + i][1 + k], -inv[(i, k)] * x[k], &format!("∂{k} x[{i}]"));
                }
            }
        }
    }
}

type Case = (&'static str, fn(&[Tr]) -> Vec<Tr>);
const CASES: [Case; 3] = [("expm", case_expm), ("fixed point", case_fixed), ("solve", case_solve)];

/// Every call kind's reverse (the fixed point's transposed steps, the repeat call's walk back,
/// the recorded solve's refinement) against its own forward's first-order lanes.
#[test]
fn every_call_kind_reverses_to_its_forward_derivatives() {
    let _resets = resets_shared();
    for (name, f) in CASES {
        for eta in [[0.3, 0.2], [1.2, 0.9]] {
            let fw = run2(f, [0.3, 0.2], eta);
            let rv = rev_grads(f, [0.3, 0.2], eta);
            for (j, (a, b)) in fw.iter().zip(&rv).enumerate() {
                for k in 0..2 {
                    close(b[k], a[1 + k], &format!("{name} out {j} ∂{k} at {eta:?}"));
                }
            }
        }
    }
}

/// Each call kind's reverse seeded on a second-order lane — a third derivative, the order the
/// θ-adjoint of a Laplace / non-Gaussian term reads — against the forward tangent of that lane
/// (a different mechanism: no reverse, so nothing it holds fixed), and the two orders of
/// differentiation against each other (`∂³` is symmetric). A refinement or Newton step under a
/// reverse leaves an error one order past the steps the forward needs (the factorization it
/// holds fixed moves with η and θ), so with only the forward's steps the checks fail —
/// measured rel 7.3e-3 on the expm's Padé solve, 6.5e-3 on the fixed point (#2786: the CTMM
/// outer gradient was 1.4e-2 off). The scalar case worked by hand: two steps give 0.534 where
/// the exact `x‴/2` is 1.2594, three give it to rounding.
#[test]
fn every_call_kind_reverses_exactly_from_second_order_lanes() {
    let _resets = resets_shared();
    let l2t = Layout { tan: 1, ..l2() };
    let (l, lt) = (l2().lanes(), l2t.lanes());
    // `∂²` lane of the pair `(k, m)`, `k ≥ m`: payload order 00, 10, 11.
    let h = |k: usize, m: usize| 3 + k * (k + 1) / 2 + m;
    for (name, f) in CASES {
        let _rec = begin();
        let et: Vec<Tr> = (0..2).map(|k| Tr::eta(k, [0.3, 0.2][k])).collect();
        let y = f(&et);
        let rec = end(Some(y.iter().map(|v| v.reg()).collect())).expect("records");
        let plan = rec.plan(l2(), 2, 0).expect("plans");
        for eta in [[0.3, 0.2], [1.2, 0.9]] {
            // The reverse: per output and second-order lane, `∂/∂η_d` of that lane.
            let mut u = vec![0.0; 2 * l];
            for k in 0..2 {
                u[k * l] = eta[k];
                u[k * l + 1 + k] = 1.0;
            }
            let fwd = plan.forward_kept(l2(), &u, &[]).expect("runs");
            let third_rev = |j: usize, k: usize, m: usize| -> [f64; 2] {
                let mut du_bar = vec![0.0; y.len() * l];
                du_bar[j * l + h(k, m)] = 1.0;
                let mut ub = vec![0.0; 2 * l];
                assert!(plan.reverse_from(&fwd, l2(), 1, &mut ub, &mut [], &du_bar), "reverses");
                [ub[0], ub[l]]
            };
            for d in 0..2 {
                // The forward tangent along `η_d` of every lane.
                let mut ut = vec![0.0; 2 * lt];
                for k in 0..2 {
                    ut[k * lt] = eta[k];
                    ut[k * lt + 1 + k] = 1.0;
                    ut[k * lt + l] = if k == d { 1.0 } else { 0.0 };
                }
                let mut du = vec![0.0; (y.len() + 1) * lt];
                plan.forward_layout(l2t, &ut, &[], &mut du).expect("runs");
                for j in 0..y.len() {
                    for k in 0..2 {
                        for m in 0..=k {
                            let want = du[j * lt + l + h(k, m)];
                            let got = third_rev(j, k, m)[d];
                            close(got, want, &format!("{name} out {j} ∂³/∂{k}∂{m}∂{d} at {eta:?}"));
                        }
                    }
                }
            }
            for j in 0..y.len() {
                // ∂³/∂0∂0∂1 two ways, and ∂³/∂1∂1∂0.
                close(third_rev(j, 0, 0)[1], third_rev(j, 1, 0)[0], &format!("{name} out {j} 001"));
                close(third_rev(j, 1, 1)[0], third_rev(j, 1, 0)[1], &format!("{name} out {j} 110"));
            }
        }
    }
}

/// [`case_fixed`] with a third coordinate every map leaves where it is (`P_2(u) = u_2`, as a
/// steady-state run-in holds a hazard accumulator): `I − J` is singular in it, so the call
/// solves over the other two and the held one keeps the search's value with no derivative.
fn case_fixed_held(e: &[Tr]) -> Vec<Tr> {
    let k = |c: f64| Tr::from_f64(c);
    let c = [e[0] * e[0] + k(2.0) * e[1], e[0] * e[1] - k(0.5)];
    let p = |u: &[Tr]| -> Option<Vec<Tr>> {
        let mut y: Vec<Tr> =
            (0..2).map(|i| k(0.3) * (-u[i]).exp() + k(0.1) * u[1 - i] + c[i]).collect();
        y.push(u[2]);
        Some(y)
    };
    let solve: Box<SolveFn> = Box::new(|maps| {
        let mut u = vec![0.0; 3];
        for _ in 0..200 {
            u = maps[0](&u)?;
        }
        Some((u, Found::Fixed(0)))
    });
    let maps: [&dyn Fn(&[Tr]) -> Option<Vec<Tr>>; 1] = [&p];
    record_fixed(3, &[2], &[0.0, 0.0, 0.0], &maps, solve).expect("records")
}

/// A held coordinate leaves the others' implicit derivatives as they are without it — to
/// second order, and in the reverse — and is itself a constant: before `held`, `I − J` was
/// singular there and the call failed at every derivative layout.
#[test]
fn a_held_coordinate_is_a_constant_of_the_fixed_point() {
    let _resets = resets_shared();
    for eta in [[0.3, 0.2], [1.2, 0.9]] {
        let want = run2(case_fixed, [0.3, 0.2], eta);
        let got = run2(case_fixed_held, [0.3, 0.2], eta);
        for j in 0..2 {
            for c in 0..6 {
                close(got[j][c], want[j][c], &format!("out {j} lane {c} at {eta:?}"));
            }
        }
        assert_eq!(got[2], [0.0; 6], "the held coordinate at {eta:?}");
        let rw = rev_grads(case_fixed, [0.3, 0.2], eta);
        let rg = rev_grads(case_fixed_held, [0.3, 0.2], eta);
        for j in 0..2 {
            for k in 0..2 {
                close(rg[j][k], rw[j][k], &format!("reverse out {j} ∂{k} at {eta:?}"));
            }
        }
        assert_eq!(rg[2], [0.0; 2], "the held coordinate's reverse at {eta:?}");
    }
}

/// A plan is the recording of one integrator: the same model at the same address keys apart
/// when its solver options change (method, tolerance), or a fit under Rodas5P replays the
/// plan recorded under RK45 and returns RK45's trajectory (found on #2786 as a 4e-7 gap
/// between the plan's θ-adjoint and a forward dual on a Rodas5P case run after an RK45 one).
#[test]
fn the_solver_options_key_a_plan() {
    let _resets = resets_shared();
    let mut model = crate::parser::model_parser::parse_model_string(
        "[parameters]\n  theta TVCL(4.0, 0.1, 100.0)\n  theta TVV(30.0, 1.0, 500.0)\n  \
         omega ETA_CL ~ 0.09\n  sigma PROP ~ 0.01\n[individual_parameters]\n  \
         CL = TVCL * exp(ETA_CL)\n  V = TVV\n[structural_model]\n  \
         ode(states=[central])\n[odes]\n  d/dt(central) = -(CL/V) * central\n\
         [scaling]\n  y = central / V\n[error_model]\n  DV ~ proportional(PROP)\n",
    )
    .expect("parses");
    let subject = crate::types::Subject::default();
    let key = |m: &crate::types::CompiledModel| SubjectKey::new(m, &subject, 1, 2);
    let rk45 = key(&model);
    fn opts(m: &mut crate::types::CompiledModel) -> &mut crate::ode::solver::OdeSolverOptions {
        &mut m.ode_spec.as_mut().expect("an ODE model").solver_opts
    }
    opts(&mut model).method = crate::ode::solver::OdeMethod::Rodas5P;
    let rodas = key(&model);
    assert_ne!(rk45, rodas, "the method keys the plan");
    let reltol = opts(&mut model).reltol;
    opts(&mut model).reltol = reltol * 0.1;
    assert_ne!(rodas, key(&model), "the tolerance keys the plan");
    opts(&mut model).reltol = reltol;
    assert_eq!(rodas, key(&model), "the same options, the same key");
}

/// More than 62 η: the direction masks spill past one word, and the first-order η-gradient of
/// `Σ c_k·η_k²` and `Π (1 + 0.01·η_k)` is still exact at every η (the ones past 62 included).
#[test]
fn a_recording_over_70_eta_plans_and_has_its_first_order_gradient() {
    let _resets = resets_shared();
    const N: usize = 70;
    let l1 = Layout { n: N as u16, m: 0, th: false, wide: false, tan: 0 };
    let eta: Vec<f64> = (0..N).map(|k| 0.1 + 0.01 * k as f64).collect();
    let c: Vec<f64> = (0..N).map(|k| 1.0 + 0.1 * k as f64).collect();
    let _rec = begin();
    let et: Vec<Tr> = (0..N).map(|k| Tr::eta(k, eta[k])).collect();
    let mut sum = Tr::k(0.0);
    let mut prod = Tr::k(1.0);
    for k in 0..N {
        sum = sum + Tr::k(c[k]) * et[k] * et[k];
        prod = prod * (Tr::k(1.0) + Tr::k(0.01) * et[k]);
    }
    let rec = end(Some(vec![sum.reg(), prod.reg()])).expect("records");
    let plan = rec.plan(l1, N, 0).expect("plans past 62 η");
    let l = l1.lanes();
    let mut u = vec![0.0; N * l];
    for k in 0..N {
        u[k * l] = eta[k];
        u[k * l + 1 + k] = 1.0;
    }
    let mut du = vec![0.0; 3 * l];
    plan.forward_layout(l1, &u, &[], &mut du).expect("runs");
    assert_eq!(du[2 * l], 1.0, "the plan's checks hold");
    let p: f64 = eta.iter().map(|e| 1.0 + 0.01 * e).product();
    close(du[0], (0..N).map(|k| c[k] * eta[k] * eta[k]).sum(), "sum");
    close(du[l], p, "prod");
    for j in 0..N {
        close(du[1 + j], 2.0 * c[j] * eta[j], &format!("d sum/d eta {j}"));
        close(du[l + 1 + j], 0.01 * p / (1.0 + 0.01 * eta[j]), &format!("d prod/d eta {j}"));
    }
}

#[test]
fn dir_mask_ops_match_the_single_word_algebra_and_spill_past_it() {
    let _resets = resets_shared();
    let (a, b) = (DirMask::eta(2), DirMask::eta(70));
    let u = a.clone() | &b;
    assert!(u.has(2) && u.has(70) && !u.has(3) && !u.has(69) && !u.has(200));
    assert!(u.any_below(71) && !u.any_below(2) && !b.any_below(70) && b.any_below(71));
    assert!(DirMask::FREE.no_dirs() && !DirMask::FREE.any_below(100) && !u.no_dirs());
    assert!(DirMask::ALL.has(500) && DirMask::ALL.any_below(1) && !DirMask::NONE.any_below(1));
    assert_eq!(&u & &DirMask::ALL, u);
    assert_eq!(&a & &b, DirMask::FREE);
    assert_eq!(&u & &DirMask::NONE, DirMask::NONE);
    assert_eq!(DirMask::NONE | &DirMask::FREE, DirMask::FREE);
}

/// A plan over 2 η (`η₀²`), for the variant-list tests.
fn square_plan() -> Entry {
    let _rec = begin();
    let et: Vec<Tr> = (0..2).map(|k| Tr::eta(k, 1.0)).collect();
    let rec = end(Some(vec![(et[0] * et[0]).reg()])).expect("records");
    Arc::new(rec.plan(l2(), 2, 0).expect("plans"))
}

/// A forward stops at the first chunk whose guard fails: three chunks, the guard (`η₀² > 1`)
/// decided in the first, and the point on the other side of it runs that chunk alone.
#[test]
fn a_failed_guard_stops_the_forward_at_its_chunk() {
    let _resets = resets_shared();
    let _rec = begin();
    let e: Vec<Tr> = (0..2).map(|k| Tr::eta(k, [2.0, 1.0][k])).collect();
    let a = e[0] * e[0];
    assert!(a.br_cmp_c(crate::sens::num::BranchCmp::Gt, 1.0));
    Tr::chunk_mark();
    let b = e[1] * e[1] * e[0];
    Tr::chunk_mark();
    let c = b * e[1] + a;
    let rec = end(Some(vec![c.reg()])).expect("records");
    let plan = rec.plan(l2(), 2, 0).expect("plans");
    assert_eq!(plan.calls.len(), 3, "one call per chunk");
    let l = l2().lanes();
    let run = |eta: [f64; 2]| {
        let mut u = vec![0.0; 2 * l];
        for k in 0..2 {
            u[k * l] = eta[k];
            u[k * l + 1 + k] = 1.0;
        }
        let mut du = vec![0.0; 2 * l];
        CALLS_RUN.with(|n| n.set(0));
        let f = plan.forward_layout(l2(), &u, &[], &mut du).expect("runs");
        (CALLS_RUN.with(|n| n.get()), du[l], f)
    };
    let (ran, guard, _) = run([2.0, 1.5]);
    assert_eq!((ran, guard), (3, 1.0), "the guard holds: every call runs");
    let (ran, guard, f) = run([0.5, 1.5]);
    assert_eq!((ran, guard), (1, 0.0), "the guard fails in the first call");
    assert!(!plan.kept_guard(&f));
}

/// Variants are tried most recently serving first.
#[test]
fn variants_are_tried_most_recent_first() {
    let _resets = resets_shared();
    let mut v = Variants::default();
    for _ in 0..3 {
        v = v.with(square_plan());
    }
    let order = |v: &Variants| v.order().map(|(i, _)| i).collect::<Vec<_>>();
    assert_eq!(order(&v), [2, 0, 1], "the newest first");
    v.hit(0);
    assert_eq!(order(&v), [0, 1, 2]);
    v.hit(1);
    assert_eq!(order(&v), [1, 2, 0]);
}

/// Past `MAX_VARIANTS` the oldest variant goes unless it served last; then the next oldest.
#[test]
fn a_full_variant_list_keeps_the_one_that_served_last() {
    let _resets = resets_shared();
    let first = square_plan();
    let mut v = Variants::default().with(first.clone());
    let second = square_plan();
    v = v.with(second.clone());
    for _ in 2..MAX_VARIANTS {
        v = v.with(square_plan());
    }
    assert_eq!(v.len(), MAX_VARIANTS);
    v.hit(0);
    v = v.with(square_plan());
    assert_eq!(v.len(), MAX_VARIANTS);
    assert!(v.iter().any(|p| Arc::ptr_eq(p, &first)), "the touched one stays");
    assert!(!v.iter().any(|p| Arc::ptr_eq(p, &second)), "the oldest other one goes");
    assert_eq!(v.order().next().map(|(i, _)| i), Some(MAX_VARIANTS - 1));
}

/// `add` refreshes the adding thread's last-subject entry rather than invalidating every
/// thread's, and a later variant joins the list.
#[test]
fn add_refreshes_this_threads_last_subject() {
    let _resets = resets_shared();
    let model = crate::parser::model_parser::parse_model_string(
        "[parameters]\n  theta TVCL(4.0, 0.1, 100.0)\n  theta TVV(30.0, 1.0, 500.0)\n  \
         omega ETA_CL ~ 0.09\n  sigma PROP ~ 0.01\n[individual_parameters]\n  \
         CL = TVCL * exp(ETA_CL)\n  V = TVV\n[structural_model]\n  \
         ode(states=[central])\n[odes]\n  d/dt(central) = -(CL/V) * central\n\
         [scaling]\n  y = central / V\n[error_model]\n  DV ~ proportional(PROP)\n",
    )
    .expect("parses");
    let subject = crate::types::Subject::default();
    let key = SubjectKey::new(&model, &subject, 1, 2).with_variant(Desc::of_value(&0x6a7e_0001u64));
    let last = || LAST.with(|l| l.borrow().as_ref().map(|(_, k, ks)| (k.clone(), ks.len())));
    // Any fit or parse on another thread resets the global table, so what the second `add`
    // finds there is not this test's to assert: the variants it returns are, and `LAST` lists them.
    let ks = add(&key, square_plan());
    assert_eq!(last(), Some((key.clone(), ks.len())));
    let two = ks.with(square_plan());
    assert_eq!(two.len(), 2);
}

/// A registered fit's keys read the fingerprints computed at registration, the same values a
/// per-call hash gives, and dropping the scope releases them: a subject mutated afterwards keys
/// by its new contents. Dies when `print_of` serves an entry past its scope (a stale key) or
/// registers a different value than the per-call hash (two keys for one subject).
#[test]
fn a_registered_fit_keys_by_its_fingerprints_and_releases_them() {
    let _resets = resets_shared();
    let model = crate::parser::model_parser::parse_model_string(
        "[parameters]\n  theta TVCL(4.0, 0.1, 100.0)\n  omega ETA_CL ~ 0.09\n  sigma PROP ~ 0.01\n\
         [individual_parameters]\n  CL = TVCL * exp(ETA_CL)\n  V = 30.0\n[structural_model]\n  \
         pk one_cpt_iv(cl=CL, v=V)\n[error_model]\n  DV ~ proportional(PROP)\n",
    )
    .expect("parses");
    let mut subjects = vec![crate::types::Subject::default()];
    subjects[0].obs_times = vec![1.0, 2.0];
    let prints = |k: SubjectKey| (k.model, k.subject);
    let hashed = prints(SubjectKey::new(&model, &subjects[0], 1, 1));
    {
        let _scope = register(&model, &subjects);
        let k = SubjectKey::new(&model, &subjects[0], 1, 1);
        assert_ne!(k.scope, 0, "a registered fit keys its plans in its own scope");
        assert_eq!(prints(k), hashed, "registered = hashed");
    }
    subjects[0].obs_times.push(3.0);
    let moved = prints(SubjectKey::new(&model, &subjects[0], 1, 1));
    assert_ne!(moved, hashed, "a released subject keys by its new contents");
    let _scope = register(&model, &subjects);
    assert_eq!(prints(SubjectKey::new(&model, &subjects[0], 1, 1)), moved);
}

/// A registered fit's plans are its own: `reset()` (any parse, any unregistered caller on another
/// thread) leaves them, and the scope's end drops them. Dies when `reset` clears every scope (the
/// per-fit race this replaced) or a scope's plans outlive it (memory held across fits).
#[test]
fn a_fits_plans_survive_resets_and_leave_with_its_scope() {
    let _resets = resets_exclusive();
    let model = crate::parser::model_parser::parse_model_string(
        "[parameters]\n  theta TVCL(4.0, 0.1, 100.0)\n  omega ETA_CL ~ 0.09\n  sigma PROP ~ 0.01\n\
         [individual_parameters]\n  CL = TVCL * exp(ETA_CL)\n  V = 30.0\n[structural_model]\n  \
         pk one_cpt_iv(cl=CL, v=V)\n[error_model]\n  DV ~ proportional(PROP)\n",
    )
    .expect("parses");
    let mut subjects = vec![crate::types::Subject::default()];
    subjects[0].obs_times = vec![0.5, 1.5];
    let scope = register(&model, &subjects);
    let key =
        SubjectKey::new(&model, &subjects[0], 1, 1).with_variant(Desc::of_value(&0x5c0_9eu64));
    assert_ne!(key, SubjectKey::new(&model, &subjects[0], 1, 1), "variant keys apart");
    add(&key, square_plan());
    reset();
    assert!(matches!(lookup(&key), Lookup::Found(_)), "a reset leaves a registered fit's plans");
    drop(scope);
    assert!(matches!(lookup(&key), Lookup::Missing), "the scope's end drops its plans");
}

/// `add` hands back the variants it stored, so a caller serves from them and never looks the key
/// up again: a `reset` on another thread between the two (any fit or parse resets the global
/// table) made that lookup `Missing`, and the term came back `None`, scored as the 1e20 sentinel.
#[test]
fn add_returns_the_stored_variants_not_a_second_lookup() {
    let _resets = resets_exclusive();
    let model = crate::parser::model_parser::parse_model_string(
        "[parameters]\n  theta TVCL(4.0, 0.1, 100.0)\n  theta TVV(30.0, 1.0, 500.0)\n  \
         omega ETA_CL ~ 0.09\n  sigma PROP ~ 0.01\n[individual_parameters]\n  \
         CL = TVCL * exp(ETA_CL)\n  V = TVV\n[structural_model]\n  \
         ode(states=[central])\n[odes]\n  d/dt(central) = -(CL/V) * central\n\
         [scaling]\n  y = central / V\n[error_model]\n  DV ~ proportional(PROP)\n",
    )
    .expect("parses");
    let subject = crate::types::Subject::default();
    let key = SubjectKey::new(&model, &subject, 1, 2).with_variant(Desc::of_value(&0x6a7e_0002u64));
    let ks = add(&key, square_plan());
    assert_eq!(ks.len(), 1);
    // The interleaving, forced: the table is emptied right after `add`.
    reset();
    assert!(matches!(lookup(&key), Lookup::Missing));
    assert_eq!(ks.len(), 1, "the returned variants outlive the reset");
}

/// An ODE segment sampled strictly inside accepted steps (`interp_at`), as a hazard read-out
/// does: every state component at the hard point, then at each soft time.
fn case_ode_interp(method: crate::ode::solver::OdeMethod) -> impl Fn(&[Tr]) -> Vec<Tr> {
    case_ode_switched(method, false)
}

/// [`case_ode_interp`], its first state slowing once it falls to a level that moves with the
/// second η when `switched` (#2649): the integration stops at the crossing and jumps.
fn case_ode_switched(
    method: crate::ode::solver::OdeMethod, switched: bool,
) -> impl Fn(&[Tr]) -> Vec<Tr> {
    case_ode(method, switched, 10_000)
}

/// [`case_ode_interp`], given up after `max_steps` attempted steps.
fn case_ode_steps(
    method: crate::ode::solver::OdeMethod, max_steps: usize,
) -> impl Fn(&[Tr]) -> Vec<Tr> {
    case_ode(method, false, max_steps)
}

fn case_ode(
    method: crate::ode::solver::OdeMethod, switched: bool, max_steps: usize,
) -> impl Fn(&[Tr]) -> Vec<Tr> {
    move |e: &[Tr]| {
        let k = |c: f64| Tr::from_f64(c);
        let p = [k(0.8) * e[0].exp(), k(0.5) * e[1].exp()];
        let u0 = [k(1.0) + k(0.2) * e[1], k(0.4) + k(0.1) * e[0]];
        let rhs = |u: &[Tr], p: &[Tr], _t: Tr, du: &mut [Tr]| {
            du[0] = -p[0] * u[0] - p[1] * u[0] * u[1];
            du[1] = p[0] * u[0] - k(0.3) * u[1];
            if switched {
                crate::ode::solver::note_switches(1);
                // As `ode_switch::instrument` writes it: the guard out, its forcing in.
                let mut g = u[0] - p[1];
                if u.len() > 2 {
                    du[2] = g;
                    g = g + u[2];
                }
                let gt = crate::sens::num::BranchCmp::Gt;
                du[0] = Tr::select_if(gt, g, k(0.0), du[0], du[0] * k(0.3));
            }
        };
        let opts = crate::ode::solver::OdeSolverOptions {
            reltol: 1e-3,
            abstol: 1e-5,
            method,
            auto_switch: false,
            max_steps,
            ..Default::default()
        };
        let mut auto = crate::ode::solver::OdeAutoSwitchState::default();
        let (hard, soft) =
            Tr::ode_segment(&rhs, &u0, (0.0, 3.0), &p, &[3.0], &[0.7, 1.3, 2.9], &opts, &mut auto)
                .expect("records as a loop call");
        hard.iter().chain(&soft).flat_map(|s| s.u.clone()).collect()
    }
}

/// A sample read off the continuous extension inside a step reverses exactly: the plan's reverse
/// η-adjoint of each output equals its own first-order forward tangent, under every stepper
/// family (Hermite for RK45, a tableau's own for Vern7 and Rodas5P, `ode23s`'s quadratic), and
/// the run's log does carry in-step read-outs strictly between a step's ends.
#[test]
fn an_interpolated_sample_reverses_like_the_forward_tangent() {
    let _resets = resets_shared();
    use crate::ode::solver::OdeMethod;
    let l1 = Layout { n: 2, m: 0, th: false, wide: false, tan: 0 };
    let l = l1.lanes();
    let (rk, vern) = (OdeMethod::Rk45, OdeMethod::Vern7);
    let plain = [rk, vern, OdeMethod::Rosenbrock23, OdeMethod::Rodas5P].map(|m| (m, false));
    for (method, switched) in plain.into_iter().chain([(rk, true), (vern, true)]) {
        let f = case_ode_switched(method, switched);
        let _rec = begin();
        let et: Vec<Tr> = (0..2).map(|k| Tr::eta(k, [0.1, -0.2][k])).collect();
        let y = f(&et);
        let rec = end(Some(y.iter().map(|v| v.reg()).collect())).expect("records");
        let plan = rec.plan(l1, 2, 0).expect("plans");
        let eta = [0.15, -0.1];
        let mut u = vec![0.0; 2 * l];
        for k in 0..2 {
            u[k * l] = eta[k];
            u[k * l + 1 + k] = 1.0;
        }
        let mut du = vec![0.0; (y.len() + 1) * l];
        plan.forward_layout(l1, &u, &[], &mut du).expect("runs");
        assert_eq!(du[y.len() * l], 1.0, "{method:?}: the plan's checks hold");
        let fwd = plan.forward_kept(l1, &u, &[]).expect("runs");
        let entries = || {
            fwd.logs.iter().flat_map(|lg| match lg {
                CallLog::Ode(lg) => lg.entries.as_slice(),
                _ => &[],
            })
        };
        // The explicit steppers' accept only moves numbers: the next step reads them where they are.
        let accepts = entries().filter(|e| matches!(e, ode_loop::Entry::Body { kind: 2, .. }));
        let moves = matches!(method, OdeMethod::Rk45 | OdeMethod::Vern7);
        assert_eq!(accepts.count() == 0, moves, "{method:?}");
        // A switch reads the state in its own slots, where an accepted step did not leave it.
        // Mutation: the reverse dropping what `Entry::Settled` moves back.
        let settled = entries().any(|e| matches!(e, ode_loop::Entry::Settled { .. }));
        assert_eq!(settled, switched, "{method:?}");
        let inside = entries()
            .filter(|e| matches!(e, ode_loop::Entry::Interp { theta, .. } if *theta > 0.0 && *theta < 1.0))
            .count();
        assert!(inside >= 6, "{method:?}: {inside} read-outs inside a step");
        // Measured worst relative gap over the 8 outputs × 2 η: 8.7e-17 (RK45), 7.3e-16 (Vern7),
        // 4.3e-11 (Rosenbrock23), 2.3e-11 (Rodas5P). The stiff pair's gap is the factorization's
        // refinement noise, as large on the hard end point (≤ 8.6e-12) as on the interpolated
        // samples, so it is not the read-out's; the bounds leave ~10× over each family.
        let tol = if matches!(method, OdeMethod::Rk45 | OdeMethod::Vern7) { 1e-13 } else { 5e-10 };
        let mut worst = 0.0f64;
        for j in 0..y.len() {
            let mut du_bar = vec![0.0; y.len() * l];
            du_bar[j * l] = 1.0;
            let mut ub = vec![0.0; 2 * l];
            assert!(
                plan.reverse_from(&fwd, l1, 1, &mut ub, &mut [], &du_bar),
                "{method:?}: output {j} reverses"
            );
            for (k, got) in [ub[0], ub[l]].into_iter().enumerate() {
                let want = du[j * l + 1 + k];
                let rel = (got - want).abs() / (1.0 + want.abs());
                assert!(rel.is_finite());
                assert!(rel < tol, "{method:?} out {j} ∂{k}: {got} vs {want} (rel {rel:e})");
                worst = worst.max(rel);
            }
        }
        assert!(worst.is_finite(), "{method:?}: the gaps are finite");
    }
}

/// A result listed twice takes both of its adjoints, at one lane as at several. Mutation: the
/// seeding writing instead of adding.
#[test]
fn a_result_listed_twice_takes_both_adjoints() {
    let _resets = resets_shared();
    for n in [0u16, 1] {
        let layout = Layout { n, m: 0, th: false, wide: false, tan: 0 };
        let l = layout.lanes();
        let _rec = begin();
        let e = Tr::eta(0, 0.3);
        let y = e.exp() * Tr::from_f64(2.0);
        let rec = end(Some(vec![y.reg(), y.reg()])).expect("records");
        let plan = rec.plan(layout, 1, 0).expect("plans");
        let mut u = vec![0.0; l];
        u[0] = 0.3;
        let fwd = plan.forward_kept(layout, &u, &[]).expect("runs");
        let mut du_bar = vec![0.0; 2 * l];
        (du_bar[0], du_bar[l]) = (1.0, 10.0);
        let mut ub = vec![0.0; l];
        assert!(plan.reverse_from(&fwd, layout, 1, &mut ub, &mut [], &du_bar), "{n}");
        let want = 11.0 * 2.0 * 0.3f64.exp();
        assert!((ub[0] - want).abs() < 1e-13 * want, "{n}: {} vs {want}", ub[0]);
    }
}

/// The contracted lane of a function of two arguments (the incomplete gamma), both moving with
/// both η, is half the sum of its second derivatives along the seeded directions. Mutation: a
/// square's cross product without its half.
#[test]
fn the_contracted_lane_of_an_incomplete_gamma_sums_its_second_derivatives() {
    let _resets = resets_shared();
    let l2 = Layout { n: 2, m: 3, th: false, wide: false, tan: 0 };
    let th = Layout { n: 2, m: 1, th: true, wide: false, tan: 0 };
    for upper in [false, true] {
        let _rec = begin();
        let e: Vec<Tr> = (0..2).map(|k| Tr::eta(k, [0.2, -0.1][k])).collect();
        let k = |c: f64| Tr::from_f64(c);
        let a = k(1.3) * (e[0] + k(0.5) * e[1]).exp();
        let x = k(2.0) * (e[1] - k(0.4) * e[0]).exp();
        let y = a.gamma_pq(x, upper);
        let plan = end(Some(vec![y.reg()])).expect("records").plan(l2, 2, 0).expect("plans");
        let run = |l: Layout, dirs: [[f64; 2]; 2]| {
            let w = l.lanes();
            let mut u = vec![0.0; 2 * w];
            for k in 0..2 {
                u[k * w] = [0.2, -0.1][k];
                (0..2).for_each(|r| u[k * w + 1 + r] = dirs[r][k]);
            }
            let mut du = vec![0.0; 2 * w];
            plan.forward_layout(l, &u, &[], &mut du).expect("runs");
            assert_eq!(du[w], 1.0);
            du
        };
        let full = run(l2, [[1.0, 0.0], [0.0, 1.0]]);
        let rank = plan.th_rank();
        // Triangular in the plan's order, as the contracted layout's fold asks.
        let v = [0usize, 1].map(|r| {
            [0usize, 1].map(|k| match rank[k] as usize {
                q if q < r => 0.0,
                q if q == r => 0.7 + 0.4 * r as f64,
                _ => 0.9,
            })
        });
        let got = run(th, v);
        let h = [full[3], full[4], full[5]];
        let want: f64 = (v.iter())
            .map(|d| 0.5 * (d[0] * d[0] * h[0] + d[1] * d[1] * h[2]) + d[0] * d[1] * h[1])
            .sum();
        assert!(h.iter().all(|h| h.abs() > 1e-3), "{h:?}");
        assert!((got[3] - want).abs() < 1e-14, "upper {upper}: {} vs {want}", got[3]);
    }
}

// ── The tiers of one chunk, bit for bit ────────────────────────────────────────────────

/// `exp(−(a0/a2)·a3)` over four inputs at the first-order layout over 3 η, `a3` carrying no
/// tangent and `a0`, `a2` none along η₂: output lane 3 is `exp(v)·(−1·t)` with `t` a structural
/// zero — the folded tiers write the constant `+0` where the unfolded program gives `−0` (or, past `exp`'s
/// overflow, `NaN`).
fn zero_tangent_chunk(live: bool) -> (ChunkProgram, Layout) {
    let code = vec![
        Flat::LoadState { d: 0, i: 0 },
        Flat::LoadState { d: 1, i: 1 },
        Flat::LoadState { d: 2, i: 2 },
        Flat::LoadState { d: 3, i: 3 },
        Flat::DivRaw { d: 4, a: 0, b: 2 },
        Flat::Mul { d: 5, a: 4, b: 3 },
        Flat::MulK { d: 6, a: 5, c: -1.0 },
        Flat::Unary { d: 7, op: Unary::Exp, a: 6 },
        Flat::Deriv { state: 0, a: 7 },
    ];
    let two = DirMask::eta(0) | &DirMask::eta(1);
    let spec = vec![
        (two.clone(), u16::MAX),
        (DirMask::ALL, u16::MAX),
        (two, u16::MAX),
        // `live`: the same zero tangent, but unknown to the folding (it computes the `-0`).
        (if live { DirMask::ALL } else { DirMask::NONE }, u16::MAX),
    ];
    let layout = Layout { n: 3, m: 0, th: false, wide: false, tan: 0 };
    let cp = ChunkProgram {
        code,
        n_regs: 8,
        spec,
        n_in: 4,
        n_vars: 4,
        compiled: Mutex::new(HashMap::new()),
        restricted: Mutex::new(HashMap::new()),
        parts: OnceLock::new(),
    };
    (cp, layout)
}

/// The inputs' lanes: values `v`, tangents of `a0`/`a2` along η₀, η₁ only, `a1` along all.
fn zero_tangent_inputs(v: [f64; 4], l: usize) -> Vec<f64> {
    let t = [[0.0, 0.7, -0.4, 0.0], [0.0, 0.3, 0.9, -0.5], [0.0, -0.6, 0.2, 0.0], [0.0; 4]];
    let mut base = vec![0.0; 5 * l];
    for i in 0..4 {
        base[i * l] = v[i];
        base[i * l + 1..(i + 1) * l].copy_from_slice(&t[i][1..l]);
    }
    base
}

/// Every tier of the forward gives the same bits, `NaN` and signed zeros included, across the
/// signs the zero lane can take and where `exp` overflows: `v = [-800, …, 1, 1]` makes the
/// output `exp(800)·(−1·t)` with `t` a structural zero — `inf · 0`, a `NaN`, wherever the
/// zero is computed, and a constant `0` where the folding knows it. All tiers (the interpreter,
/// the quick and the optimizing native) run the one folded function, so none can differ from
/// another. Kills: a tier that runs the program unfolded (the cold tier used to), or one that
/// patches its outputs (a `+0` canonicalisation on one side only).
#[test]
fn the_forward_tiers_agree_bit_for_bit_on_a_structurally_zero_tangent() {
    let _resets = resets_shared();
    for v in [
        [1.3, 0.4, 2.0, 0.9],
        [-1.3, 0.4, -2.0, -0.9],
        [0.0, 1.0, 3.0, 2.0],
        // exp(800) = inf.
        [-800.0, 0.4, 1.0, 1.0],
    ]
    .into_iter()
    .flat_map(|v| [(v, false), (v, true)])
    {
        let (v, live) = v;
        let (cp, layout) = zero_tangent_chunk(live);
        let l = layout.lanes();
        let t = cp.get(layout, Sweep::Forward).expect("a kernel");
        let idx: Vec<u32> = (0..5).collect();
        let lits = [0.0f64];
        let mut interp = zero_tangent_inputs(v, l);
        unsafe {
            t.interpret(
                interp.as_mut_ptr(),
                std::ptr::null_mut(),
                idx.as_ptr(),
                lits.as_ptr(),
                1,
                0,
            )
        };
        for (quick, opt) in [(true, "none"), (true, "speed"), (false, "speed")] {
            t.promote(quick, opt);
            let mut native = zero_tangent_inputs(v, l);
            unsafe {
                t.call(native.as_mut_ptr(), std::ptr::null_mut(), idx.as_ptr(), lits.as_ptr())
            };
            for c in 0..l {
                assert_eq!(
                    interp[4 * l + c].to_bits(),
                    native[4 * l + c].to_bits(),
                    "{v:?} live={live} quick={quick} {opt} lane {c}: interpreter {:e}, native {:e}",
                    interp[4 * l + c],
                    native[4 * l + c]
                );
            }
        }
        // The overflowing value is really there (so the case reaches the `inf · 0` it is for):
        // the live zero lane is a `NaN`, the folded one the constant `0`.
        if v[0] == -800.0 {
            assert!(interp[4 * l].is_infinite(), "exp(800) is inf");
            assert_eq!(
                interp[4 * l + 3].is_nan(),
                live,
                "live={live}: the lane the folding knows to be zero is a constant, not inf·0"
            );
        }
    }
}

/// The multi-seed reverse of the same chunk: native and interpreter agree bit for bit on
/// every input's adjoint lanes, from several seeds at once (`call_seeds`).
#[test]
fn the_reverse_tiers_agree_bit_for_bit_across_seeds() {
    let _resets = resets_shared();
    let (cp, layout) = zero_tangent_chunk(false);
    let l = layout.lanes();
    let t = cp.get(layout, Sweep::Reverse).expect("a kernel");
    let idx: Vec<u32> = (0..5).collect();
    let lits = [0.0f64];
    let (seeds, stride) = (3, 5 * l);
    let init = || {
        let mut adj = vec![0.0; seeds * stride];
        for sd in 0..seeds {
            for c in 0..l {
                adj[sd * stride + 4 * l + c] = (sd as f64 + 1.0) * [1.0, -0.5, 0.25, 0.75][c];
            }
        }
        adj
    };
    let v = [1.3, 0.4, 2.0, 0.9];
    let (mut b0, mut b1) = (zero_tangent_inputs(v, l), zero_tangent_inputs(v, l));
    let (mut a0, mut a1) = (init(), init());
    unsafe {
        t.interpret(b0.as_mut_ptr(), a0.as_mut_ptr(), idx.as_ptr(), lits.as_ptr(), seeds, stride)
    };
    t.promote(true, "none");
    unsafe {
        t.call_seeds(b1.as_mut_ptr(), a1.as_mut_ptr(), stride, seeds, idx.as_ptr(), lits.as_ptr())
    };
    assert!(a0[..4 * l].iter().any(|&x| x != 0.0), "a live adjoint");
    for k in 0..a0.len() {
        assert_eq!(
            a0[k].to_bits(),
            a1[k].to_bits(),
            "adjoint element {k}: {:e} vs {:e}",
            a0[k],
            a1[k]
        );
    }
}

/// `√(a0·a1 + a2) / (a1 − a0) · |a2|` over three dense inputs at the packed second-order
/// layout over 3 η (10 lanes): every dual operation's tangent and payload lanes run as `f64x2`
/// packs ([`simd`]), lane 0 and the odd lane out as scalars.
fn simd_chunk() -> (ChunkProgram, Layout) {
    let code = vec![
        Flat::LoadState { d: 0, i: 0 },
        Flat::LoadState { d: 1, i: 1 },
        Flat::LoadState { d: 2, i: 2 },
        Flat::Mul { d: 3, a: 0, b: 1 },
        Flat::Add { d: 4, a: 3, b: 2 },
        Flat::Unary { d: 5, op: Unary::Sqrt, a: 4 },
        Flat::Sub { d: 6, a: 1, b: 0 },
        Flat::DivRaw { d: 7, a: 5, b: 6 },
        Flat::Unary { d: 8, op: Unary::Abs, a: 2 },
        Flat::Mul { d: 9, a: 7, b: 8 },
        Flat::Deriv { state: 0, a: 9 },
        Flat::Deriv { state: 1, a: 7 },
    ];
    let layout = Layout { n: 3, m: 6, th: false, wide: false, tan: 0 };
    let cp = ChunkProgram {
        code,
        n_regs: 10,
        spec: vec![(DirMask::ALL, u16::MAX); 3],
        n_in: 3,
        n_vars: 3,
        compiled: Mutex::new(HashMap::new()),
        restricted: Mutex::new(HashMap::new()),
        parts: OnceLock::new(),
    };
    (cp, layout)
}

/// The inputs' lanes, every one live.
fn simd_inputs(l: usize) -> Vec<f64> {
    let mut base = vec![0.0; 5 * l];
    for i in 0..3 {
        for c in 0..l {
            base[i * l + c] = [1.3, 0.4, 2.0][i] + 0.37 * c as f64 - 0.11 * (i * c) as f64;
        }
    }
    base
}

/// The two-lane vector code gives the scalar code's bits, forward and multi-seed reverse,
/// and it is the vector code that ran: the chunk packs. Kills: a pack whose lanes are swapped
/// or read from the wrong operand, a reverse pack scheduled across the adjoint store it reads back.
#[test]
fn the_vector_tiers_agree_bit_for_bit_with_the_scalar_ones() {
    let _resets = resets_shared();
    let (cp, layout) = simd_chunk();
    let l = layout.lanes();
    let idx: Vec<u32> = (0..5).collect();
    let lits = [0.0f64];
    // The forward.
    let t = cp.get(layout, Sweep::Forward).expect("a kernel");
    let p = simd::packs(&t.ir().unwrap(), l, false, 0).expect("the forward packs");
    let vec_ops = p
        .members
        .iter()
        .filter(|m| {
            !matches!(t.ir().unwrap().insts[m[0] as usize], Inst::Load { .. } | Inst::Store { .. })
        })
        .count();
    assert!(vec_ops >= 20, "{vec_ops} vector operations");
    let mut interp = simd_inputs(l);
    unsafe {
        t.interpret(interp.as_mut_ptr(), std::ptr::null_mut(), idx.as_ptr(), lits.as_ptr(), 1, 0)
    };
    t.promote(false, "speed");
    let mut native = simd_inputs(l);
    unsafe { t.call(native.as_mut_ptr(), std::ptr::null_mut(), idx.as_ptr(), lits.as_ptr()) };
    assert!(interp[3 * l..].iter().all(|x| x.is_finite()));
    for c in 3 * l..5 * l {
        assert_eq!(interp[c].to_bits(), native[c].to_bits(), "forward lane {c}");
    }
    // The reverse, several seeds at once.
    let t = cp.get(layout, Sweep::Reverse).expect("a kernel");
    assert!(simd::packs(&t.ir().unwrap(), l, true, t.prefix).is_some(), "the reverse packs");
    let (seeds, stride) = (3, 5 * l);
    let init = || {
        let mut adj = vec![0.0; seeds * stride];
        for sd in 0..seeds {
            for c in 0..2 * l {
                adj[sd * stride + 3 * l + c] = (sd as f64 + 1.0) * (0.3 + 0.17 * c as f64);
            }
        }
        adj
    };
    let (mut b0, mut b1) = (simd_inputs(l), simd_inputs(l));
    let (mut a0, mut a1) = (init(), init());
    unsafe {
        t.interpret(b0.as_mut_ptr(), a0.as_mut_ptr(), idx.as_ptr(), lits.as_ptr(), seeds, stride)
    };
    t.promote(false, "speed");
    unsafe {
        t.call_seeds(b1.as_mut_ptr(), a1.as_mut_ptr(), stride, seeds, idx.as_ptr(), lits.as_ptr())
    };
    assert!(a0.iter().all(|x| x.is_finite()));
    assert!(a0[..3 * l].iter().any(|&x| x != 0.0), "a live adjoint");
    for k in 0..a0.len() {
        assert_eq!(a0[k].to_bits(), a1[k].to_bits(), "adjoint element {k}");
    }
}

/// What reads a pack's first member pulls the second up to it, and with that everything the
/// second reads. What that waits for in memory comes along, in its order: the store to a loaded
/// place, the accesses through another argument that may be the same place, and a host call
/// with its arguments. Mutation: any of these orders dropped.
#[test]
fn a_pack_keeps_the_order_of_the_host_queue_and_of_aliased_places() {
    let load = |arg, off| Inst::Load { arg, off };
    let store = |off, v| Inst::Store { arg: 4, off, v };
    // Eight operations at `at..at + 8` that read `x` and `y`.
    let chain = |x: ir::V, y: ir::V, at: ir::V| {
        let squares = (at + 1..at + 7).map(|v| Inst::Mul(v, v));
        [Inst::Mul(x, x), Inst::Mul(at, y)].into_iter().chain(squares)
    };
    let lu = Inst::Host(crate::sens::num::HostFn::LuFactor);
    for between in [
        vec![store(2, 1), load(4, 2)],
        vec![load(7, 1), store(2, 1), load(7, 2), store(3, 1), load(7, 0)],
        vec![Inst::HostArg(2), Inst::HostArg(1), lu, Inst::HostOut(0)],
    ] {
        let mut insts = vec![load(0, 0), load(0, 1), load(0, 2)];
        insts.extend(chain(0, 1, 3));
        // The first chain's end is read before `between`, the second chain reads its last.
        let (first, from) = (10, 12);
        insts.push(Inst::Add(first, 1));
        insts.extend(&between);
        let last = insts.len() as ir::V;
        insts.extend(chain(last - 1, last - 1, last));
        insts.extend([store(0, first), store(1, last + 7), store(5, 11)]);
        let mut f = Func::new(8);
        f.insts = insts;
        let p = simd::packs(&f, 1, true, 0).expect("the chains pack");
        assert!(p.members.contains(&[first, last + 7]), "{:?}", p.members);
        let at = |v| p.order.iter().position(|&n| n == simd::Node::Scalar(v)).expect("a scalar");
        assert!((from..last).map(at).is_sorted(), "{between:?}: {:?}", p.order);
    }
}

/// Neighbouring slots that run the same operations are packed too, at the value layout, along one
/// direction (no two tangent lanes to pair) and along three (the value and the odd lane), with
/// the scalar code's bits, forward and multi-seed reverse. Of the two pairs of results
/// `(p, q)`, `(r, s)`, `q` reads `r` and `s` reads `p`: each pairs up alone, both together are a
/// cycle. Kills: a gather with its lanes swapped, the second pair taken too, a call's distinct
/// adjoint slots ordered as one.
#[test]
fn neighbouring_slots_are_packed_with_the_scalar_bits() {
    let _resets = resets_shared();
    // `d = ((x·x·by)²)²` over registers `at..at + 5`.
    let chain = |x: u32, by: u32, at: u32| {
        [(x, x), (at, by), (at + 1, at + 1), (at + 2, at + 2), (at + 3, x)]
            .into_iter()
            .zip(at..)
            .map(|((a, b), d)| Flat::Mul { d, a, b })
            .collect::<Vec<_>>()
    };
    let mut code: Vec<Flat> = (0..5).map(|i| Flat::LoadState { d: i, i }).collect();
    let (p, q, r, s) = (5, 10, 15, 20);
    code.extend([chain(0, 4, p), chain(2, 4, r), chain(1, r + 4, q), chain(3, p + 4, s)].concat());
    code.extend((0..4).zip([p, q, r, s]).map(|(state, at)| Flat::Deriv { state, a: at + 4 }));
    let cp = ChunkProgram {
        code,
        n_regs: 25,
        spec: vec![(DirMask::ALL, u16::MAX); 5],
        n_in: 5,
        n_vars: 5,
        compiled: Mutex::new(HashMap::new()),
        restricted: Mutex::new(HashMap::new()),
        parts: OnceLock::new(),
    };
    let (idx, lits): (Vec<u32>, _) = ((0..9).collect(), [0.0f64]);
    for n in [0, 1, 3] {
        let layout = Layout { n, ..Layout::F64 };
        let l = layout.lanes();
        let slots = || -> Vec<f64> {
            (0..9 * l).map(|c| if c < 5 * l { 0.8 + 0.013 * c as f64 } else { 0.0 }).collect()
        };
        let (seeds, stride) = (3, 9 * l);
        let adjoints = || -> Vec<f64> {
            (0..seeds * stride)
                .map(|c| if c % stride < 5 * l { 0.0 } else { 0.3 + 0.17 * c as f64 })
                .collect()
        };
        for sweep in [Sweep::Forward, Sweep::Reverse] {
            let t = cp.get(layout, sweep).expect("a kernel");
            let rev = sweep == Sweep::Reverse;
            let f = t.ir().unwrap();
            let packed = simd::packs(&f, l, rev, t.prefix).expect("packs");
            // The pairs of squares of two neighbouring inputs.
            let square = |v: ir::V| match f.insts[v as usize] {
                Inst::Mul(a, b) if a == b => match f.insts[a as usize] {
                    Inst::Load { off, .. } => Some(off),
                    _ => None,
                },
                _ => None,
            };
            let pairs = packed.members.iter().filter(|m| square(m[0]).is_some());
            if !rev {
                assert_eq!(pairs.count(), 1, "{n}: one pair of the two");
            }
            let (mut b0, mut b1, mut a0, mut a1) = (slots(), slots(), adjoints(), adjoints());
            let (i, c) = (idx.as_ptr(), lits.as_ptr());
            unsafe { t.interpret(b0.as_mut_ptr(), a0.as_mut_ptr(), i, c, seeds, stride) };
            t.promote(false, "speed");
            if rev {
                unsafe { t.call_seeds(b1.as_mut_ptr(), a1.as_mut_ptr(), stride, seeds, i, c) };
            } else {
                unsafe { t.call(b1.as_mut_ptr(), std::ptr::null_mut(), i, c) };
            }
            let (want, got) = if rev { (a0, a1) } else { (b0, b1) };
            assert!(want.iter().all(|x| x.is_finite()));
            assert!(rev || want[5 * l..].iter().all(|&x| x != 0.0));
            assert!(!rev || want[..5 * l].iter().all(|&x| x != 0.0), "a live adjoint");
            for (k, (a, b)) in want.iter().zip(&got).enumerate() {
                assert_eq!(a.to_bits(), b.to_bits(), "{n} {sweep:?}: element {k}");
            }
        }
    }
}

/// A covariate map's fingerprint ties each value to its name and does not depend on the map's
/// iteration order: hashing values alone, in iteration order, let swapped values collide and
/// equal maps key apart at random (#2786).
#[test]
fn a_covariate_value_keys_a_plan_by_its_name() {
    let _resets = resets_shared();
    let subject = |pairs: &[(&str, f64)]| {
        let mut s = crate::types::Subject::default();
        s.covariates = pairs.iter().map(|&(k, v)| (k.to_string(), v)).collect();
        s
    };
    let a = subject(&[("WT", 70.0), ("AGE", 40.0)]);
    let swapped = subject(&[("WT", 40.0), ("AGE", 70.0)]);
    // Same contents built in the other order: a different map, possibly a different iteration.
    let again = subject(&[("AGE", 40.0), ("WT", 70.0)]);
    assert_ne!(subject_desc(&a), subject_desc(&swapped), "a value belongs to its name");
    assert_eq!(
        subject_desc(&a),
        subject_desc(&again),
        "equal maps key equal whatever their iteration order"
    );
}

/// The exact Jacobian of a right-hand side with a kink (`kernel_jit::jacobian`, what a
/// Rosenbrock step's start body records) holds on both sides of it: `|u|`'s tangent is a
/// selection on the sign of `u`, not a branch. Recorded at `u = 0.5` and run at `u = −0.5`,
/// `J = sign(u)·p` must read `−p` with the plan's checks holding. As a branch the tangent was a
/// guard, and inside an ODE loop body a failed guard declines the whole segment: the
/// myelosuppression chain's `abs(CIRC0/rb − 1)` sent every subject whose `rb` crossed `CIRC0`
/// to FD (`an_exact_h_is_never_counted_as_redone`). Dies when the `Unary::Abs` rule branches.
#[test]
fn a_recorded_jacobian_holds_across_an_abs_kink() {
    let _resets = resets_shared();
    let jac_of = |e: &[Tr]| -> Vec<Tr> {
        let rhs = |u: &[Tr], p: &[Tr], _t: Tr, du: &mut [Tr]| du[0] = u[0].abs() * p[0];
        let (mut f, mut j, mut ft) = ([Tr::k(0.0)], [Tr::k(0.0)], [Tr::k(0.0)]);
        jacobian(&rhs, &e[..1], &e[1..], Tr::k(0.0), &mut f, &mut j, &mut ft);
        vec![j[0]]
    };
    for (at, sign) in [(0.5, 1.0), (-0.5, -1.0)] {
        let out = run2(jac_of, [0.5, 3.0], [at, 3.0]);
        // Lanes: value, ∂/∂u, ∂/∂p, then the second order.
        close(out[0][0], sign * 3.0, "J");
        close(out[0][2], sign, "dJ/dp");
        close(out[0][1], 0.0, "dJ/du");
    }
}

/// Rows whose maps differ in more than one value key apart. The fixture is profile fixture
/// B2's ten studies (`nonmem_anchor/profile_logit_b2.csv`): per subject `STUDY`, `TRT` and the
/// level index `__level_PLACEBO`, the study's four levels across its rows. Summing `Fx`'s
/// unmixed per-entry hashes collided on them (studies 5, 6 and 7 on one fingerprint, 9 and 10
/// on another), and a colliding subject was served the first one's plan, whose gather reads
/// that subject's level θs: an exact gradient and Newton matrix of zero over its own levels
/// (the five `profile::tests::logit` failures). The descriptor is exact content (name-sorted
/// entries), so these rows can only key apart.
#[test]
fn subject_fingerprints_tell_apart_rows_differing_in_two_values() {
    let _resets = resets_shared();
    let row = |study: f64, trt: f64, level: f64| -> HashMap<String, f64> {
        [("STUDY", study), ("TRT", trt), ("__level_PLACEBO", level)]
            .into_iter()
            .map(|(k, v)| (k.to_string(), v))
            .collect()
    };
    let prints: Vec<Desc> = (1..=10)
        .map(|k| {
            let (study, first) = (k as f64, (4 * k - 3) as f64);
            let mut s = crate::types::Subject::default();
            s.covariates = row(study, 0.0, first);
            s.obs_covariates = (0..4)
                .flat_map(|v| [0.0, 1.0].map(|trt| row(study, trt, first + v as f64)))
                .collect();
            subject_desc(&s)
        })
        .collect();
    for (a, pa) in prints.iter().enumerate() {
        for (b, pb) in prints.iter().enumerate().skip(a + 1) {
            assert_ne!(pa, pb, "studies {} and {} share a fingerprint", a + 1, b + 1);
        }
    }
}

/// Covariate values that differ only in their `f64` top bits (whole numbers `1.0`..`6.0`: a level
/// index) key apart — and do so even when every descriptor hash collides (`COLLIDE`), because a hit
/// compares the descriptor's bytes. The old summed 64-bit fingerprint collapsed STUDY 2..6 to one
/// key and served a level-block subject another's plan (`level_two_block_nonmem_anchor` 13.8 OFV off).
#[test]
fn whole_number_covariate_values_key_apart() {
    let _resets = resets_shared();
    let desc = |level: f64| {
        let mut s = crate::types::Subject::default();
        s.covariates = [("STUDY", level), ("__level_PLACEBO", level), ("OCC", 1.0)]
            .into_iter()
            .map(|(k, v)| (k.to_string(), v))
            .collect();
        subject_desc(&s)
    };
    COLLIDE.with(|c| c.set(true));
    let descs: Vec<Desc> = (1..=6).map(|l| desc(f64::from(l))).collect();
    COLLIDE.with(|c| c.set(false));
    assert!(descs.iter().all(|d| d.hash == 0), "the hashes all collide");
    for i in 0..descs.len() {
        for j in 0..i {
            assert_ne!(descs[i], descs[j], "levels {} and {} share a plan key", i + 1, j + 1);
        }
    }
}

/// Two never-parsed struct-literal models that differ only in what no hash sees (a closure) key
/// apart, whatever address each lands at, and a dropped model's plans go with it. Dies when the
/// key goes back to the model's address (a model built where a dropped one lived is served its
/// plan) or when the id's drop leaves plans behind (memory held for dead models).
#[test]
fn a_model_keys_its_plans_by_identity_and_they_leave_with_it() {
    let _resets = resets_shared();
    let subject = crate::types::Subject::default();
    let build = |scale: f64| {
        let mut m =
            crate::types::test_helpers::analytical_model(crate::types::GradientMethod::default());
        m.pk_param_fn = Box::new(move |_, _, _, _| {
            let mut p = crate::types::PkParams::default();
            p.values[0] = scale;
            p
        });
        m
    };
    let (k1, id1, addr1) = {
        let m = build(1.0);
        let k = SubjectKey::new(&m, &subject, 1, 2).with_variant(Desc::of_value(&0x1d_e171u64));
        add(&k, square_plan());
        assert!(matches!(lookup(&k), Lookup::Found(_)));
        (k, m.plan_id.get(), &m as *const _ as usize)
    };
    // The first model is gone: its plans went with its identity.
    assert!(matches!(lookup(&k1), Lookup::Missing), "a dropped model's plans are gone");
    // Build several, some usually at the freed address; the identity differs either way, so the
    // key must.
    let mut keep = Vec::new();
    for _ in 0..8 {
        let m = build(2.0);
        let same = &m as *const _ as usize == addr1;
        let k = SubjectKey::new(&m, &subject, 1, 2).with_variant(Desc::of_value(&0x1d_e171u64));
        assert_ne!(m.plan_id.get(), id1);
        assert_ne!(k, k1, "a model at a freed address keys apart (same address: {same})");
        keep.push(m);
    }
    assert_ne!(
        SubjectKey::new(&keep[0], &subject, 1, 2),
        SubjectKey::new(&keep[1], &subject, 1, 2),
        "two live models identical but for a closure key apart"
    );
}

/// Plan identity is exact, never a hash alone (#2786): with every key descriptor hashed to `0`
/// on this thread ([`COLLIDE`]), subjects of different data, observed values, configurations
/// and layouts share one bucket, and equality alone still gives each its own plan. Dies when a
/// key compares a descriptor's hash instead of its bytes.
#[test]
fn colliding_keys_are_told_apart_by_their_content() {
    let _resets = resets_shared();
    COLLIDE.with(|c| c.set(true));
    let model =
        crate::types::test_helpers::analytical_model(crate::types::GradientMethod::default());
    let mut a = crate::types::Subject::default();
    a.obs_times = vec![1.0];
    a.observations = vec![2.0];
    let mut b = a.clone();
    b.obs_times = vec![1.5];
    let mut a_dv = a.clone();
    a_dv.observations = vec![3.0];
    let bucket = |k: &SubjectKey| {
        use std::hash::{Hash, Hasher};
        let mut h = std::collections::hash_map::DefaultHasher::new();
        k.hash(&mut h);
        h.finish()
    };
    let key = |s: &crate::types::Subject| SubjectKey::new(&model, s, 1, 2);
    let (ka, kb) = (key(&a), key(&b));
    assert_eq!(bucket(&ka), bucket(&kb), "the stub puts both in one bucket");
    assert_ne!(ka, kb, "different data are different keys");
    add(&ka, square_plan());
    assert!(matches!(lookup(&kb), Lookup::Missing), "b is not served a's plan");
    assert!(
        matches!(lookup(&key(&a.clone())), Lookup::Found(_)),
        "an equal subject at another address is"
    );
    assert_ne!(ka.clone().with_observed(&a), ka.clone().with_observed(&a_dv));
    let v = |x: u8| ka.clone().with_variant(Desc::of_value(&x));
    assert_ne!(v(1), v(2));
    assert_eq!(v(1), v(1));
    COLLIDE.with(|c| c.set(false));
}

/// `sqrt` at a non-positive argument is flat in a compiled plan, as on every `PkNum` type
/// (#2892): a zero gradient and Hessian, not the `0.5 / 0 = inf` (`NaN` once multiplied by a
/// zero tangent) the unguarded rule puts in the jets. The `0.25` control straddles the gate
/// (live derivative `0.5/√x = 1`, curvature `−0.25/√x³ = −2`).
#[test]
fn sqrt_at_zero_is_flat_in_a_compiled_plan() {
    let _resets = resets_shared();
    for x in [0.0, -0.0, -1e-18] {
        let (_, g, h) = derivs_of(&[x], 1, true, &|t| Some(vec![t[0].sqrt()])).unwrap();
        assert!(g[0][0] == 0.0 && h[0][0] == 0.0, "sqrt({x:e}): {g:?} {h:?}");
    }
    let (v, g, h) = derivs_of(&[0.25], 1, true, &|t| Some(vec![t[0].sqrt()])).unwrap();
    assert_eq!(v[0], 0.5);
    assert!((g[0][0] - 1.0).abs() < 1e-12 && (h[0][0] + 2.0).abs() < 1e-12);
}

/// The bytecode VM's `sqrt` (`PkNum::sqrt_vm`) records one total node, not branches (#3002):
/// recorded at a positive argument and run at zero or below, the plan's checks hold and it reads
/// the VM's flat `+0`. As branches they were guards, and inside an ODE loop body a failed guard
/// declines the segment: a QSS TMDD's `sqrt` in `[odes]` sent 23 of 36 subjects to FD.
#[test]
fn a_recorded_vm_sqrt_holds_at_a_non_positive_argument() {
    for (at, v, d, h) in [
        (0.36, 0.6, 1.0 / 1.2, -0.25 / 0.36f64.powf(1.5)),
        (0.0, 0.0, 0.0, 0.0),
        (-0.25, 0.0, 0.0, 0.0),
    ] {
        let out = run2(|e| vec![e[0].sqrt_vm()], [0.25, 0.0], [at, 0.0]);
        close(out[0][0], v, "value");
        close(out[0][1], d, "d/du");
        close(out[0][3], h, "d2/du2");
        if at <= 0.0 {
            assert_eq!((out[0][1], out[0][3]), (0.0, 0.0), "flat at {at}");
        }
    }
}

/// The bytecode VM's `ln` (`VmArith::ln_vm`) records one total node, not the floor's branch
/// (#3193): recorded on either side of the `1e-30` floor and run on the other, the plan's checks
/// hold and it reads the VM's value, flat below the floor. As a branch it was a guard, and an
/// `[odes]` `ln(KTR·TAD)` (zero at each dose) sent 24 of 24 subjects to FD.
#[test]
fn a_recorded_vm_ln_holds_across_its_floor() {
    let floor = 1e-30f64.ln();
    for record_at in [0.25, 0.0] {
        for (at, v, d, h) in
            [(0.5, 0.5f64.ln(), 2.0, -4.0), (0.0, floor, 0.0, 0.0), (-0.25, floor, 0.0, 0.0)]
        {
            let out = run2(|e| vec![e[0].ln_vm()], [record_at, 0.0], [at, 0.0]);
            close(out[0][0], v, "value");
            close(out[0][1], d, "d/du");
            close(out[0][3], h, "d2/du2");
            if at <= 0.0 {
                assert_eq!((out[0][1], out[0][3]), (0.0, 0.0), "flat at {at}");
            }
        }
    }
}

/// A plan resolves each `(layout, direction)` once, in a slot read without a lock: the same
/// key gives the same kernels (one slice), and a key past the slots still serves, resolved per
/// call (so the tail of a plan's layouts never goes missing).
#[test]
fn resolved_kernels_are_shared_per_key_and_serve_past_the_slots() {
    let _resets = resets_shared();
    let _rec = begin();
    let et: Vec<Tr> = (0..2).map(|k| Tr::eta(k, 0.3)).collect();
    let y = vec![et[0] * et[1] + et[0]];
    let rec = end(Some(y.iter().map(|v| v.reg()).collect())).expect("records");
    let base = Layout { n: 2, m: 0, th: false, wide: false, tan: 0 };
    let plan = rec.plan(base, 2, 0).expect("plans");
    let mut shared = 0;
    for tan in 0..(RESOLVED_SLOTS as u8 + 4) {
        let lay = Layout { tan, ..base };
        let a = plan.fns(lay, Sweep::Forward).expect("resolves");
        let b = plan.fns(lay, Sweep::Forward).expect("resolves");
        assert_eq!(a.len(), b.len());
        if matches!(a, Fns::Shared(_)) {
            assert!(std::ptr::eq(a.as_ptr(), b.as_ptr()), "tan {tan}: one resolution");
            shared += 1;
        } else {
            assert!(matches!(b, Fns::Own(_)), "tan {tan}: past the slots, per call");
        }
    }
    assert_eq!(shared, RESOLVED_SLOTS, "the slots fill, in order, then stop");
}

// ---- the linear kernels' plan values are the native f64 path's bits (#2786) ---------------

fn k_expm<T: PkNum>(e: &[T], aug: bool, scale: f64) -> Vec<T> {
    let k = |c: f64| T::from_f64(c);
    let a = if aug {
        // The augmented generator of a one-state segment: [[-CL/V·Δ, b/c·Δ], [0, 0]].
        [-(k(0.31) * e[0].exp()) * k(scale), k(0.7) * e[1].exp() * k(scale), k(0.0), k(0.0)]
    } else {
        [
            -(k(0.31) * e[0].exp()) * k(scale),
            k(0.05) * e[1].exp() * k(scale),
            k(0.9) * e[0].exp() * k(scale),
            -(k(0.4) * e[1].exp()) * k(scale),
        ]
    };
    crate::ode::linear::expm_g(&a, 2).expect("exponentiates")
}

fn k_solve<T: PkNum>(e: &[T]) -> Vec<T> {
    let k = |c: f64| T::from_f64(c);
    let a = [
        k(1e-3) + e[0],
        k(2.0),
        k(1.0),
        k(0.5),
        k(1.0) + e[1],
        k(-1.0),
        k(2.0) + e[0] * e[1],
        k(0.25),
        k(3.0),
    ];
    let b = [k(1.0) + e[0] * e[0], e[1], k(2.0)];
    crate::sens::linsolve::solve_linear_system_g(&a, &b, 3).expect("nonsingular")
}

#[test]
fn the_linear_kernels_plan_values_are_the_native_bits() {
    let _resets = resets_shared();
    type F = Box<dyn Fn(&[Tr]) -> Vec<Tr>>;
    type G = Box<dyn Fn(&[f64]) -> Vec<f64>>;
    let mut cases: Vec<(String, F, G)> = Vec::new();
    for aug in [true, false] {
        for scale in [0.5, 3.0, 24.0, 200.0] {
            cases.push((
                format!("expm aug={aug} scale={scale}"),
                Box::new(move |e| k_expm::<Tr>(e, aug, scale)),
                Box::new(move |e| k_expm::<f64>(e, aug, scale)),
            ));
        }
    }
    cases.push(("solve".into(), Box::new(k_solve::<Tr>), Box::new(k_solve::<f64>)));
    let mut bad = Vec::new();
    for (name, f, g) in &cases {
        for eta in [[0.0, 0.0], [0.1, -0.05], [-0.2, 0.15], [0.3, 0.2]] {
            let got = run2(f, [0.3, 0.2], eta);
            let want = g(&eta);
            for (j, (a, b)) in got.iter().zip(&want).enumerate() {
                if a[0].to_bits() != b.to_bits() {
                    bad.push(format!("{name} at {eta:?} out {j}: plan {} native {b}", a[0]));
                }
            }
        }
    }
    assert!(bad.is_empty(), "{}", bad.join("\n"));
}

/// Every field of a dose a recording can read keys its subject's plan (#2786 review #4):
/// `implied` (with each of its three fields), `evid4` and `off_at` each move the descriptor,
/// and a dose list equal in all of them does not. Dies when any one leaves `subject_desc`.
#[test]
fn every_dose_field_a_recording_reads_keys_the_plan() {
    let _resets = resets_shared();
    use crate::types::{DoseEvent, ImpliedDose, Subject};
    let base = || {
        let mut s = Subject::default();
        s.doses = vec![
            DoseEvent::new(0.0, 100.0, 1, 0.0, false, 0.0),
            DoseEvent::new(24.0, 100.0, 1, 0.0, false, 0.0),
        ];
        s
    };
    let imp = |parent: usize, param_time: f64, gov_time: f64| {
        Some(ImpliedDose { parent, param_time, gov_time })
    };
    let with = |f: &dyn Fn(&mut DoseEvent)| {
        let mut s = base();
        f(&mut s.doses[1]);
        subject_desc(&s)
    };
    let plain = subject_desc(&base());
    assert_eq!(plain, with(&|_| {}), "an unchanged list keys equal");
    let implied = with(&|d| d.implied = imp(0, 24.0, 24.0));
    let variants = [
        ("implied", implied.clone()),
        ("parent", with(&|d| d.implied = imp(1, 24.0, 24.0))),
        ("param_time", with(&|d| d.implied = imp(0, 25.0, 24.0))),
        ("gov_time", with(&|d| d.implied = imp(0, 24.0, 25.0))),
        ("evid4", with(&|d| d.evid4 = true)),
        ("off_at", with(&|d| d.off_at = 30.0)),
    ];
    for (i, (name, d)) in variants.iter().enumerate() {
        assert_ne!(*d, plain, "{name} keys apart from the plain dose");
        for (other, e) in &variants[i + 1..] {
            assert_ne!(d, e, "{name} and {other} key apart");
        }
    }
}

/// A kept forward is adopted only by the plan that made it, identified by a process-unique
/// serial and not by its address (#2786 review #7): a freed plan's address is reused, and an
/// unrelated plan whose inputs match (eta = 0 at the initial theta) would adopt the stale forward.
/// Two live plans of one shape stand for the ABA pair: equal layout, buffer length and inputs,
/// differing in identity alone, so only the identity check can refuse. Dies when the check
/// goes back to an address, or to none.
#[test]
fn a_kept_forward_is_adopted_only_by_the_plan_that_made_it() {
    let _resets = resets_shared();
    let (a, b) = (square_plan(), square_plan());
    assert!(a.exact && b.exact && a.layout == b.layout);
    assert_ne!(a.serial, b.serial, "serials are unique");
    let owner = 0x5eed_0007usize;
    let keep = |p: &Plan| {
        kept_lock(owner).insert(
            owner,
            Kept {
                plan: p.serial,
                layout: p.layout,
                buf: vec![0.0; p.n_slots * p.lanes],
                scope: 0,
                model: 0,
            },
        );
    };
    let eta = [0.0, 0.0];
    keep(&a);
    assert!(b.adopt(owner, b.layout, &[], &eta).is_none(), "another plan's forward is refused");
    assert!(
        a.adopt(owner, a.layout, &[], &eta).is_some(),
        "its own is adopted (the refusal above was the identity, not the inputs)"
    );
    assert!(a.adopt(owner, a.layout, &[], &eta).is_none(), "and taken once");
}

/// A dropped model leaves nothing behind in the process-wide caches (#2786 review): the
/// templates it planned go, the chunk programs only its plans ran are freed (the chunk cache
/// holds them weakly), and a program's native code is freed with its last user. Dies when
/// `drop_model` leaves its templates in `templates()`, when the chunk cache owns its programs,
/// or when a compiled kernel's module is never freed.
#[test]
fn the_caches_shrink_when_a_model_drops() {
    let _resets = resets_shared();
    let subject = crate::types::Subject::default();
    let m = crate::types::test_helpers::analytical_model(crate::types::GradientMethod::default());
    let id = m.plan_id.get();
    // A structure no other test records, so the counts below are this model's alone: templates
    // are shared by shape, and `a_structure_other_than_the_template_is_recorded_afresh` records
    // the 23-step chain this used to, so whichever ran first owned the template (#3041).
    let family =
        SubjectKey::new(&m, &subject, 1, 2).with_variant(Desc::of_value(&0xcac4_e5u64)).family();
    let rec = recorded(&family, || {
        let et: Vec<Tr> = (0..2).map(|k| Tr::eta(k, 1.0)).collect();
        let mut x = et[0];
        for _ in 0..37 {
            x = x * et[1] + et[0];
        }
        Some(vec![x.reg()])
    })
    .expect("records");
    let plan = rec.plan(l2(), 2, 0).expect("plans");
    assert_eq!(templates_of(id), 1, "the model's template is cached");
    let prog = plan
        .calls
        .iter()
        .find_map(|c| match c {
            Call::Chunk { prog, .. } => Some(prog.clone()),
            _ => None,
        })
        .expect("a chunk call");
    let mine = Arc::downgrade(&prog);
    let held_by_cache = |w: &std::sync::Weak<ChunkProgram>| {
        chunk_cache().lock().unwrap().values().flatten().any(|o| o.ptr_eq(w))
    };
    assert!(held_by_cache(&mine), "the program is shared by structure");
    // Compile it, so there is native code to free.
    let k = prog.get(l2(), Sweep::Forward).expect("a kernel");
    k.promote(true, "none");
    assert_ne!(k.native.load(std::sync::atomic::Ordering::Acquire), 0);
    drop((k, prog, plan));
    let freed0 = KERNELS_FREED.with(std::cell::Cell::get);
    // The template still holds the plan, so the program lives until the model goes.
    assert!(mine.upgrade().is_some(), "the template's plan runs it");
    drop(m);
    assert_eq!(templates_of(id), 0, "the dropped model's templates go");
    assert!(mine.upgrade().is_none(), "the program is freed");
    assert!(!held_by_cache(&mine), "no dead entry stays in the cache");
    assert!(KERNELS_FREED.with(std::cell::Cell::get) > freed0, "its native code is freed with it");
}

/// A bad mark is the subject's for every thread and every later caller, not for whichever
/// thread looked it up last (#2786 review): a thread's last-subject entry is dropped when the
/// mark is written, and a recording that finishes afterwards does not replace the mark.
/// Mutation: drop the `GENERATION` bump and the `LAST` reset from `mark_bad` -> the lookup
/// right after it still finds the plan; let `add` replace a `None` -> the lookup after the
/// second `add` finds a plan again, on this thread and on another.
#[test]
fn a_bad_mark_outlives_the_cached_plan_and_a_late_add() {
    let _resets = resets_shared();
    let subject = crate::types::Subject::default();
    let m = crate::types::test_helpers::analytical_model(crate::types::GradientMethod::default());
    let key = SubjectKey::new(&m, &subject, 1, 2).with_variant(Desc::of_value(&0xbad_0001u64));
    add(&key, square_plan());
    assert!(matches!(lookup(&key), Lookup::Found(_)), "fixture: cached");
    mark_bad(&key, "forced");
    assert!(matches!(lookup(&key), Lookup::Bad), "the thread that cached the plan sees the mark");
    // A recording that was in flight when the mark landed serves its caller, and stores nothing.
    let served = add(&key, square_plan());
    assert_eq!(served.len(), 1, "the caller still has a plan to serve from");
    assert!(matches!(lookup(&key), Lookup::Bad), "a late add leaves the mark");
    std::thread::scope(|s| {
        s.spawn(|| assert!(matches!(lookup(&key), Lookup::Bad), "another thread"))
            .join()
            .expect("lookup");
    });
}

/// A finished fit's templates, families and kept forwards leave with its scope; the model's
/// scope-`0` state is not what they are keyed under (#2786 review): many fits of one model leave
/// the caches as they found them, and another fit's kept forward stays.
/// Mutation: key a family under scope `0` again (`SubjectKey::family`) -> the template's owner is
/// `(0, id)` and `templates_of` stays 1 after every fit; stop `drop_scope` clearing the fit's
/// kept forwards, or let `drop_model` clear them all -> the `kept_in` counts below.
#[test]
fn a_finished_fits_templates_and_kept_forwards_leave_with_its_scope() {
    let _resets = resets_shared();
    let m = crate::types::test_helpers::analytical_model(crate::types::GradientMethod::default());
    let id = m.plan_id.get();
    let (a, b) = (vec![crate::types::Subject::default()], vec![crate::types::Subject::default()]);
    let guard_b = register(&m, &b);
    let scope_of =
        |s: &[crate::types::Subject]| registered(s.as_ptr() as usize).expect("registered").1;
    let scope_b = scope_of(&b);
    let keep = |owner: usize, scope: u64| {
        kept_lock(owner).insert(
            owner,
            Kept { plan: 0, layout: l2(), buf: vec![0.0; 4], scope, model: m.plan_id.get() },
        );
    };
    keep(b.as_ptr() as usize, scope_b);
    for round in 0..4 {
        // On a thread that runs no fit: a registration inside a fit of the model joins it.
        let guard = super::in_fit(0, || register(&m, &a));
        let scope_a = scope_of(&a);
        assert_ne!(scope_a, scope_b, "each fit has a scope of its own");
        // A structure no other test records, so the counts are this model's alone.
        let family =
            SubjectKey::new(&m, &a[0], 1, 2).with_variant(Desc::of_value(&0xf17_0001u64)).family();
        assert_eq!(family.scope, scope_a, "the family belongs to the fit");
        let rec = recorded(&family, || {
            let et: Vec<Tr> = (0..2).map(|k| Tr::eta(k, 1.0)).collect();
            let mut x = et[0];
            for _ in 0..(11 + round) {
                x = x * et[1] + et[0];
            }
            Some(vec![x.reg()])
        })
        .expect("records");
        rec.plan(l2(), 2, 0).expect("plans");
        keep(a.as_ptr() as usize, scope_a);
        assert_eq!(templates_of(id), 1, "round {round}: the fit's template");
        assert_eq!(kept_in(scope_a), 1);
        drop(guard);
        assert_eq!(templates_of(id), 0, "round {round}: it left with the fit");
        assert_eq!(kept_in(scope_a), 0, "round {round}: so did its forward");
        assert!(lock_families().keys().all(|k| k.model != id), "round {round}: and its family");
        // Another model dropping is not this fit's business.
        drop_model(u64::MAX);
        assert_eq!(kept_in(scope_b), 1, "round {round}: B keeps its own");
    }
    drop(guard_b);
    assert_eq!(kept_in(scope_b), 0, "B's leaves with B");
}

/// `drop_model` frees the dropped model's unregistered kept forwards and no other model's
/// (#2786 round 2, finding 10). Mutation: `clear_kept(|k| k.scope == 0)` in `drop_model` (the
/// old `clear_kept(0)`) -> the dropped model's forward stays.
///
/// The entries sit under a scope of their own, not the unregistered scope 0: `reset()` clears
/// scope 0, and another test calling it concurrently removed the second model's forward
/// (~1 run in 20 of the ferx-model lib tests, #3041). `drop_model` clears by model, whatever
/// the scope, so the property under test is unchanged.
#[test]
fn drop_model_clears_only_its_own_kept_forwards() {
    let _resets = resets_shared();
    let (ma, mb) = (0x7a_0001u64, 0x7a_0002u64);
    let (oa, ob) = (0x7a_1001usize, 0x7a_1002usize);
    let scope = 0x7a_5c0e_u64;
    let put = |o: usize, model: u64| {
        kept_lock(o).insert(o, Kept { plan: 0, layout: l2(), buf: vec![0.0; 4], scope, model });
    };
    put(oa, ma);
    put(ob, mb);
    drop_model(ma);
    assert!(!kept_lock(oa).contains_key(&oa), "the dropped model's forward is gone");
    assert!(kept_lock(ob).contains_key(&ob), "another model's forward stays");
    drop_model(mb);
    assert!(!kept_lock(ob).contains_key(&ob));
}

/// `reset_model` is `reset` for one model: it forgets that model's unregistered (scope `0`)
/// kept forwards and bad marks, and leaves both another model's and its own under a fit's
/// scope. The ferx-core tests that need a fresh recording call it, so they no longer empty the
/// tables under every test beside them. Mutations: drop `scope == 0` from its predicate -> the
/// fit-scoped entry goes; drop the model test -> the other model's entries go.
#[test]
fn reset_model_forgets_only_its_own_unregistered_state() {
    let _resets = resets_shared();
    let parse = || {
        crate::parser::model_parser::parse_model_string(
            "[parameters]\n  theta TVCL(4.0, 0.1, 100.0)\n  theta TVV(30.0, 1.0, 500.0)\n  \
             omega ETA_CL ~ 0.09\n  sigma PROP ~ 0.01\n[individual_parameters]\n  \
             CL = TVCL * exp(ETA_CL)\n  V = TVV\n[structural_model]\n  \
             ode(states=[central])\n[odes]\n  d/dt(central) = -(CL/V) * central\n\
             [scaling]\n  y = central / V\n[error_model]\n  DV ~ proportional(PROP)\n",
        )
        .expect("parses")
    };
    let (a, b) = (parse(), parse());
    let (ma, mb) = (a.plan_id.get(), b.plan_id.get());
    assert_ne!(ma, mb, "two parses are two models");
    let fit_scope = 0x7a_5c0f_u64;
    // (forward address, scope, model): A's unregistered, A's under a fit, B's unregistered.
    let entries = [(0x7a_2001usize, 0, ma), (0x7a_2002, fit_scope, ma), (0x7a_2003, 0, mb)];
    for &(o, scope, model) in &entries {
        kept_lock(o).insert(o, Kept { plan: 0, layout: l2(), buf: vec![0.0; 4], scope, model });
        bad_models().write().unwrap().insert((scope, model), "test".into());
    }
    reset_model(&a);
    let kept: Vec<bool> = entries.iter().map(|e| kept_lock(e.0).contains_key(&e.0)).collect();
    let bad: Vec<bool> =
        entries.iter().map(|e| bad_models().read().unwrap().contains_key(&(e.1, e.2))).collect();
    assert_eq!(kept, [false, true, true], "kept forwards: A's unregistered one only");
    assert_eq!(bad, [false, true, true], "bad marks: A's unregistered one only");
    drop(a);
    drop(b);
    drop_scope(fit_scope);
    assert!(entries.iter().all(|e| !kept_lock(e.0).contains_key(&e.0)), "cleaned up");
}

/// The kept table's lock is taken from `Drop` (`drop_scope`, `Prints::drop`): one poisoned by a
/// panic elsewhere must not turn a drop into a second panic (#2786 round 2, finding 9).
/// Mutation: `.lock().unwrap()` in `KeptShard::lock` -> the drop panics.
#[test]
fn a_poisoned_kept_table_does_not_panic_a_scope_drop() {
    let _resets = resets_shared();
    let h = std::thread::spawn(|| {
        let _g = kept_table()[0].lock();
        panic!("poison the kept table");
    });
    assert!(h.join().is_err());
    assert!(kept_table()[0].0.is_poisoned());
    drop_scope(0x7a_ffff);
    drop_model(0x7a_fffe);
    assert_eq!(kept_in(0x7a_ffff), 0);
    kept_table()[0].0.clear_poison();
}

/// Each scope settles its own way: a point's failure is counted (the call took finite
/// differences) and not condemned, so a later call is re-served; a repelled point is neither
/// counted nor condemned; the model's failure marks the model (#2786 round 2, finding 1).
/// Mutations: drop `note_failure` from the `Point` arm -> not counted; make `Point` mark bad ->
/// not re-served; count `Repelled` -> the count is 1 after it.
#[test]
fn settling_a_failure_counts_a_point_declines_a_repelled_point_and_marks_a_model() {
    let _resets = resets_shared();
    let new_model =
        || crate::types::test_helpers::analytical_model(crate::types::GradientMethod::default());
    let subs = vec![crate::types::Subject::default()];
    let key = |m: &crate::types::CompiledModel, tag: u64| {
        SubjectKey::new(m, &subs[0], 0, 0).with_variant(Desc::of_value(&tag))
    };
    // A repelled point: nothing noted, nothing marked.
    let m = new_model();
    let _g = register(&m, &subs);
    let k = key(&m, 0x5e_0010);
    settle_failure(&k, "overflowed", FailScope::Repelled);
    assert!(matches!(lookup(&k), Lookup::Missing));
    assert!(plan_failure_counts(&m, &subs).is_none());
    // A point's failure: counted, not condemned, and the next call is served.
    settle_failure(&k, "no steady state", FailScope::Point);
    assert!(matches!(lookup(&k), Lookup::Missing), "not condemned");
    let c = plan_failure_counts(&m, &subs).expect("counted");
    assert_eq!((c.any, c.inner, c.outer), (1, 1, 1));
    assert_eq!(c.why, "no steady state");
    add(&k, square_plan());
    assert!(matches!(lookup(&k), Lookup::Found(_)), "re-served");
    // The model's failure marks the model, and every subject's key with it.
    let m2 = new_model();
    let _g2 = register(&m2, &subs);
    let k2 = key(&m2, 0x5e_0011);
    settle_failure(&k2, "unsupported", FailScope::Model);
    assert!(matches!(lookup(&k2), Lookup::Bad));
    assert!(model_bad(&key(&m2, 0x5e_0012)).is_some(), "the model is bad");
    assert!(model_bad(&k).is_none(), "another model is not");
}

/// A failure at a point whose recorded values overflowed — the individual parameters, an
/// intermediate, a `NaN` guard — is the point's alone and is repelled, whatever it names: a
/// predictor that bailed ("the recorder returned None", the subject's scope on a sane point) and
/// a record-time run that failed (`Point`) alike; and a recording whose values were not all
/// finite says so (`finite()`), so a plan is not condemned for failing to serve at its own
/// point there (#2786 round 2, finding 2). The control side of each gate is asserted: on finite
/// values the scopes stay. Mutation: drop the `nonfinite` flag from `Rec::store` -> every
/// overflow row reads its finite-side scope.
#[test]
fn a_failure_at_an_overflowed_point_is_repelled_and_a_finite_one_keeps_its_scope() {
    let _resets = resets_shared();
    let overflow = || Tr::eta(0, 800.0).exp();
    let fine = || Tr::eta(0, 1.0).exp();
    // A bailing predictor.
    let _rec = begin();
    let x = overflow();
    assert!(!x.recorded().is_finite());
    assert_eq!(end(None).err().expect("fails").1, FailScope::Repelled);
    let _rec = begin();
    let _ = fine();
    assert_eq!(end(None).err().expect("fails").1, FailScope::Subject);
    // A record-time run that failed.
    let _rec = begin();
    let _ = overflow();
    fail_here("run");
    assert_eq!(end(Some(vec![])).err().expect("fails").1, FailScope::Repelled);
    let _rec = begin();
    let _ = fine();
    fail_here("run");
    assert_eq!(end(Some(vec![])).err().expect("fails").1, FailScope::Point);
    // The model's own failure is not the point's, overflowed or not.
    let _rec = begin();
    let _ = overflow();
    fail("unsupported".into());
    assert_eq!(end(Some(vec![])).err().expect("fails").1, FailScope::Model);
    // A recording that succeeds says whether its values were all finite: the guard NaN of
    // `inf - inf` is one even where every output is finite.
    let _rec = begin();
    let (big, one) = (overflow(), fine());
    let nan = big - big;
    let rec = end(Some(vec![one.reg(), nan.reg()])).expect("records");
    assert!(!rec.finite());
    let _rec = begin();
    let one = fine();
    let rec = end(Some(vec![one.reg()])).expect("records");
    assert!(rec.finite());
}

/// A subject whose structure is not its family's template's is recorded afresh, never failed: the
/// replay that meets another structure ("another structure than its template") is discarded by
/// [`recorded`], which records again without the template. The control side asserts the replay
/// engages for the template's own structure (`REPLAYS`), so the mismatch below is a replay that
/// ended, not one that never started. Mutation: return the replay's `Err` from `recorded`
/// instead of recording afresh -> `expect("records afresh")` fails.
#[test]
fn a_structure_other_than_the_template_is_recorded_afresh() {
    let _resets = resets_shared();
    let subject = crate::types::Subject::default();
    let m = crate::types::test_helpers::analytical_model(crate::types::GradientMethod::default());
    let family =
        SubjectKey::new(&m, &subject, 1, 2).with_variant(Desc::of_value(&0x7e_4411u64)).family();
    let chain = |n: usize| {
        move || {
            let et: Vec<Tr> = (0..2).map(|k| Tr::eta(k, 1.0)).collect();
            let mut x = et[0];
            for _ in 0..n {
                x = x * et[1] + et[0];
            }
            Some(vec![x.reg()])
        }
    };
    let replays = || REPLAYS.with(std::cell::Cell::get);
    let first = recorded(&family, chain(23)).expect("records");
    first.plan(l2(), 2, 0).expect("plans");
    // The template's own structure replays.
    let before = replays();
    let same = recorded(&family, chain(23)).expect("records");
    same.plan(l2(), 2, 0).expect("plans");
    assert_eq!(replays(), before + 1, "the same structure replays");
    // Another structure: the replay ends at its first unmet decision, and the subject records
    // afresh.
    let before = replays();
    let other = recorded(&family, chain(5)).expect("records afresh");
    assert_eq!(replays(), before, "the other structure is not a replay");
    assert_eq!(other.outs.len(), 1);
    let plan = other.plan(l2(), 2, 0).expect("plans");
    // And it computes its own structure: `x ← x·η₁ + η₀`, five times from `η₀`, at (0.3, 0.2).
    let (e0, e1) = (0.3, 0.2);
    let mut want = e0;
    for _ in 0..5 {
        want = want * e1 + e0;
    }
    let l = l2().lanes();
    let mut u = vec![0.0; 2 * l];
    for (k, e) in [e0, e1].into_iter().enumerate() {
        u[k * l] = e;
        u[k * l + 1 + k] = 1.0;
    }
    let mut du = vec![0.0; 2 * l];
    plan.forward_layout(l2(), &u, &[], &mut du).expect("runs");
    close(du[0], want, "the afresh recording's value");
}

/// A family whose structure changes at every point (an event time that moves with η: a modeled
/// infusion duration crossing the observations) keeps no template once it is unstable. Its first
/// structure leaves one; at the `UNSTABLE_AFTER`th replay that meets another structure the
/// templates it kept are released — from its replay list and from the template map, whose key is
/// the structure and so bounds nothing — and twenty structures leave none, each of which would
/// otherwise be a recording kept for the rest of the fit. Every plan still computes its own
/// structure. Mutations: drop the `misses >= UNSTABLE_AFTER` early return in `recorded` -> the
/// replays go on and `misses` passes `UNSTABLE_AFTER`; drop the release in `missed` -> the
/// templates of the first structures stay kept.
#[test]
fn an_unstable_family_releases_its_templates() {
    let _resets = resets_shared();
    let subject = crate::types::Subject::default();
    let m = crate::types::test_helpers::analytical_model(crate::types::GradientMethod::default());
    let family =
        SubjectKey::new(&m, &subject, 1, 2).with_variant(Desc::of_value(&0x7e_4412u64)).family();
    let owner = Some((family.scope, family.model));
    let kept = || {
        templates()
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .values()
            .flatten()
            .filter(|t| t.owner == owner)
            .count()
    };
    let chain = |n: usize| {
        move || {
            let et: Vec<Tr> = (0..2).map(|k| Tr::eta(k, 1.0)).collect();
            let mut x = et[0];
            for _ in 0..n {
                x = x * et[1] + et[0];
            }
            Some(vec![x.reg()])
        }
    };
    let (e0, e1) = (0.3, 0.2);
    let l = l2().lanes();
    let mut u = vec![0.0; 2 * l];
    for (k, e) in [e0, e1].into_iter().enumerate() {
        u[k * l] = e;
        u[k * l + 1 + k] = 1.0;
    }
    for n in 1..=20 {
        let plan = recorded(&family, chain(n)).expect("records").plan(l2(), 2, 0).expect("plans");
        let mut want = e0;
        for _ in 0..n {
            want = want * e1 + e0;
        }
        let mut du = vec![0.0; 2 * l];
        plan.forward_layout(l2(), &u, &[], &mut du).expect("runs");
        close(du[0], want, "each structure's own value");
        if n == 1 {
            assert_eq!(kept(), 1, "a family's first structure leaves a template");
        }
    }
    let f = lock_families().get(&family).cloned().expect("the family is known");
    assert_eq!(f.misses, UNSTABLE_AFTER, "replays stop once the family is unstable");
    assert!(f.alts.is_empty(), "an unstable family replays nothing");
    assert_eq!(kept(), 0, "an unstable family's templates are released");
}

/// What a recording that declines the exact linear path leaves behind: nothing. The state of
/// the recording after `restore` is what it was at `snapshot` — instructions, registers, the
/// literal pool, hash-consing, loop calls, chunk marks, the guard and the template trace — and
/// recording the same expression again takes the same registers as the first time. Mutations:
/// leave the guard (`self.guard = s.guard`) -> the guard differs; leave the pool or the literals
/// in `cse` -> the re-recorded literal has no pool entry or reads a dead register; truncate
/// `code` but not `n_regs` -> the registers differ.
#[test]
fn restoring_a_recording_undoes_everything_recorded_since() {
    let _resets = resets_shared();
    let _rec = begin();
    let x = Tr::eta(0, 0.7);
    let y = x * Tr::k(2.5);
    let snap = rec(|r| r.snapshot());
    let shape = |r: &Rec| {
        (
            r.code.len(),
            r.n_regs,
            r.pool.clone(),
            r.loops.len(),
            r.marks.clone(),
            r.guard,
            r.guarded.len(),
            r.cse.len(),
            r.lits.len(),
        )
    };
    let at_snapshot = rec(|r| shape(r));
    // Something of everything: a literal, a dependent node, a guard, a chunk mark.
    let speculate = || {
        let z = (y + Tr::k(7.25)).exp();
        Tr::guard_cmp(z, ir::Cc::Gt, Tr::k(0.5));
        <Tr as crate::sens::num::RecHooks>::chunk_mark();
        z
    };
    let first = speculate();
    let after = rec(|r| shape(r));
    assert_ne!(after, at_snapshot, "the speculation recorded something");
    assert!(rec(|r| r.guard).is_some(), "and a guard");
    rec(|r| r.restore(snap));
    assert_eq!(rec(|r| shape(r)), at_snapshot, "restored");
    // The same recording again takes the same registers and the same shape.
    let second = speculate();
    assert_eq!(second.reg(), first.reg(), "the same registers");
    assert_eq!(rec(|r| shape(r)), after, "the same shape");
    end(Some(vec![second.reg()])).expect("records");
}

/// A cut loop body gives its registers back: the next instruction takes the body's first one, and
/// an expression the body had made is made again outside it. How many there were is a decision
/// of the template trace, so a subject whose body took another number does not replay it, though
/// every instruction outside the body is the same. Mutations: `Rec::free_regs` not dropping the
/// body's hash-consing entries -> the outer `x·x` is the body's dead register; not recording its
/// decision -> the longer body replays.
#[test]
fn a_cut_bodys_registers_are_free_again_and_part_of_the_structure() {
    let _resets = resets_shared();
    let subject = crate::types::Subject::default();
    let m = crate::types::test_helpers::analytical_model(crate::types::GradientMethod::default());
    let family =
        SubjectKey::new(&m, &subject, 1, 2).with_variant(Desc::of_value(&0x7e_4413u64)).family();
    let with_body = |vars: usize| {
        move || {
            let x = Tr::eta(0, 0.7) * Tr::eta(1, 1.1);
            let (code, reg) = rec(|r| (r.code.len(), r.n_regs));
            for _ in 0..vars {
                node(None, |d| Flat::LoadK { d, c: 1.0 });
            }
            let inside = x * x;
            assert_eq!(inside.reg(), reg + vars as u32);
            rec(|r| {
                r.cut(code);
                r.free_regs(reg);
            });
            let outside = x * x;
            assert_eq!(outside.reg(), reg, "the body's first register");
            assert_eq!(rec(|r| r.code.len()), code + 1, "made again");
            Some(vec![outside.reg()])
        }
    };
    let replays = || REPLAYS.with(std::cell::Cell::get);
    recorded(&family, with_body(1)).expect("records").plan(l2(), 2, 0).expect("plans");
    let before = replays();
    recorded(&family, with_body(1)).expect("records").plan(l2(), 2, 0).expect("plans");
    assert_eq!(replays(), before + 1, "the same body replays");
    recorded(&family, with_body(2)).expect("records afresh").plan(l2(), 2, 0).expect("plans");
    assert_eq!(replays(), before + 1, "another body is another structure");
}

/// A template trace gives back what was pushed, wherever its registers lie, and cutting it back
/// to a place leaves what a trace of the decisions before it is. Mutations: `Trace::push` taking
/// an immediate for zero, or a difference past its bits for one that fits; `Trace::truncate`
/// keeping `reg` -> the decision pushed after it reads back another register.
#[test]
fn a_trace_reads_back_its_decisions() {
    let far = u32::MAX;
    let steps: Vec<Step> = vec![
        ((1, 0, 0, 0), 0, true),
        ((T_CMP + 5, 3, 0, 0), 4, true),
        ((T_BODY, 4, 90_000, 0), 4, false),
        ((255, 4 + (1 << 17) - 1, 4, 0), 200, true),
        ((255, 200 + (1 << 17), 200, 0), 200, true),
        ((7, 200, 0, 0), 1 << 20, false),
        ((7, 1 << 20, 0, 0), 1 << 20, false),
        ((7, 1 << 20, (1 << 20) - (1 << 17), 0), 1 << 20, false),
        ((7, 0, far - 1, 0), 1, true),
        ((7, 0, 1, 2.5f64.to_bits()), 2, true),
        ((7, 0, 1, 0), 3, false),
    ];
    let of = |s: &[Step]| {
        let mut t = Trace::default();
        s.iter().for_each(|&s| t.push(s));
        t
    };
    let read = |t: &Trace| {
        let (mut at, mut out) = (TraceAt::default(), Vec::new());
        while let Some((s, next)) = t.get(at) {
            out.push(s);
            at = next;
        }
        assert_eq!(at, t.end());
        out
    };
    let mut t = of(&steps);
    assert_eq!(read(&t), steps);
    // One past the bits, two with a far register, one whose operand reads as a word's mark of
    // none, and the immediate; not the one among them that has no second operand.
    assert_eq!(t.wide.len(), 5);
    let short = of(&steps[..5]);
    assert!(t.agrees(&short, short.end()) && !short.agrees(&t, t.end()));
    assert!(!of(&steps[1..]).agrees(&t, short.end()));
    let mut other = steps.clone();
    other[9].0 .3 = 3.5f64.to_bits();
    assert!(!of(&other).agrees(&t, t.end()), "another immediate");
    t.truncate(short.end());
    t.push(steps[10]);
    assert_eq!(read(&t), [&steps[..5], &steps[10..]].concat());
}

/// A packed function is the function: every kind of operand list, offsets that go back and wrap
/// (a rows kernel's lie below its buffers), equal instructions apart in their operands only. And
/// it is small: a sum of products packs to under a quarter. Mutations: `Packed::new` not zeroing
/// a kind's offset (the kinds grow past the bound), or taking an offset's difference from zero
/// where `unpack` takes it from the last.
#[test]
fn a_packed_function_unpacks_to_itself() {
    use ir::{Inst, Shim1};
    let mut f = ir::Func::new(4);
    f.insts = vec![
        Inst::Load { arg: 0, off: 7 },
        Inst::Load { arg: 12, off: 0u32.wrapping_sub(40) },
        Inst::Load { arg: 0, off: 3 },
        Inst::Const(2.5f64.to_bits()),
        Inst::Sub(0, 2),
        Inst::Sub(2, 0),
        Inst::Cmp(ir::Cc::Lt, 4, 3),
        Inst::Select(6, 0, 5),
        Inst::Call1(Shim1::ExpRel(2), 7),
        Inst::Gamma { kind: crate::stats::special::Bivariate::GammaQ, i: 1, j: 2, a: 0, x: 8 },
        Inst::HostArg(9),
        Inst::HostOut(3),
        Inst::Store { arg: 3, off: u32::MAX, v: 11 },
        Inst::Store { arg: 3, off: 0, v: 0 },
    ];
    let p = ir::Packed::new(&f).unpack();
    assert_eq!((p.n_args, &p.insts), (4, &f.insts));
    let mut g = ir::Func::new(4);
    for i in 0..1000u32 {
        g.insts.push(Inst::Load { arg: 0, off: 4 * i });
        g.insts.push(Inst::Mul(3 * i, (3 * i).saturating_sub(1)));
        g.insts.push(Inst::Add(3 * i + 1, 3 * i));
    }
    let p = ir::Packed::new(&g);
    assert_eq!(p.unpack().insts, g.insts);
    let whole = g.insts.len() * std::mem::size_of::<Inst>();
    assert!(p.bytes() * 4 < whole, "{} B of {whole}", p.bytes());
}

/// A right-hand side that reads a value kept from another recording reads a register the
/// recording never made: the body's capture of it fails the recording, where `live_code` once
/// indexed past its registers. Mutation: `ode_loop::fail_stale` doing nothing -> a panic.
#[test]
fn a_value_from_another_recording_fails_the_recording() {
    let _resets = resets_shared();
    let stale = {
        let _rec = begin();
        let mut x = Tr::eta(0, 0.5);
        for _ in 0..500 {
            x = x + Tr::eta(0, 0.5);
        }
        end(Some(vec![x.reg()])).expect("records");
        x
    };
    let _rec = begin();
    let p = [Tr::eta(0, 0.1)];
    let u0 = [Tr::from_f64(1.0) + p[0]];
    let rhs = |u: &[Tr], _: &[Tr], _t: Tr, du: &mut [Tr]| du[0] = -stale * u[0] * u[0];
    let opts = crate::ode::solver::OdeSolverOptions {
        method: crate::ode::solver::OdeMethod::Rk45,
        auto_switch: false,
        ..Default::default()
    };
    let mut auto = crate::ode::solver::OdeAutoSwitchState::default();
    let out = Tr::ode_segment(&rhs, &u0, (0.0, 1.0), &p, &[1.0], &[], &opts, &mut auto)
        .map(|(hard, _)| hard.iter().flat_map(|s| s.u.iter().map(|v| v.reg())).collect());
    let failed = end(out);
    assert_eq!(failed.err().expect("the recording fails").1, FailScope::Subject);
}

/// A right-hand side that is not affine in the state is a decline of the exact linear path, not a
/// failure of the recording: `affine_parts` says so (`false`), leaves no guard behind (its call on
/// the state's placeholder would have required `u > 0.5` of the variable), and the recording
/// ends `Ok`. Mutation: fail the recording there instead (`fail_subject`) -> `end` is `Err`;
/// skip the restore -> the guard on the placeholder state stays and `guard` is `Some`.
#[test]
fn a_right_hand_side_not_affine_in_the_state_declines_without_a_trace() {
    let _resets = resets_shared();
    let _rec = begin();
    // `f = −u²` with a branch on the state: not affine, and the branch would guard the variable.
    let rhs = |u: &[Tr], _p: &[Tr], _t: Tr, f: &mut [Tr]| {
        Tr::guard_cmp(u[0], ir::Cc::Gt, Tr::k(0.5));
        f[0] = -(u[0] * u[0]);
    };
    let (mut a, mut b) = (vec![Tr::k(0.0)], vec![Tr::k(0.0)]);
    assert!(!affine_parts(&rhs, &[], 0.0, &mut a, &mut b));
    assert!(rec(|r| r.guard).is_none(), "no guard on the variable stays");
    assert!(rec(|r| r.failed.is_none()), "the recording has not failed");
    let ok = end(Some(vec![])).expect("the recording ends Ok");
    assert!(ok.guard.is_none());
    // The control side: an affine right-hand side is served.
    let _rec = begin();
    let aff = |u: &[Tr], _p: &[Tr], _t: Tr, f: &mut [Tr]| f[0] = -(Tr::k(0.3) * u[0]);
    let (mut a, mut b) = (vec![Tr::k(0.0)], vec![Tr::k(0.0)]);
    assert!(affine_parts(&aff, &[], 0.0, &mut a, &mut b));
    end(Some(vec![])).expect("records");
}

/// `y' = −p·y²` under `OdeMethod::Linear`, the exact linear path's request on a right-hand side it
/// cannot take: the recording declines the path (counted: `declined`) and records the stepper
/// instead, and the plan carries the value and the η-derivatives of the integration — against the
/// `f64` solve and its central difference. Mutation: fail the recording on the non-affine
/// right-hand side -> `recorded` is `Err`.
#[test]
fn a_non_affine_system_on_the_linear_method_is_integrated_by_the_plan() {
    let _resets = resets_shared();
    fn solve<T: crate::sens::num::PkNum>(e0: T, e1: T) -> T {
        let k = |c: f64| T::from_f64(c);
        let p = [k(0.8) * e0.exp()];
        let u0 = [k(1.0) + k(0.2) * e1];
        let rhs = |u: &[T], p: &[T], _t: T, du: &mut [T]| du[0] = -(p[0] * u[0] * u[0]);
        let opts = crate::ode::solver::OdeSolverOptions {
            reltol: 1e-10,
            abstol: 1e-12,
            method: crate::ode::solver::OdeMethod::Linear,
            auto_switch: false,
            ..Default::default()
        };
        let mut auto = crate::ode::solver::OdeAutoSwitchState::default();
        crate::ode::solver::solve_ode_g_with_auto_state(
            &rhs,
            &u0,
            (0.0, 2.0),
            &p,
            &[2.0],
            &opts,
            &mut auto,
        )[0]
        .u[0]
    }
    let at = [0.3, 0.2];
    let _rec = begin();
    let et: Vec<Tr> = (0..2).map(|k| Tr::eta(k, at[k])).collect();
    let y = solve(et[0], et[1]);
    let rec = end(Some(vec![y.reg()])).expect("records: the path is declined, not failed");
    assert_eq!(rec.declined, 1, "the exact linear path declined once");
    let plan = rec.plan(l2(), 2, 0).expect("plans");
    let l = l2().lanes();
    let mut u = vec![0.0; 2 * l];
    for k in 0..2 {
        u[k * l] = at[k];
        u[k * l + 1 + k] = 1.0;
    }
    let mut du = vec![0.0; 2 * l];
    plan.forward_layout(l2(), &u, &[], &mut du).expect("runs");
    let f = |a: f64, b: f64| solve::<f64>(a, b);
    assert!(
        (du[0] - f(at[0], at[1])).abs() < 1e-9 * (1.0 + du[0].abs()),
        "value {} vs {}",
        du[0],
        f(at[0], at[1])
    );
    let h = 1e-3;
    for k in 0..2 {
        let (mut p, mut q) = (at, at);
        p[k] += h;
        q[k] -= h;
        let fd = (f(p[0], p[1]) - f(q[0], q[1])) / (2.0 * h);
        assert!((du[1 + k] - fd).abs() < 2e-5 * (1.0 + fd.abs()), "∂{k}: {} vs FD {fd}", du[1 + k]);
    }
}

/// The derivative of the fourth derivative of `ln Γ` — the tangent of `Unary::Tetragamma`, which
/// the recorder had no rule for (it failed the model) — is the next of `ln Γ`'s jet, `pentagamma`.
/// Recorded through `jacobian` (the right-hand side `f = ψ″(u)`, whose `∂f/∂u` is the tangent) and
/// run at another point. Mutation: the rule back to `fail(..)` -> `end` is `Err`; the jet at the
/// wrong order (`3` for `4`) -> the value is `tetragamma`, not `pentagamma`.
#[test]
fn the_tangent_of_tetragamma_is_pentagamma() {
    let _resets = resets_shared();
    use crate::stats::special::{pentagamma, tetragamma};
    let record_at = 1.7;
    let _rec = begin();
    let u0 = Tr::eta(0, record_at);
    let rhs = |u: &[Tr], _p: &[Tr], _t: Tr, f: &mut [Tr]| f[0] = u[0].tetragamma();
    let (mut f, mut jac, mut ft) = (vec![Tr::k(0.0)], vec![Tr::k(0.0)], vec![Tr::k(0.0)]);
    jacobian(&rhs, &[u0], &[], Tr::k(0.0), &mut f, &mut jac, &mut ft);
    close(f[0].recorded(), tetragamma(record_at), "ψ″ at the recording point");
    close(jac[0].recorded(), pentagamma(record_at), "its tangent at the recording point");
    let rec = end(Some(vec![f[0].reg(), jac[0].reg()])).expect("records: the rule exists");
    let plan = rec.plan(l2(), 2, 0).expect("plans");
    let l = l2().lanes();
    for x in [0.9, 2.4] {
        let mut u = vec![0.0; 2 * l];
        u[0] = x;
        u[1] = 1.0;
        let mut du = vec![0.0; 3 * l];
        plan.forward_layout(l2(), &u, &[], &mut du).expect("runs");
        close(du[0], tetragamma(x), &format!("ψ″({x}) from the plan"));
        close(du[l], pentagamma(x), &format!("its tangent at {x} from the plan"));
    }
}

/// The ODE driver reads values, and a recording reaches it only through `ode_segment`; a nested
/// dual over a recording has none, so nothing may integrate one. The instantiation is a compile
/// error (`integrate_resolved_g_inner`'s `const` assertion on `RecHooks::ODE_DRIVER_OK`); this
/// pins the flag itself: the recording type and every plain type integrate, a dual of a recording
/// — at any depth — does not. Mutation: `ODE_DRIVER_OK = true` on `DualT` -> the last two
/// assertions fail.
#[test]
fn only_a_recording_with_a_segment_rule_or_a_plain_type_reaches_the_ode_driver() {
    let _resets = resets_shared();
    use crate::sens::jet::DualT;
    use crate::sens::num::RecHooks;
    assert!(<Tr as RecHooks>::ODE_DRIVER_OK);
    assert!(<f64 as RecHooks>::ODE_DRIVER_OK);
    assert!(<DualT<1, f64> as RecHooks>::ODE_DRIVER_OK);
    assert!(<DualT<2, DualT<1, f64>> as RecHooks>::ODE_DRIVER_OK);
    assert!(!<DualT<1, Tr> as RecHooks>::ODE_DRIVER_OK);
    assert!(!<DualT<1, DualT<1, Tr>> as RecHooks>::ODE_DRIVER_OK);
}

/// A steady-state call whose map the recording cannot take (the map declines at the record
/// point) fails the recording as the point's: callers substitute a state for a `None` and keep
/// recording, which gave a plan with no steady state. Mutation: drop the `fail_here` in
/// `Tr::ss_fixed_point` -> `end` is `Ok`.
#[test]
fn a_steady_state_call_the_recording_cannot_take_fails_the_recording() {
    let _resets = resets_shared();
    use crate::sens::num::RecHooks;
    let _rec = begin();
    let declines: &dyn Fn(&[Tr]) -> Option<Vec<Tr>> = &|_| None;
    let out = <Tr as RecHooks>::ss_fixed_point(1, &[], &[0.0], &[declines], Box::new(|_| None));
    assert!(matches!(out, Some(None)), "the call is not taken");
    match end(Some(vec![])) {
        Err((_, scope)) => assert_eq!(scope, FailScope::Point),
        Ok(_) => panic!("the recording went on without the steady state"),
    }
}

/// Every `JetFn`'s native shim reaches its own jet at every order a plan reads: the shim table
/// listed indices 0..7 only, so `Exprel` (8) and `LnGamma` (9) read `NaN` in a compiled plan
/// (their recorded values were right). Each function's `k`-th derivative from a plan against
/// `JetFn::jet`. Mutation: shrink the shim table's index list back to `0..7` -> the last two
/// functions fail.
#[test]
fn every_jet_function_is_the_same_in_a_plan_as_in_its_table() {
    let _resets = resets_shared();
    use crate::sens::num::JetFn;
    for f in JetFn::ALL {
        for k in 0..=4u8 {
            let at = 0.7;
            let want = f.jet(at)[k as usize];
            let got = run2(|e| vec![e[0].jet_k(f, k)], [at, at], [at, at])[0][0];
            if want.is_nan() {
                continue;
            }
            close(got, want, &format!("{f:?} order {k}"));
        }
    }
}

/// `periodic_ss_fixed_point_g`'s affinity self-check is a branch on a difference against a
/// tolerance: a plan recorded at one point serves another (the check holds at both), where an
/// exact-value guard on the solution and on each cycle's result held at the recording point
/// alone (`run2` asserts the plan's checks hold at the second point). The fixed point itself is
/// the closed form `b / (1 − e^{−k·II})`. Mutation: `br_value` reads back on `u_ss` / `within`
/// -> the checks fail at the other point (or the function returned `None` under a recording).
#[test]
fn the_ss_affinity_self_check_holds_at_another_point() {
    let _resets = resets_shared();
    let ii = 12.0;
    let f = |e: &[Tr]| {
        let k = (e[0] * Tr::k(0.2) - Tr::k(1.5)).exp();
        let decay = (-(k * Tr::k(ii))).exp();
        let dose = Tr::k(5.0) * e[1].exp();
        let unforced = |u: &[Tr]| Some(vec![u[0] * decay]);
        let forced = |u: &[Tr]| Some(vec![u[0] * decay + dose]);
        let u =
            crate::dosing::periodic_ss_fixed_point_g::<Tr, _, _>(1, ii, 0.0, 0.0, unforced, forced)
                .expect("the affine map's fixed point");
        vec![u[0]]
    };
    let got = run2(f, [0.3, 0.2], [1.2, 0.9]);
    let k = (1.2f64 * 0.2 - 1.5).exp();
    let want = 5.0 * 0.9f64.exp() / (1.0 - (-k * ii).exp());
    close(got[0][0], want, "the fixed point at the second point");
}

/// Every native target a plan is compiled for probes its stack inline (#2786 review: the
/// analytic covariance R-matrix of a two-state ODE model segfaulted on Windows once its plan
/// reached the native tier). A frame past one page skips Windows' guard page without a probe;
/// Linux has no such requirement, so the crash cannot be reproduced here and this pins the
/// cause instead: the plan targets and the RHS JIT's take their flags from one
/// `jit::host_flags`, and every tier keeps the probe. Mutation: drop `enable_probestack` (or
/// build the plan target's flags from a fresh `settings::builder()` again, as before the fix)
/// -> the assertion names the tier.
#[test]
fn every_native_plan_tier_probes_its_stack() {
    let _resets = resets_shared();
    use cranelift_codegen::settings::ProbestackStrategy;
    for (quick, opt) in [(true, "none"), (true, "speed"), (false, "speed")] {
        let isa = plan_isa(quick, opt).expect("a host target");
        let f = isa.flags();
        assert!(f.enable_probestack(), "tier ({quick}, {opt}): no stack probes");
        assert_eq!(
            f.probestack_strategy(),
            ProbestackStrategy::Inline,
            "tier ({quick}, {opt}): probes not inline"
        );
    }
}

/// Forward over reverse (#2980) against reverse over forward, through every call kind's
/// reverse (the repeat call's walk back, the fixed point's transposed steps, the recorded
/// solve): at the first-order layout with two tangent directions on η, one sweep seeded with
/// `ū` on the outputs' value lanes must give, on each η adjoint's tangent lane `a`, what the
/// reverse seeded with `ū` on tangent lane `a` gives on the value lane — and on the value
/// lanes, that reverse's tangent-lane-`a` adjoint (the plain gradient `ūᵀ·∂y/∂η`). Every base
/// lane is compared, the η-dual lanes included, so a sub-plan reverse that dropped the
/// adjoints' tangents (or read the value lanes for them) shows on the second-order entries.
#[test]
fn every_call_kind_sweeps_forward_over_reverse_as_a_reverse_per_direction() {
    let _resets = resets_shared();
    let l1 = Layout { n: 2, m: 0, th: false, wide: false, tan: 0 };
    const K: usize = 2;
    let lt = Layout { tan: K as u8, ..l1 };
    let (lb, l) = (l1.lanes(), lt.lanes());
    for (name, f) in CASES {
        let _rec = begin();
        let et: Vec<Tr> = (0..2).map(|k| Tr::eta(k, [0.3, 0.2][k])).collect();
        let y = f(&et);
        let rec = end(Some(y.iter().map(|v| v.reg()).collect())).expect("records");
        let plan = rec.plan(l1, 2, 0).expect("plans");
        let n_out = y.len();
        let u_bar: Vec<f64> = (0..n_out).map(|j| 0.7 - 0.4 * j as f64).collect();
        for eta in [[0.3, 0.2], [1.2, 0.9]] {
            // η's value and one-hot duals; direction `a` moves η_a's value.
            let mut u = vec![0.0; 2 * l];
            for k in 0..2 {
                u[k * l] = eta[k];
                u[k * l + 1 + k] = 1.0;
                u[k * l + lb + k] = 1.0;
            }
            let fwd = plan.forward_kept(lt, &u, &[]).expect("runs");
            let mut du_bar = vec![0.0; n_out * l];
            for j in 0..n_out {
                // The value lane and `∂y/∂η₀`'s, so the η-dual lanes' adjoints are live too.
                du_bar[j * l] = u_bar[j];
                du_bar[j * l + 1] = 0.5 * u_bar[j] + 0.3;
            }
            let mut fr = vec![0.0; 2 * l];
            assert!(
                plan.reverse_tangent_from(&fwd, 1, &mut fr, &mut [], &du_bar),
                "{name}: forward over reverse sweeps"
            );
            let mut du_rf = vec![0.0; K * n_out * l];
            for a in 0..K {
                for j in 0..n_out {
                    du_rf[a * n_out * l + j * l + lb + a] = u_bar[j];
                    du_rf[a * n_out * l + j * l + lb + K + a] = 0.5 * u_bar[j] + 0.3;
                }
            }
            let mut rf = vec![0.0; K * 2 * l];
            assert!(
                plan.reverse_from(&fwd, lt, K, &mut rf, &mut [], &du_rf),
                "{name}: reverse over forward sweeps"
            );
            let mut seen = 0.0f64;
            for a in 0..K {
                for k in 0..2 {
                    for x in 0..lb {
                        let what = |s: &str| format!("{name} η{k} lane {x} dir {a} {s} at {eta:?}");
                        let want = rf[a * 2 * l + k * l + x];
                        close(fr[k * l + lb + x * K + a], want, &what("tangent"));
                        close(
                            fr[k * l + x],
                            rf[a * 2 * l + k * l + lb + x * K + a],
                            &what("value"),
                        );
                        assert!(want.is_finite(), "{name}: non-finite second derivative");
                        seen = seen.max(want.abs());
                    }
                }
            }
            assert!(seen > 1e-3, "{name}: the second derivatives vanish, testing nothing");
        }
    }
}

/// `derivs_of`'s Hessians (#2980: one forward-over-reverse sweep, a seed per output) against
/// closed forms, on two outputs of three live inputs whose every second derivative is
/// distinct where it is not zero — so a swapped lane, a wrong input slot or
/// one output's seed leaking into another's row shows. `y₀ = x₀²x₁ + x₀e^{x₂}`,
/// `y₁ = e^{x₀x₂} + x₁³`.
///
/// Mutations: an input slot off by one in the read (`pb[((i + 1) % n) * l + 1 + j]`); every
/// output's seed in row 0 (both outputs' rows then coincide). (A transposed read is not one:
/// the matrix is symmetric.)
#[test]
fn derivs_hessians_match_closed_forms_on_several_live_inputs() {
    let _resets = resets_shared();
    let x = [0.7f64, -1.3, 0.4];
    let f = |v: &[Tr]| -> Option<Vec<Tr>> {
        let (a, b, c) = (v[0], v[1], v[2]);
        Some(vec![a * a * b + a * c.exp(), (a * c).exp() + b * b * b])
    };
    let (vals, grad, hess) = derivs_of(&x, 2, true, &f).expect("served");
    let (a, b, c) = (x[0], x[1], x[2]);
    let (e2, e) = (c.exp(), (a * c).exp());
    let want_vals = [a * a * b + a * e2, e + b * b * b];
    let want_grad = [[2.0 * a * b + e2, a * a, a * e2], [c * e, 3.0 * b * b, a * e]];
    // Row-major `[i][j]`, `∂²y/∂x_i∂x_j`.
    let want_hess = [
        [[2.0 * b, 2.0 * a, e2], [2.0 * a, 0.0, 0.0], [e2, 0.0, a * e2]],
        [
            [c * c * e, 0.0, e * (1.0 + a * c)],
            [0.0, 6.0 * b, 0.0],
            [e * (1.0 + a * c), 0.0, a * a * e],
        ],
    ];
    for o in 0..2 {
        close(vals[o], want_vals[o], &format!("y{o}"));
        for i in 0..3 {
            close(grad[o][i], want_grad[o][i], &format!("∂y{o}/∂x{i}"));
            for j in 0..3 {
                close(hess[o][i * 3 + j], want_hess[o][i][j], &format!("∂²y{o}/∂x{i}∂x{j}"));
            }
        }
    }
}

/// A thread's hot table serves several subjects at once (the solve of one subject follows
/// another's, so one entry missed once per solve), evicts only on a slot collision, and a put
/// under a newer stamp releases the entries filled under the old one (a dropped scope's plans
/// must not stay pinned by the table). Mutation: back the table with one slot → the first
/// assertion fails; skip the stale drop in `put` → the `weak_count` one fails; compare `hk`
/// loosely in `get` → the collision row serves the wrong subject's variants.
/// (The stale drop in `get` is `the_hot_table_releases_a_dropped_scopes_plans_on_the_next_get`.)
#[test]
fn the_hot_table_serves_several_subjects_and_drops_stale_entries() {
    let _resets = resets_shared();
    let key = |s: usize| HotKey {
        fit: 0,
        model: 0x1000,
        subject: 0x40_0000 + s * 0x40,
        n: 1,
        n_in: 2,
        kind: 0,
        class: 0,
    };
    let stamp = |gen: usize| HotStamp { prints: 1, gen };
    let (ka, kb) = {
        let ka = key(0);
        (ka, (1..).map(key).find(|k| k.slot() != ka.slot()).unwrap())
    };
    let (a, b): (Kernels, Kernels) = (Arc::new(Variants::default()), Arc::new(Variants::default()));
    let mut t = HotTable::default();
    t.put(ka, stamp(7), None, &a);
    t.put(kb, stamp(7), None, &b);
    let got = |t: &mut HotTable, k: &HotKey, g: usize| t.get(k, stamp(g), None);
    assert!(Arc::ptr_eq(&got(&mut t, &ka, 7).expect("a"), &a), "subject a still held");
    assert!(Arc::ptr_eq(&got(&mut t, &kb, 7).expect("b"), &b), "subject b held beside it");
    // A key that maps to a's slot evicts it, and is served as itself.
    let kc = (1..).map(|s| key(s * 7919)).find(|k| k.slot() == ka.slot() && *k != ka).unwrap();
    let c: Kernels = Arc::new(Variants::default());
    t.put(kc, stamp(7), None, &c);
    assert!(got(&mut t, &ka, 7).is_none(), "the collision evicted a");
    assert!(Arc::ptr_eq(&got(&mut t, &kc, 7).expect("c"), &c));
    // A put under a newer stamp releases what the old one filled.
    assert_eq!(Arc::weak_count(&b), 1, "fixture: the table holds b");
    t.put(kc, stamp(9), None, &c);
    assert_eq!(Arc::weak_count(&b), 0, "the stale entry was dropped, not kept");
    assert!(got(&mut t, &kb, 7).is_none() && got(&mut t, &kb, 9).is_none());
}

/// The variants of one subject (the plan kinds, the widths) do not share a slot: a lookup
/// alternates between them within one solve, and sharing one evicted the other on every call
/// (8000 of 8000 simulated variant pairs shared a slot while the variant was added after the
/// multiply). Mutation: restore the old hash (`(subject >> 4) * K + kind + n_in * 31 + n * 7`,
/// slot `(h >> 20) & 4095`) → the collision count is 256 and the second `get` misses.
#[test]
fn the_variants_of_one_subject_hold_different_hot_slots() {
    let _resets = resets_shared();
    let key = |s: usize, kind: u8, n_in: usize| HotKey {
        fit: 0,
        model: 0x1000,
        subject: 0x40_0000 + s * 0x40,
        n: 3,
        n_in,
        kind,
        class: 0,
    };
    let by = |f: &dyn Fn(usize) -> (HotKey, HotKey)| {
        (0..256).filter(|&s| f(s).0.slot() == f(s).1.slot()).count()
    };
    // 256 pairs of a 1/4096 chance each: a handful at most (measured: 0).
    assert!(by(&|s| (key(s, 0, 2), key(s, 1, 2))) <= 4, "kind");
    assert!(by(&|s| (key(s, 0, 2), key(s, 0, 3))) <= 4, "n_in");
    let (a, b): (Kernels, Kernels) = (Arc::new(Variants::default()), Arc::new(Variants::default()));
    let s = (0..).find(|&s| key(s, 0, 2).slot() != key(s, 1, 2).slot()).unwrap();
    let stamp = HotStamp { prints: 1, gen: 7 };
    let mut t = HotTable::default();
    t.put(key(s, 0, 2), stamp, None, &a);
    t.put(key(s, 1, 2), stamp, None, &b);
    assert!(Arc::ptr_eq(&t.get(&key(s, 0, 2), stamp, None).expect("a"), &a));
    assert!(Arc::ptr_eq(&t.get(&key(s, 1, 2), stamp, None).expect("b"), &b));
}

/// The table does not keep a dropped scope's plans alive: it holds the variants weakly, so
/// they are freed when their owner drops them, with no further lookup on this thread, and the
/// entry then misses. Mutation: store the `Arc` (a strong clone) → `strong_count` is 2 and the
/// final `get` still serves the variants.
#[test]
fn the_hot_table_does_not_pin_released_variants() {
    let _resets = resets_shared();
    let key =
        HotKey { fit: 0, model: 0x1000, subject: 0x40_0000, n: 1, n_in: 2, kind: 0, class: 0 };
    let stamp = HotStamp { prints: 1, gen: 7 };
    let a: Kernels = Arc::new(Variants::default());
    let mut t = HotTable::default();
    t.put(key, stamp, None, &a);
    assert_eq!(Arc::strong_count(&a), 1, "the table holds no strong reference");
    assert!(t.get(&key, stamp, None).is_some(), "served while owned");
    drop(a);
    assert!(t.get(&key, stamp, None).is_none(), "an entry whose variants were dropped misses");
}

/// Subjects of one design share its variants, and each thread's hot table counts references on
/// a copy of its own: two threads do not get the same allocation, one thread gets the same one
/// for every later subject, and the copies serve the same plans and go when the original does,
/// with no further lookup. The first subject alone needs no copy. Mutations: keep `ks` itself
/// in `put` -> the "own copy" rows fail; keep the copies strongly in the table -> the last
/// row; copy for a lone subject too -> the "lone subject" row.
#[test]
fn each_thread_counts_references_on_its_own_copy_of_a_shared_design() {
    let _resets = resets_shared();
    let key = |s: usize| HotKey {
        fit: 0,
        model: 0x1000,
        subject: 0x40_0000 + s * 0x40,
        n: 1,
        n_in: 2,
        kind: 0,
        class: 0,
    };
    let stamp = HotStamp { prints: 1, gen: 7 };
    let plan = square_plan();
    let a: Kernels = Arc::new(Variants::default().with(plan.clone()));
    let mut t = HotTable::default();
    let mut served = |s: usize| {
        t.put(key(s), stamp, None, &a);
        t.get(&key(s), stamp, None).expect("served")
    };
    assert!(Arc::ptr_eq(&served(0), &a), "a lone subject uses the original");
    assert!(Arc::ptr_eq(&served(0), &a), "also when it is kept again");
    let (one, two) = (served(1), served(2));
    assert!(!Arc::ptr_eq(&one, &a), "a second subject: this thread's own copy");
    assert!(Arc::ptr_eq(&one, &two), "one copy per thread, not per subject");
    assert!(Arc::ptr_eq(&one[0], &plan), "the copy serves the same plan");
    let other = std::thread::scope(|sc| {
        let h = sc.spawn(|| {
            let mut t = HotTable::default();
            t.put(key(3), stamp, None, &a);
            t.get(&key(3), stamp, None).expect("served")
        });
        h.join().unwrap()
    });
    assert!(!Arc::ptr_eq(&other, &one), "another thread: its own copy");
    assert!(!Arc::ptr_eq(&other, &a));
    drop((one, two, other));
    assert_eq!(Arc::strong_count(&a), 1, "the table holds no strong reference");
    drop(a);
    assert!(t.get(&key(1), stamp, None).is_none(), "the copies go with the original");
    assert_eq!(Arc::strong_count(&plan), 1, "and so do their plans");
}

/// A full list keeps a variant that served last in some thread's copy, which is where a
/// shared design's hits are recorded, and still makes room when every variant did. Mutations:
/// `served_last` reads its own `mru` alone -> the touched variant goes; no fallback -> a panic.
#[test]
fn a_full_variant_list_keeps_the_one_a_threads_copy_served_last() {
    let _resets = resets_shared();
    let first = square_plan();
    let second = square_plan();
    let mut v = Variants::default().with(first.clone()).with(second.clone());
    for _ in 2..MAX_VARIANTS {
        v = v.with(square_plan());
    }
    let v = Arc::new(v);
    v.for_thread(0x10);
    v.for_thread(0x20).hit(0);
    assert_eq!(v.mru.load(Relaxed), MAX_VARIANTS - 1, "fixture: only the copy saw the hit");
    let v = v.with(square_plan());
    assert_eq!(v.len(), MAX_VARIANTS);
    assert!(v.iter().any(|p| Arc::ptr_eq(p, &first)), "the touched one stays");
    assert!(!v.iter().any(|p| Arc::ptr_eq(p, &second)), "the oldest other one goes");
    let copy = |mru| {
        let mru = AtomicUsize::new(mru);
        Some(Arc::new(Variants { plans: v.plans.clone(), mru, ..Default::default() }))
    };
    *v.copies.lock().unwrap() = (0..MAX_VARIANTS).map(copy).collect();
    let v = v.with(square_plan());
    assert_eq!(v.len(), MAX_VARIANTS);
    assert!(!v.iter().any(|p| Arc::ptr_eq(p, &first)), "each served a thread last: the oldest");
}

/// The kept forwards of a population spread over the table's parts, so threads on different
/// subjects seldom wait for each other. Mutation: `kept_lock` always takes part 0 -> one part.
#[test]
fn kept_forwards_of_neighbouring_subjects_use_different_locks() {
    let _resets = resets_shared();
    let size = std::mem::size_of::<crate::types::Subject>();
    let scope = 0x7a_5a4d_u64;
    let owners: Vec<usize> = (0..256).map(|i| 0x7b_0000_0000 + i * size).collect();
    for &o in &owners {
        kept_lock(o)
            .insert(o, Kept { plan: 0, layout: l2(), buf: vec![0.0; 4], scope, model: 0x7a_0003 });
    }
    let parts: Vec<usize> = kept_table()
        .iter()
        .map(|s| s.lock().values().filter(|k| k.scope == scope).count())
        .collect();
    assert_eq!((parts.iter().sum::<usize>(), kept_in(scope)), (256, 256));
    let used = parts.iter().filter(|&&n| n > 0).count();
    assert!(used >= KEPT_SHARDS / 2, "{used} parts used");
    drop_scope(scope);
    assert_eq!(kept_in(scope), 0, "every part is cleared");
}

/// A thread that only looks plans up (no put follows) lets go of a dropped scope's plans: a
/// `get` under a newer stamp releases every entry filled under the old one, for either half of
/// the stamp. Mutation: drop `release_stale` from `get` → the `weak_count` rows fail.
#[test]
fn the_hot_table_releases_a_dropped_scopes_plans_on_the_next_get() {
    let _resets = resets_shared();
    let key =
        HotKey { fit: 0, model: 0x1000, subject: 0x40_0000, n: 1, n_in: 2, kind: 0, class: 0 };
    for (what, newer) in [
        ("generation", HotStamp { prints: 1, gen: 8 }),
        ("registry", HotStamp { prints: 2, gen: 7 }),
    ] {
        let a: Kernels = Arc::new(Variants::default());
        let mut t = HotTable::default();
        t.put(key, HotStamp { prints: 1, gen: 7 }, None, &a);
        assert_eq!(Arc::weak_count(&a), 1, "fixture: the table holds a");
        assert!(t.get(&key, newer, None).is_none(), "{what}: nothing served");
        assert_eq!(Arc::weak_count(&a), 0, "{what}: released by the get");
    }
}

/// A row filled under a layout is served only to a call whose layout has the same structure,
/// and a row filled with none only to a call with none. Mutation: drop the `(Some, Some)`
/// comparison (`same = true`) → the different-structure row serves; make the mixed arms `true`
/// → the none/Some rows serve.
#[test]
fn the_hot_table_compares_the_layout_structure() {
    let _resets = resets_shared();
    use crate::stats::stacked_layout::StackedLayout;
    let subject_with = |occasions: Vec<u32>| crate::types::Subject {
        obs_times: vec![1.0; occasions.len()],
        occasions,
        ..Default::default()
    };
    let lay = |occ: Vec<u32>| StackedLayout::new(1, 1, &subject_with(occ));
    let (l_a, l_a2, l_b) = (lay(vec![1, 1, 2]), lay(vec![1, 1, 2]), lay(vec![1, 2, 2]));
    let desc = |l: &StackedLayout| Desc::of(|c| l.canon(c));
    assert_ne!(desc(&l_a).bytes(), desc(&l_b).bytes(), "fixture: layouts differ");
    let key =
        HotKey { fit: 0, model: 0x1000, subject: 0x40_0000, n: 1, n_in: 2, kind: 0, class: 0 };
    let stamp = HotStamp { prints: 1, gen: 7 };
    let ks: Kernels = Arc::new(Variants::default());
    let mut t = HotTable::default();
    t.put(key, stamp, Some(desc(&l_a)), &ks);
    assert!(t.get(&key, stamp, Some(&l_a2)).is_some(), "same structure");
    assert!(t.get(&key, stamp, Some(&l_b)).is_none(), "other structure");
    assert!(t.get(&key, stamp, None).is_none(), "layout vs none");
    t.put(key, stamp, None, &ks);
    assert!(t.get(&key, stamp, None).is_some(), "none vs none");
    assert!(t.get(&key, stamp, Some(&l_a)).is_none(), "none vs layout");
}

/// A linear call whose record-time run overflows is at a point the value path cannot score, so
/// the recording fails as repelled, not counted as a plan failure (#3004): a diverged trial point
/// (an extreme η) otherwise reported `W_PLAN_FD_FALLBACK` for a point nothing needed a derivative
/// at. The controls: a finite call records, and one with no exponential at finite values (a
/// negative length) stays the point's.
/// Mutation: stop `LinSpec::run` noting a non-finite result -> the overflow row reads `Point`.
#[test]
fn an_overflowing_linear_call_is_repelled_and_its_controls_keep_their_scope() {
    let _resets = resets_shared();
    use crate::sens::num::RecHooks;
    let run = |x: f64, h: f64| {
        let _rec = begin();
        let (x0, h) = (Tr::eta(0, x), Tr::eta(1, h));
        let out =
            <Tr as RecHooks>::linear_flow(&[Tr::k(2.0)], &[Tr::k(0.0)], &[x0], &[Some(0)], &[h]);
        (out.is_some(), end(Some(vec![])).err().map(|e| e.1))
    };
    assert_eq!(run(2.0, 3.0), (true, None));
    assert_eq!(run(1e300, 300.0), (false, Some(FailScope::Repelled)));
    assert_eq!(run(2.0, -1.0), (false, Some(FailScope::Point)));
}

/// A plan's kernels keep only what runs and lowers them (#3010): each compiled kernel's
/// instructions at their length and no `live`, which only the transforms that built it read,
/// and each chunk program's code at its length. A fit keeps thousands of kernels; on #3010's
/// 156-subject model this was 1.7 GB of IR at the peak, 0.8 GB after.
/// Mutation: drop `into_kernel` from `Tiered::new` (or the chunk code's `shrink_to_fit`) → the
/// kernel (or program) named in the message keeps its slack.
#[test]
fn a_plans_kernels_keep_only_what_runs_them() {
    let _resets = resets_shared();
    let _rec = begin();
    let et: Vec<Tr> = (0..2).map(|k| Tr::eta(k, 0.3)).collect();
    let y = (et[0] * et[1]).exp() + et[0] * et[0];
    let rec = end(Some(vec![y.reg()])).expect("records");
    let l1 = Layout { n: 2, m: 0, th: false, wide: false, tan: 0 };
    let plan = rec.plan(l1, 2, 0).expect("plans");
    let l = l1.lanes();
    let u = [0.3, 1.0, 0.0, 0.3, 0.0, 1.0];
    assert_eq!(u.len(), 2 * l);
    let fwd = plan.forward_kept(l1, &u, &[]).expect("runs");
    let mut du_bar = vec![0.0; l];
    du_bar[0] = 1.0;
    let mut ub = vec![0.0; 2 * l];
    assert!(plan.reverse_from(&fwd, l1, 1, &mut ub, &mut [], &du_bar));
    // Kernels seen: [forward, reverse].
    let mut seen = [0usize; 2];
    for c in &plan.calls {
        let Call::Chunk { prog, .. } = c else {
            continue;
        };
        assert_eq!(prog.code.capacity(), prog.code.len(), "a chunk program's code");
        for t in prog.compiled.lock().unwrap().values().flatten() {
            let what = if t.rev { "reverse" } else { "forward" };
            assert!(t.ir().unwrap().live.is_empty(), "the {what} kernel keeps `live`");
            assert_eq!(
                t.ir().unwrap().insts.capacity(),
                t.ir().unwrap().insts.len(),
                "the {what} kernel's instructions"
            );
            seen[t.rev as usize] += 1;
        }
    }
    assert!(seen[0] > 0 && seen[1] > 0, "kernels seen {seen:?}");
}

/// An unkept forward (`Plan::forward_unkept`, the exact tangent Jacobian of the M-step's
/// fixed-η score) writes the outputs' lanes and the guard exactly as the kept forward does —
/// here the value and both θ-tangents of `c = θ₁θ₀² + θ₀`, checked against their closed
/// forms — reports the guard as its result, and holds no run log or buffer afterwards.
#[test]
fn an_unkept_forward_writes_what_the_kept_one_does() {
    let _resets = resets_shared();
    let _rec = begin();
    let th: Vec<Tr> = (0..2).map(|j| Tr::theta(j, [2.0, 1.5][j])).collect();
    let a = th[0] * th[0];
    assert!(a.br_cmp_c(crate::sens::num::BranchCmp::Gt, 1.0));
    Tr::chunk_mark();
    let c = th[1] * a + th[0];
    let rec = end(Some(vec![c.reg()])).expect("records");
    let plan = rec.plan(Layout::F64, 0, 2).expect("plans");
    let layout = Layout { tan: 2, ..Layout::F64 };
    let l = layout.lanes();
    for (theta, held) in [([2.0_f64, 1.5], true), ([0.5, 1.5], false)] {
        let mut p = vec![0.0; 2 * l];
        for j in 0..2 {
            p[j * l] = theta[j];
            p[j * l + 1 + j] = 1.0;
        }
        let (mut kept, mut unkept) = (vec![0.0; 2 * l], vec![0.0; 2 * l]);
        let f = plan.forward_layout(layout, &[], &p, &mut kept).expect("runs");
        assert_eq!(plan.kept_guard(&f), held);
        assert_eq!(
            plan.forward_unkept(layout, &[], &p, &mut unkept),
            Some(held),
            "the result is the guard"
        );
        assert_eq!(unkept[l], f64::from(u8::from(held)), "the guard lane");
        if held {
            assert_eq!(unkept, kept, "the same lanes, bit for bit");
            let (t0, t1) = (theta[0], theta[1]);
            close(unkept[0], t1 * t0 * t0 + t0, "value");
            close(unkept[1], 2.0 * t0 * t1 + 1.0, "∂/∂θ₀");
            close(unkept[2], t0 * t0, "∂/∂θ₁");
        }
    }
}

/// #3060: a residual covariance `R` of pairs (`correlation cs(RHO) by PAIR`, `n/2` blocks of
/// 2) factored and solved on a recording. The dense factorisation records superlinearly many
/// instructions (here 618 at 16 rows, 2018 at 32: every structural zero below a pivot is a
/// division, and every product with it a node or a zero-fold guard) — which made the outer
/// gradient's kernel of a subject with 84 observations take gigabytes and seconds to
/// compile; the blocked one records `O(n)`. The probe is checked to see the dense growth, so
/// a blocked factorisation that went back to the dense loops would fail the linear bound.
#[test]
fn blocked_cholesky_records_linear_in_the_rows() {
    let _resets = resets_shared();
    use crate::sens::focei_kernel::{chol, chol_blocks, chol_solve, chol_solve_blocks};
    use crate::stats::residual_error::RBlocks;
    let count = |n: usize, blocked: bool| -> usize {
        let _rec = begin();
        let x = Tr::eta(0, 0.3);
        let group: Vec<usize> = (0..n).map(|j| j / 2).collect();
        let a: Vec<Vec<Tr>> = (0..n)
            .map(|i| {
                (0..n)
                    .map(|j| match (i == j, group[i] == group[j]) {
                        (true, _) => x + Tr::from_f64(2.0),
                        (false, true) => x * Tr::from_f64(0.5),
                        (false, false) => Tr::from_f64(0.0),
                    })
                    .collect()
            })
            .collect();
        let rhs: Vec<Tr> = (0..n).map(|j| x * Tr::from_f64(1.0 + j as f64)).collect();
        let z = if blocked {
            let blk = RBlocks::from_groups(&group);
            chol_solve_blocks(&chol_blocks(&a, &blk).expect("factors"), &rhs, &blk)
        } else {
            chol_solve(&chol(&a).expect("factors"), &rhs)
        };
        let s = z.into_iter().fold(Tr::from_f64(0.0), |acc, v| acc + v);
        end(Some(vec![s.reg()])).expect("records").code.len()
    };
    let (d16, d32) = (count(16, false), count(32, false));
    assert!(d32 > 3 * d16, "the probe sees the dense growth: {d16} → {d32}");
    let (b16, b32, b64) = (count(16, true), count(32, true), count(64, true));
    assert!(b32 <= 2 * b16 + 8 && b64 <= 2 * b32 + 8, "blocked: {b16} → {b32} → {b64}");
}

/// A phase boundary (#3077) releases the plans, templates and kept forwards of the fit the
/// thread runs and nothing else: the fit's bad marks and failure records stay (the subject does
/// not re-try a failed plan, and the fit still reports it at its end), another fit's plans,
/// templates and forwards stay, and a thread that runs no fit releases nothing.
/// Mutations: drop `|| v.is_none()` from the retain -> the bad mark is gone (`Missing`); retain
/// on anything but the scope -> B's plan / template / forward go; release under scope `0`
/// instead of returning -> the unregistered plan goes; skip `clear_kept` -> A's forward stays;
/// skip `lock_families().retain` / `prune_caches` -> A's template stays.
#[test]
fn a_phase_boundary_releases_only_the_running_fits_plans_and_keeps_its_bad_marks() {
    let _resets = resets_shared();
    let ma = crate::types::test_helpers::analytical_model(crate::types::GradientMethod::default());
    let mb = crate::types::test_helpers::analytical_model(crate::types::GradientMethod::default());
    let (ida, idb) = (ma.plan_id.get(), mb.plan_id.get());
    let (a, b) = (vec![crate::types::Subject::default()], vec![crate::types::Subject::default()]);
    let guard_a = super::in_fit(0, || register(&ma, &a));
    let guard_b = super::in_fit(0, || register(&mb, &b));
    let scope_of =
        |s: &[crate::types::Subject]| registered(s.as_ptr() as usize).expect("registered").1;
    let (scope_a, scope_b) =
        (super::in_fit(guard_a.fit, || scope_of(&a)), super::in_fit(guard_b.fit, || scope_of(&b)));
    assert_ne!(scope_a, scope_b, "fixture: two fits");
    let variant = |v: u64| Desc::of_value(&v);
    // Per fit: a plan, a bad-marked plan, a template and a kept forward.
    // A structure per fit (`depth`): another fit's recording of the same one would replay its
    // template instead of planning one of its own.
    let fill = |m: &crate::types::CompiledModel,
                s: &[crate::types::Subject],
                scope: u64,
                depth: usize| {
        super::in_fit(scope, || {
            let key = SubjectKey::new(m, &s[0], 1, 2).with_variant(variant(0x3077_0001));
            add(&key, square_plan());
            let bad = SubjectKey::new(m, &s[0], 1, 2).with_variant(variant(0x3077_0002));
            mark_bad(&bad, "forced");
            let family =
                SubjectKey::new(m, &s[0], 1, 2).with_variant(variant(0x3077_0003)).family();
            let rec = recorded(&family, || {
                let et: Vec<Tr> = (0..2).map(|k| Tr::eta(k, 1.0)).collect();
                let mut x = et[0];
                for _ in 0..depth {
                    x = x * et[1] + et[0];
                }
                Some(vec![x.reg()])
            })
            .expect("records");
            rec.plan(l2(), 2, 0).expect("plans");
            kept_lock(s.as_ptr() as usize).insert(
                s.as_ptr() as usize,
                Kept { plan: 0, layout: l2(), buf: vec![0.0; 4], scope, model: m.plan_id.get() },
            );
            (key, bad)
        })
    };
    let (key_a, bad_a) = fill(&ma, &a, scope_a, 13);
    let (key_b, _) = fill(&mb, &b, scope_b, 14);
    // An unregistered plan (scope `0`), which a thread running no fit must leave alone.
    let mc = crate::types::test_helpers::analytical_model(crate::types::GradientMethod::default());
    let loose = crate::types::Subject::default();
    let key_0 = super::in_fit(0, || {
        let k = SubjectKey::new(&mc, &loose, 1, 2).with_variant(variant(0x3077_0004));
        add(&k, square_plan());
        k
    });
    assert_eq!(key_0.scope, 0, "fixture: unregistered");
    assert_eq!((templates_of(ida), templates_of(idb)), (1, 1), "fixture: a template each");
    assert_eq!((kept_in(scope_a), kept_in(scope_b)), (1, 1), "fixture: a forward each");

    super::in_fit(0, release_fit_plans);
    assert!(matches!(lookup(&key_0), Lookup::Found(_)), "no fit, nothing released");
    assert_eq!(kept_in(scope_a), 1, "no fit, no forward released");

    super::in_fit(scope_a, release_fit_plans);
    assert!(matches!(lookup(&key_a), Lookup::Missing), "A's plan is released");
    assert!(matches!(lookup(&bad_a), Lookup::Bad), "A's bad mark stays");
    assert_eq!(templates_of(ida), 0, "A's template is released");
    assert!(lock_families().keys().all(|k| k.scope != scope_a), "and its family");
    assert_eq!(kept_in(scope_a), 0, "A's forward is released");
    let reported = super::in_fit(scope_a, || plan_failures(&ma, &a));
    assert_eq!(reported, Some((1, "forced".to_string())), "its failure is still reported");
    assert!(matches!(lookup(&key_b), Lookup::Found(_)), "B's plan stays");
    assert_eq!(templates_of(idb), 1, "B's template stays");
    assert_eq!(kept_in(scope_b), 1, "B's forward stays");
    assert!(matches!(lookup(&key_0), Lookup::Found(_)), "the unregistered plan stays");
    drop((guard_a, guard_b));
    drop_model(ida);
}

/// A phase boundary frees every pool worker's thread-local buffers, not only the calling
/// thread's (#3077): each keeps the largest a pass ever needed. Mutations: release only the
/// calling thread (drop the `rayon::broadcast`) -> the other worker still holds its buffers;
/// leave one pool out of `ode_loop::release_thread_buffers` (`LOGS`) -> its log stays; leave
/// `linear::release_thread` out -> each worker keeps its linear calls' exponentials.
#[test]
fn a_phase_boundary_frees_every_workers_pooled_buffers() {
    let _resets = resets_shared();
    let pool = rayon::ThreadPoolBuilder::new().num_threads(2).build().expect("a pool");
    let m = crate::types::test_helpers::analytical_model(crate::types::GradientMethod::default());
    let subs = vec![crate::types::Subject::default()];
    let pooled = || {
        POOL.with(|p| p.borrow().len())
            + LAST.with(|l| usize::from(l.borrow().is_some()))
            + super::ode_loop::pooled_buffers()
            + super::linear::kept()
    };
    let counts = pool.install(|| {
        let guard = register(&m, &subs);
        let key = SubjectKey::new(&m, &subs[0], 1, 2).with_variant(Desc::of_value(&0x3077_0005u64));
        add(&key, square_plan());
        let fit = guard.fit;
        // Every worker pools a buffer and caches the plan it looked up last.
        rayon::broadcast(|_| {
            give(vec![0.0; 1 << 12]);
            super::in_fit(fit, || assert!(matches!(lookup(&key), Lookup::Found(_))));
            super::ode_loop::Log::default().give();
            super::linear::flow_f64(&[-1.0], &[0.0], &[1.0], &[Some(0)], &[1.0]).expect("runs");
        });
        let before = rayon::broadcast(|_| pooled());
        release_fit_plans();
        let after = rayon::broadcast(|_| pooled());
        drop(guard);
        (before, after)
    });
    assert!(counts.0.iter().all(|&n| n >= 4), "fixture: each worker holds some: {:?}", counts.0);
    assert_eq!(counts.1, vec![0, 0], "each worker's are freed");
    drop(m);
}

/// Every reverse a forward's tape serves (`ir::taped`), against the forward tangents: the
/// Jacobian and Hessian of the outputs off a second-order forward, which no reverse has a part
/// in. From each forward — at the value, the first-order, the packed second-order and two
/// tangent layouts — its own reverse, the value layout's, the curvature sweep, the joined
/// gradient and forward over reverse, and the rows forward's; on every stepper family with
/// in-step read-outs, at a loose tolerance whose trial steps are rejected and at two points, and
/// on straight-line, linear-solve and fixed-point plans.
///
/// Mutations: `LoopRun::rewind` keeping a rejected step's entry; the carried region not cleared
/// before a body's reverse; a read-out's adjoint put in the other region; a rows body's tape
/// copied from the wrong seed; a narrower reader left out of `ChunkProgram::taped`'s list.
#[test]
fn every_reverse_a_tape_serves_is_the_forward_derivative() {
    let _resets = resets_shared();
    use crate::ode::solver::OdeMethod;
    type Case = Box<dyn Fn(&[Tr]) -> Vec<Tr>>;
    let mut cases: Vec<(String, Case)> = vec![
        ("expm".into(), Box::new(case_expm)),
        ("solve".into(), Box::new(case_solve)),
        ("fixed".into(), Box::new(case_fixed)),
    ];
    for m in [OdeMethod::Rk45, OdeMethod::Vern7, OdeMethod::Rosenbrock23, OdeMethod::Rodas5P] {
        cases.push((format!("{m:?}"), Box::new(case_ode_interp(m))));
        cases.push((format!("{m:?} switched"), Box::new(case_ode_switched(m, true))));
    }
    cases.push(("functions".into(), Box::new(case_functions)));
    let l1 = Layout { n: 2, ..Layout::F64 };
    let mut worst = 0.0f64;
    for (name, f) in &cases {
        let _rec = begin();
        let et: Vec<Tr> = (0..2).map(|k| Tr::eta(k, [0.1, -0.2][k])).collect();
        let y = f(&et);
        let rec = end(Some(y.iter().map(|v| v.reg()).collect())).expect("records");
        let plan = rec.plan(l2(), 2, 0).expect("plans");
        let no = plan.n_out();
        // Two weights an output and, per direction, those weights' tangents.
        let w = |i: usize| (1.0 + 0.7 * i as f64).sin();
        // A switch crossed as at the recording's point.
        let far = if name.contains("switched") { [0.05, -0.15] } else { [0.9, 0.6] };
        for eta in [[0.15, -0.1], far] {
            // `η`'s lanes at `lay`: its own direction's tangent one, at either kind of layout.
            let seeded = |lay: Layout| {
                let l = lay.lanes();
                let mut u = vec![0.0; 2 * l];
                for k in 0..2 {
                    u[k * l] = eta[k];
                    if lay.n > 0 {
                        u[k * l + 1 + k] = 1.0;
                    }
                    if lay.tan > 0 {
                        u[k * l + lay.base_lanes() + k] = 1.0;
                    }
                }
                u
            };
            let two = plan.forward_kept(l2(), &seeded(l2()), &[]).expect("runs");
            let jac = |o: usize, k: usize| plan.kept_out(&two, o)[1 + k];
            let hes = |o: usize, a: usize, b: usize| {
                plan.kept_out(&two, o)[3 + a.max(b) * (a.max(b) + 1) / 2 + a.min(b)]
            };
            let sum = |t: &dyn Fn(usize) -> f64| (0..no).map(t).sum::<f64>();
            let mut check = |what: &str, got: f64, want: f64| {
                assert!(got.is_finite() && want.is_finite(), "{name} {what}: {got} vs {want}");
                let gap = (got - want).abs() / (1.0 + want.abs());
                assert!(gap.is_finite());
                worst = worst.max(gap);
                assert!(gap < 1e-11, "{name} at {eta:?}, {what}: {got} vs {want}, {gap:.1e}");
            };
            // One seed's own layout: `w` on the outputs' values and tangents.
            let tan = Layout { tan: 2, ..Layout::F64 };
            for lay in [Layout::F64, l1, l2(), tan, Layout { tan: 2, ..l1 }] {
                let l = lay.lanes();
                let fwd = plan
                    .forward_kept(lay, &seeded(lay), &[])
                    .unwrap_or_else(|| panic!("{name} at {eta:?}: no forward at {lay:?}"));
                // The value layout's reverse, two seeds at once.
                let du: Vec<f64> = (0..2 * no).map(w).collect();
                let mut g = [0.0; 4];
                assert!(plan.reverse_from(&fwd, Layout::F64, 2, &mut g, &mut [], &du));
                for (i, &g) in g.iter().enumerate() {
                    let want = sum(&|o| w(i / 2 * no + o) * jac(o, i % 2));
                    check(&format!("{lay:?} value reverse {i}"), g, want);
                }
                // Its own reverse: the first-order lanes' weights reach `η` through the Hessian.
                let mut du = vec![0.0; no * l];
                let first = if lay.tan > 0 { lay.base_lanes() } else { 1 };
                for o in 0..no {
                    du[o * l] = w(o);
                    for j in (0..2).filter(|_| l > 1) {
                        du[o * l + first + j] = w((1 + j) * no + o);
                    }
                }
                let mut g = vec![0.0; 2 * l];
                assert!(plan.reverse_from(&fwd, lay, 1, &mut g, &mut [], &du));
                for k in 0..2 {
                    let want = sum(&|o| {
                        let up: f64 = (0..2)
                            .filter(|_| l > 1)
                            .map(|j| w((1 + j) * no + o) * hes(o, j, k))
                            .sum();
                        w(o) * jac(o, k) + up
                    });
                    check(&format!("{lay:?} own reverse {k}"), g[k * l], want);
                }
                // `∇(Σ w·f)` and its derivative along each direction, `w` moving too.
                let along = |k: usize, j: usize, at: usize| {
                    sum(&|o| w(at + o) * hes(o, k, j) + w(at + (1 + j) * no + o) * jac(o, k))
                };
                if lay.tan > 0 {
                    let mut g = vec![0.0; 2 * l];
                    assert!(plan.reverse_tangent_from(&fwd, 1, &mut g, &mut [], &du));
                    for (k, j) in [(0, 0), (0, 1), (1, 0), (1, 1)] {
                        let what = format!("{lay:?} forward over reverse {k}{j}");
                        check(&what, g[k * l + first + j], along(k, j, 0));
                    }
                }
                if lay.n > 0 && lay.tan == 0 {
                    let seed = |at: usize| -> Vec<f64> {
                        (0..no).flat_map(|o| (0..3).map(move |x| w(at + x * no + o))).collect()
                    };
                    let mut c = [0.0; 6];
                    assert!(plan.reverse_curvature_from(&fwd, &mut c, &mut [], &seed(0)));
                    let mut both = [0.0; 12];
                    let du = [seed(3 * no), seed(0)].concat();
                    assert!(plan.reverse_gradient_from(&fwd, &mut both, &mut [], &du));
                    for k in 0..2 {
                        let want = sum(&|o| w(o) * jac(o, k));
                        check(&format!("{lay:?} curvature value {k}"), c[k * 3], want);
                        check(&format!("{lay:?} joined value {k}"), both[6 + k * 3], want);
                        for j in 0..2 {
                            let (x, want) = (k * 3 + 1 + j, along(k, j, 0));
                            check(&format!("{lay:?} curvature {k}{j}"), c[x], want);
                            check(&format!("{lay:?} joined {k}{j}"), both[6 + x], want);
                        }
                        let at = 3 * no;
                        let want = sum(&|o| {
                            let up: f64 =
                                (0..2).map(|j| w(at + (1 + j) * no + o) * hes(o, j, k)).sum();
                            w(at + o) * jac(o, k) + up
                        });
                        check(&format!("{lay:?} joined gradient {k}"), both[k * 3], want);
                    }
                    if lay == l1 {
                        let c: Vec<f64> = (0..no).map(w).collect();
                        assert!(plan.curvature_of(&fwd, &c).is_none(), "another sweep's tape");
                        let mut du = vec![0.0; (no + 1) * l];
                        let own = plan.forward_pairs(&seeded(l1), &[], &mut du).expect("runs");
                        let pairs = plan.curvature_of(&own, &c);
                        let pairs = pairs.expect("pairs run");
                        for (i, &h) in pairs.iter().enumerate() {
                            let (a, b) = (i / 2, i % 2);
                            check(&format!("pairs {a}{b}"), h, sum(&|o| w(o) * hes(o, a, b)));
                        }
                    }
                }
            }
            if !plan.rows_serve(Layout::F64) {
                assert!(!name.contains(|c: char| c.is_ascii_digit()), "{name}: an ODE's rows");
                continue;
            }
            let tu = [1.0, 0.0, 0.0, 1.0];
            let rf = plan.forward_rows(Layout::F64, &eta, &[], &tu, 2).expect("rows run");
            let du: Vec<f64> = (0..3 * no).map(w).collect();
            let (mut g, mut t) = ([0.0; 2], [0.0; 4]);
            let (v, dv) = du.split_at(no);
            assert!(plan.reverse_rows(&rf, v, Some(dv), &mut g, &mut [], &mut t, &mut []));
            for k in 0..2 {
                check(&format!("rows value {k}"), g[k], sum(&|o| w(o) * jac(o, k)));
                for j in 0..2 {
                    let want = sum(&|o| w(o) * hes(o, k, j) + w((1 + j) * no + o) * jac(o, k));
                    check(&format!("rows {k}{j}"), t[j * 2 + k], want);
                }
            }
        }
    }
    eprintln!("worst reverse vs forward: {worst:.2e}");
}

/// The functions of one and two numbers a chunk records, each of arguments both η move, one
/// inside another and squared; and an `if` of two arms.
fn case_functions(e: &[Tr]) -> Vec<Tr> {
    use crate::sens::num::BranchCmp;
    let k = Tr::from_f64;
    let a = k(1.3) * (e[0] + k(0.5) * e[1]).exp();
    let x = k(2.0) + e[1] - k(0.4) * e[0] * e[1];
    let s = k(0.3) * (e[0] - e[1]) + k(0.1) * e[0] * e[0];
    let arm = Tr::select_if(BranchCmp::Gt, x, k(0.0), k(1.0) / x, a.ln());
    vec![
        a.gamma_pq(x, false) * a,
        a.gamma_pq(x, true),
        a.pow(x),
        x.pow(k(1.7)) / (a + x),
        (a * x).ln() * x.sqrt(),
        s.cos() * a.sin(),
        s.acos() - s.abs() * s,
        s.inv_logit().logit() * s.inv_logit(),
        a.ln_gamma() * x.ln_gamma(),
        s.exprel(4) * x,
        arm * arm,
        (s * s).exp() / (x * x),
    ]
}

/// Right-hand sides with powers, functions and a Hill term, by how many of them a step meets.
fn rhs_with_functions(kind: &str, u: &[Tr], p: &[Tr], du: &mut [Tr]) {
    let k = Tr::from_f64;
    let c = u[1] / p[1];
    let kind_of = |c: Tr| match kind {
        "linear" => c,
        "one power" => c * c.pow(k(0.3)),
        "two powers" => c.pow(k(1.3)) / (k(1.0) + c.pow(k(0.4))),
        "three powers" => c.pow(k(1.3)) / (k(1.0) + c.pow(k(0.4)) + c.pow(k(2.2))),
        "power with an effect" => c.pow(p[0] * k(0.2)),
        "exp" => c * (k(1.0) + (-c).exp()),
        "log" => c * (k(1.0) + c).ln(),
        "Hill" => {
            let (e, x) = (p[1].pow(p[2]), u[1].pow(p[2]));
            c * (k(1.0) + x / (e + x))
        }
        other => unreachable!("{other}"),
    };
    du[0] = -p[2] * u[0];
    du[1] = p[2] * u[0] - p[0] * kind_of(c);
}

const RHS_KINDS: [&str; 8] = [
    "linear",
    "one power",
    "two powers",
    "three powers",
    "power with an effect",
    "exp",
    "log",
    "Hill",
];

/// A step's pair pass is a small multiple of the step's first-order forward, as it is written and
/// not only as it is folded: a pass that differentiates, per function, everything between the
/// function's argument and the end of the program doubles with each function and runs out of memory
/// at a few powers and five stages. Measured: at most 3.6 times, whatever the functions.
#[test]
fn a_pair_pass_stays_a_small_multiple_of_the_step() {
    use crate::ode::solver::OdeMethod;
    let mut worst = 0.0f64;
    for m in [OdeMethod::Rosenbrock23, OdeMethod::Rk45, OdeMethod::Rodas5P, OdeMethod::Vern7] {
        for kind in RHS_KINDS {
            let _rec = begin();
            let k = Tr::from_f64;
            let e: Vec<Tr> = (0..2).map(|i| Tr::eta(i, 0.1)).collect();
            let p = [k(1.1) * e[0].exp(), k(2.0) * e[1].exp(), k(0.9)];
            let u0 = [k(3.0), k(0.7)];
            let rhs =
                |u: &[Tr], p: &[Tr], _t: Tr, du: &mut [Tr]| rhs_with_functions(kind, u, p, du);
            let opts = crate::ode::solver::OdeSolverOptions {
                method: m,
                auto_switch: false,
                ..Default::default()
            };
            let mut auto = crate::ode::solver::OdeAutoSwitchState::default();
            let (y, _) = Tr::ode_segment(&rhs, &u0, (0.0, 2.0), &p, &[2.0], &[], &opts, &mut auto)
                .expect("records");
            let regs = y.iter().flat_map(|s| s.u.iter().map(|v| v.reg())).collect();
            let rec = end(Some(regs)).expect("records");
            let mut steps = 0;
            for c in &rec.loops {
                let CallKind::Ode(spec) = c else { continue };
                for (_, cp) in spec.step_programs() {
                    let n = 2;
                    let layout = Layout { n, ..Layout::F64 };
                    let code = resolve_gates(&cp.code, cp.n_regs, 2).unwrap_or(cp.code.clone());
                    let first = ir::forward(&code, cp.n_regs, layout).insts.len();
                    let own = |i: usize| i >= cp.n_vars;
                    let known = chunk_known(layout, &cp.spec);
                    let pairs = ir::pairs_reverse(
                        &code,
                        cp.n_regs,
                        layout,
                        &known,
                        own,
                        |_| false,
                        cp.n_out(),
                    );
                    let ratio = pairs.insts.len() as f64 / first as f64;
                    assert!(ratio.is_finite());
                    println!("{m:?} {kind}: {first} -> {} ({ratio:.1})", pairs.insts.len());
                    assert!(ratio < 7.0, "{m:?}, {kind}: {first} -> {}", pairs.insts.len());
                    worst = worst.max(ratio);
                    steps += 1;
                }
            }
            assert!(steps > 0, "{m:?} {kind}: no step recorded");
        }
    }
    println!("worst {worst:.2}");
}

/// The value lane of a power whose exponent an effect moves is the same number at every layout: the
/// value one, which is `f64`'s, and those with derivatives.
#[test]
fn a_power_has_one_value_at_every_layout() {
    for (a, b) in [(0.13, -0.4), (0.7, 0.2), (-0.9, 0.55), (1.4, -1.1)] {
        let _rec = begin();
        let e: Vec<Tr> = (0..2).map(|i| Tr::eta(i, [a, b][i])).collect();
        let k = Tr::from_f64;
        let y = (k(1.0) + e[0].exp()).pow(k(0.5) * e[1].exp());
        let plan = end(Some(vec![y.reg()])).expect("records").plan(l2(), 2, 0).expect("plans");
        let want = crate::math::powf(1.0 + crate::math::exp(a), 0.5 * crate::math::exp(b));
        for lay in [Layout::F64, Layout { n: 2, ..Layout::F64 }, l2()] {
            let l = lay.lanes();
            let mut u = vec![0.0; 2 * l];
            for i in 0..2 {
                u[i * l] = [a, b][i];
                if l > 1 {
                    u[i * l + 1 + i] = 1.0;
                }
            }
            let got = plan.kept_out(&plan.forward_kept(lay, &u, &[]).expect("runs"), 0)[0];
            assert_eq!(got.to_bits(), want.to_bits(), "{lay:?} at ({a}, {b}): {got} vs {want}");
        }
    }
}

/// The inner Hessian by pairs where a power's base is exactly zero and depends on an effect, the
/// point every search starts from (`TKA·(1 + ECL³)` at `η = 0`): the constant arm is the one that is
/// kept there, and nothing of the other arm may reach the pairs. Against differences of the values
/// for exponents whose second derivative at zero is zero, and against the packed second-order
/// forward, which takes the same arm, for all.
#[test]
fn pairs_at_a_base_of_zero_are_the_kept_arms() {
    for (n, differences) in [(2.0, false), (3.0, true), (4.0, true), (2.5, true), (1.0, true)] {
        let f = |e: &[Tr]| -> Tr {
            let k = Tr::from_f64;
            let base = e[0] - k(0.5) * e[1];
            let ka = k(1.2) * (k(1.0) + k(2.0) * base.pow(k(n)));
            ka * (k(0.3) * e[1] + e[0]).exp() + ka * ka * e[0]
        };
        let _rec = begin();
        let e: Vec<Tr> = (0..2).map(|i| Tr::eta(i, 0.0)).collect();
        let y = f(&e);
        let plan = end(Some(vec![y.reg()])).expect("records").plan(l2(), 2, 0).expect("plans");
        let l = l2().lanes();
        let mut u = vec![0.0; 2 * l];
        (0..2).for_each(|k| u[k * l + 1 + k] = 1.0);
        let packed = plan.forward_kept(l2(), &u, &[]).expect("runs");
        let mut du = vec![0.0; 2 * 3];
        let one_hot = [0.0, 1.0, 0.0, 0.0, 0.0, 1.0];
        let own = plan.forward_pairs(&one_hot, &[], &mut du).expect("runs");
        let h = plan.curvature_of(&own, &[1.0]).expect("pairs run");
        let value = |a: f64, b: f64| {
            let base = a - 0.5 * b;
            let ka = 1.2 * (1.0 + 2.0 * base.powf(n));
            ka * (0.3 * b + a).exp() + ka * ka * a
        };
        for (a, b) in [(0usize, 0usize), (0, 1), (1, 1)] {
            let want = plan.kept_out(&packed, 0)[3 + b * (b + 1) / 2 + a];
            let got = h[a * 2 + b];
            assert!((got - want).abs() < 1e-13, "exponent {n}, ({a}, {b}): {got} vs {want}");
            // (A base below zero has no real power of 2.5: the difference is one-sided there.)
            if differences && n.fract() == 0.0 {
                let d = 1e-4;
                let at = |x: f64, y: f64| {
                    let mut v = [0.0; 2];
                    v[a] += x;
                    v[b] += y;
                    value(v[0], v[1])
                };
                let fd = (at(d, d) - at(d, -d) - at(-d, d) + at(-d, -d)) / (4.0 * d * d);
                assert!((got - fd).abs() < 1e-5, "exponent {n}, ({a}, {b}): {got} vs {fd}");
            }
        }
    }
}

/// What the parts of a chunk hold grows with the chunk alone, and no part with the occasions: 6 and
/// 24 occasions of parameters with functions in them that all share computed values, and a sum
/// that reads every effect, which stays a part of its own.
#[test]
fn the_parts_of_a_chunk_hold_it_once() {
    let mut last = None;
    for occasions in [6usize, 24] {
        let _rec = begin();
        let k = Tr::from_f64;
        let n = 2 + 2 * occasions;
        let e: Vec<Tr> = (0..n).map(|i| Tr::eta(i, 0.01 * i as f64)).collect();
        let mut out = Vec::new();
        for o in 0..occasions {
            let cl = k(5.0) * (e[0] + e[2 + 2 * o]).exp() * e[0].exp().pow(k(0.75));
            let v = k(50.0) * (e[1] + e[3 + 2 * o]).exp() / (k(1.0) + (-e[1]).exp());
            out.extend([(cl / v).ln(), v.sqrt() * (k(1.0) + v).ln()]);
        }
        let all = e.iter().fold(k(0.0), |a, &x| a + x * x);
        out.push(all);
        let rec = end(Some(out.iter().map(|v| v.reg()).collect())).expect("records");
        let plan = rec.plan(l2(), n, 0).expect("plans");
        let (mut held, mut whole, mut wide) = (0, 0, 0);
        for c in &plan.calls {
            let Call::Chunk { prog, .. } = c else { continue };
            let parts = own::parts_of(prog).expect("no effect stands in the way");
            whole += prog.code.len();
            for (code, dirs) in parts {
                held += code;
                wide += usize::from(dirs > 4);
            }
        }
        println!(
            "{occasions} occasions: the parts hold {held} of {whole} instructions, {wide} wide"
        );
        assert_eq!(wide, 1, "only the sum over every effect has more than an occasion's inputs");
        // What parts share is computed in each: the inputs' loads, `exp(η)` and a power of it.
        assert!(held < 3 * whole, "{held} instructions in the parts of {whole}");
        if let Some((o, h)) = last {
            let grew = held as f64 / h as f64;
            assert!(grew < 1.2 * (occasions as f64 / o as f64), "{h} -> {held}");
        }
        last = Some((occasions, held));
    }
}

/// Two segments, the second from where the first ends, each with parameters of its own effects
/// (as occasions have), one of them on `θ` alone: 8 η, at most 5 inputs a segment.
fn case_two_occasions(
    method: crate::ode::solver::OdeMethod, reltol: f64, e: &[Tr], th: &[Tr], saveat: [&[f64]; 2],
) -> Vec<Tr> {
    let k = Tr::from_f64;
    let rhs = |u: &[Tr], p: &[Tr], _t: Tr, du: &mut [Tr]| {
        du[0] = -p[0] * u[0] - p[1] * u[0] * u[1];
        du[1] = p[0] * u[0] - p[2] * p[2] * u[1];
    };
    let opts = crate::ode::solver::OdeSolverOptions {
        reltol,
        abstol: 1e-2 * reltol,
        method,
        auto_switch: false,
        ..Default::default()
    };
    let mut auto = crate::ode::solver::OdeAutoSwitchState::default();
    let mut u = [k(1.0) + k(0.1) * th[1], k(0.4)];
    let mut out = Vec::new();
    for o in 0..2 {
        let x = &e[2 + 3 * o..];
        let p = [
            th[0] * (e[0] + x[0]).exp(),
            k(0.5) * (e[1] * x[1] + x[2]).exp(),
            k(0.6) + k(0.2) * th[1],
        ];
        let (hard, soft) =
            Tr::ode_segment(&rhs, &u, (0.0, 3.0), &p, saveat[0], saveat[1], &opts, &mut auto)
                .expect("records as a loop call");
        out.extend(hard.iter().chain(&soft).flat_map(|s| s.u.clone()));
        let end = &hard[hard.len() - 1].u;
        // A dose into the first state, its size on the second occasion's effect.
        u = [end[0] + (k(0.3) * x[2]).exp(), end[1]];
    }
    out
}

/// A segment with fewer inputs than there are η runs along its own inputs' directions
/// (`ode_loop::Basis`), and every first-order pass is the one along the η: the forward, the
/// reverse, the curvature rows and both in one, η's and θ's adjoints, against the bodies over
/// the η's directions (which a second-order forward still runs), and the first derivatives
/// against central differences of the values. On every stepper family, with read-outs inside
/// steps, and the first occasion's end the second's start, so every map is live on both sides.
/// Coarse steps, some rejected, for the bodies; fine ones for the differences, whose steps move.
///
/// Mutations, each red here: the forward's `expand` or the reverse's `gather` skipped; the
/// curvature's `expand` skipped; `Jᵀȳ_η` dropped; a θ-only input given no direction; the joined
/// sweep's blocks taken the other way round.
#[test]
fn a_segment_along_its_own_directions_is_the_one_along_the_etas() {
    let _resets = resets_shared();
    use crate::ode::solver::OdeMethod;
    const Q: usize = 8;
    const H: f64 = 1e-3;
    const TOL: f64 = 1e-13;
    let (eta, theta) = ([0.15, -0.1, 0.2, 0.7, -0.3, -0.25, 0.4, 0.1], [0.8, 0.5]);
    let l1 = Layout { n: Q as u16, ..Layout::F64 };
    let two = Layout { m: (Q * (Q + 1) / 2) as u16, ..l1 };
    let (mut gap, mut fd_gap) = (0.0f64, 0.0f64);
    let methods = [OdeMethod::Rk45, OdeMethod::Vern7, OdeMethod::Rosenbrock23, OdeMethod::Rodas5P];
    // Then with every body in a tape leg of its own, which the reverse makes again.
    let cases = |&m| [(m, 1e-3, ode_loop::LEG), (m, 1e-8, ode_loop::LEG), (m, 1e-3, 1)];
    for (m, reltol, leg) in methods.iter().flat_map(cases) {
        ode_loop::LEG_AT.with(|c| c.set(leg));
        let _rec = begin();
        let et: Vec<Tr> = (0..Q).map(|k| Tr::eta(k, eta[k])).collect();
        let th: Vec<Tr> = (0..2).map(|j| Tr::theta(j, theta[j])).collect();
        let y = case_two_occasions(m, reltol, &et, &th, [&[3.0], &[0.7, 1.3, 2.9]]);
        let rec = end(Some(y.iter().map(|v| v.reg()).collect())).expect("records");
        let plan = rec.plan(l1, Q, 2).expect("plans");
        let own = plan.calls.iter().filter_map(|c| match c {
            Call::Loop { spec: CallKind::Ode(s), .. } => Some(s.own_directions()),
            _ => None,
        });
        assert_eq!(own.collect::<Vec<_>>(), [Some(4), Some(5)], "{m:?}");
        let (l, no) = (1 + Q, plan.n_out());
        let at_for = |sweep: Sweep, lay: Layout, eta: &[f64], theta: &[f64]| {
            let l = lay.lanes();
            let (mut u, mut p) = (vec![0.0; Q * l], vec![0.0; 2 * l]);
            for k in 0..Q {
                u[k * l] = eta[k];
                if l > 1 {
                    u[k * l + 1 + k] = 1.0;
                }
            }
            (0..2).for_each(|j| p[j * l] = theta[j]);
            plan.forward_for(sweep, lay, &u, &p).expect("runs")
        };
        let at = |lay: Layout, eta: &[f64], theta: &[f64]| at_for(Sweep::Taped, lay, eta, theta);
        let (one, wide) = (at(l1, &eta, &theta), at(two, &eta, &theta));
        if leg == 1 {
            let held = one.logs.iter().map(|lg| match lg {
                CallLog::Ode(lg) => lg.tape_bytes(),
                _ => 0,
            });
            assert_eq!(held.sum::<usize>(), 0, "{m:?}: the run is one leg");
        }
        let mut check = |what: &str, got: f64, want: f64| {
            assert!(got.is_finite() && want.is_finite(), "{m:?} {what}: {got} vs {want}");
            let g = (got - want).abs() / (1.0 + want.abs());
            gap = gap.max(g); // nan-ok: both asserted finite just above
            assert!(g < TOL, "{m:?} {what}: {got} vs {want}, {g:.1e}");
        };
        for o in 0..no {
            for (c, (a, b)) in
                plan.kept_out(&one, o).iter().zip(plan.kept_out(&wide, o)).enumerate()
            {
                check(&format!("output {o} lane {c}"), *a, *b);
            }
        }
        // The reverse, seeded on every lane, off either forward.
        let w = |i: usize| (1.0 + 0.7 * i as f64).sin();
        let back = |f: &Fwd, du: &[f64]| {
            let (mut u, mut p) = (vec![0.0; Q * l], vec![0.0; 2 * l]);
            assert!(plan.reverse_from(f, l1, 1, &mut u, &mut p, du));
            u.chunks(l).chain(p.chunks(l)).map(|x| x[0]).collect::<Vec<f64>>()
        };
        let du: Vec<f64> = (0..no * l).map(w).collect();
        let grad = back(&wide, &du);
        back(&one, &du).iter().zip(&grad).for_each(|(a, b)| check("reverse", *a, *b));
        // The curvature rows, row `k` a reverse of its own off the second-order forward.
        let dw: Vec<f64> = (0..no * l).map(|i| w(3 * i + 1)).collect();
        let rows: Vec<Vec<f64>> = (0..Q)
            .map(|k| {
                let mut du = vec![0.0; no * l];
                for o in 0..no {
                    (du[o * l], du[o * l + 1 + k]) = (dw[o * l + 1 + k], dw[o * l]);
                }
                back(&wide, &du)
            })
            .collect();
        let (mut u, mut p) = (vec![0.0; Q * l], vec![0.0; 2 * l]);
        assert!(plan.reverse_curvature_from(&one, &mut u, &mut p, &dw));
        let (mut u2, mut p2) = (vec![0.0; 2 * Q * l], vec![0.0; 4 * l]);
        assert!(plan.reverse_gradient_from(&one, &mut u2, &mut p2, &[&du[..], &dw].concat()));
        let alone: Vec<&[f64]> = u.chunks(l).chain(p.chunks(l)).collect();
        let dy: Vec<f64> = (0..no).map(w).collect();
        let own = at_for(Sweep::TapedPairs, l1, &eta, &theta);
        for (i, h) in plan.curvature_of(&own, &dy).expect("pairs run").iter().enumerate() {
            let (a, b) = ((i / Q).max(i % Q), (i / Q).min(i % Q));
            let at = 1 + Q + a * (a + 1) / 2 + b;
            let want = (0..no).map(|o| dy[o] * plan.kept_out(&wide, o)[at]).sum::<f64>();
            check(&format!("pairs {a} {b}"), *h, want);
        }
        let joined: Vec<&[f64]> = u2[Q * l..].chunks(l).chain(p2[2 * l..].chunks(l)).collect();
        for x in 0..Q + 2 {
            for (k, row) in rows.iter().enumerate() {
                check(&format!("curvature {x},{k}"), alone[x][1 + k], row[x]);
                check(&format!("joined curvature {x},{k}"), joined[x][1 + k], row[x]);
            }
        }
        for (x, g) in u2[..Q * l].chunks(l).chain(p2[..2 * l].chunks(l)).enumerate() {
            check(&format!("joined gradient {x}"), g[0], grad[x]);
        }
        // Against differences of the values, the steps free to move with them: the forward's
        // `∂f/∂η`, and the reverse's `∇(Σ w·f)` in η and θ; and the curvature rows, seeded so,
        // against differences of that gradient.
        if reltol > 1e-6 {
            continue;
        }
        let mut du = vec![0.0; no * l];
        (0..no).for_each(|o| du[o * l] = w(o));
        let grad = |e: &[f64], t: &[f64]| back(&at(l1, e, t), &du);
        let (mut u, mut p) = (vec![0.0; Q * l], vec![0.0; 2 * l]);
        assert!(plan.reverse_curvature_from(&one, &mut u, &mut p, &du));
        let hess: Vec<&[f64]> = u.chunks(l).chain(p.chunks(l)).collect();
        let g0 = grad(&eta, &theta);
        let mut diff = |what: &str, got: f64, up: f64, down: f64| {
            let want = (up - down) / (2.0 * H);
            assert!(got.is_finite() && want.is_finite(), "{m:?} {what}: {got} vs {want}");
            fd_gap = fd_gap.max((got - want).abs()); // nan-ok: both finite just above
        };
        for x in 0..Q + 2 {
            let pt = |s: f64| {
                let (mut e, mut t) = (eta, theta);
                if x < Q {
                    e[x] += s * H
                } else {
                    t[x - Q] += s * H
                }
                let f = at(Layout::F64, &e, &t);
                let v: Vec<f64> = (0..no).map(|o| plan.kept_out(&f, o)[0]).collect();
                (v, grad(&e, &t))
            };
            let ((up, gu), (dn, gd)) = (pt(1.0), pt(-1.0));
            let sum = |v: &[f64]| v.iter().enumerate().map(|(o, v)| w(o) * v).sum::<f64>();
            diff(&format!("gradient {x}"), g0[x], sum(&up), sum(&dn));
            if x < Q {
                for o in 0..no {
                    diff(&format!("output {o},{x}"), plan.kept_out(&one, o)[1 + x], up[o], dn[o]);
                }
                for y in 0..Q + 2 {
                    diff(&format!("curvature {y},{x}"), hess[y][1 + x], gu[y], gd[y]);
                }
            }
        }
    }
    ode_loop::LEG_AT.with(|c| c.set(ode_loop::LEG));
    eprintln!("worst against the η's bodies {gap:.1e}, against differences {fd_gap:.1e}");
    // Measured 1.2e-14 (`TOL` above) and 1.1e-4, the differences' own error.
    assert!(fd_gap < 5e-4, "{fd_gap:.1e}");
}

/// A run whose tape fills goes on in another leg, and the reverse makes an earlier leg's tape by
/// running it again (#3078): the adjoints of a run of one leg **bit for bit**, on every stepper
/// family with rejected steps and in-step read-outs, along one layout and along rows, while the
/// log holds no tape.
///
/// A leg that begins with its stepper's start body keeps no carried region: nothing reads it
/// (here a `NaN` where it would be), and at least the first leg is such a one.
///
/// Mutations: `Log::retake` not setting a body's clock, or starting from another leg's slots;
/// `Lanes::attempt` keeping the region never (the bits differ) or always (no lean leg).
#[test]
fn a_run_of_many_legs_reverses_bit_for_bit_like_one_of_one() {
    let _resets = resets_shared();
    use crate::ode::solver::OdeMethod;
    let methods = [OdeMethod::Rk45, OdeMethod::Vern7, OdeMethod::Rosenbrock23, OdeMethod::Rodas5P];
    for (m, switched) in methods.into_iter().flat_map(|m| [(m, false), (m, true)]) {
        let _rec = begin();
        let et: Vec<Tr> = (0..2).map(|k| Tr::eta(k, [0.1, -0.2][k])).collect();
        let y = case_ode_switched(m, switched)(&et);
        let rec = end(Some(y.iter().map(|v| v.reg()).collect())).expect("records");
        let plan = rec.plan(l2(), 2, 0).expect("plans");
        let no = plan.n_out();
        let run = |leg: usize| {
            ode_loop::LEG_AT.with(|c| c.set(leg));
            let mut bits = Vec::new();
            let (mut steps, mut tape, mut lean) = (0, 0, 0);
            for lay in [Layout::F64, l2()] {
                let l = lay.lanes();
                let mut u = vec![0.0; 2 * l];
                for k in 0..2 {
                    u[k * l] = [0.9, 0.6][k];
                    if l > 1 {
                        u[k * l + 1 + k] = 1.0;
                    }
                }
                let fwd = plan.forward_kept(lay, &u, &[]).expect("runs");
                for lg in &fwd.logs {
                    if let CallLog::Ode(lg) = lg {
                        steps += lg.steps();
                        tape += lg.tape_bytes();
                        lean += lg.lean_legs(2 * l);
                        assert_eq!(lg.jumps(), usize::from(switched), "{m:?}");
                    }
                }
                let du: Vec<f64> = (0..no * l).map(|i| (1.0 + 0.7 * i as f64).sin()).collect();
                let mut g = vec![0.0; 2 * l];
                assert!(plan.reverse_from(&fwd, lay, 1, &mut g, &mut [], &du));
                bits.extend(g.iter().map(|x| x.to_bits()));
            }
            let tu = [1.0, 0.0, 0.0, 1.0];
            let rf = plan.forward_rows(Layout::F64, &[0.9, 0.6], &[], &tu, 2).expect("rows run");
            let du: Vec<f64> = (0..no).map(|i| (1.0 + 0.7 * i as f64).sin()).collect();
            let (mut g, mut t) = ([0.0; 2], [0.0; 4]);
            assert!(plan.reverse_rows(&rf, &du, None, &mut g, &mut [], &mut t, &mut []));
            bits.extend(g.iter().chain(&t).map(|x| x.to_bits()));
            ode_loop::LEG_AT.with(|c| c.set(ode_loop::LEG));
            (bits, steps, tape, lean)
        };
        let ((one, steps, whole, _), (many, _, kept, lean)) = (run(usize::MAX), run(1));
        assert!(steps > 8, "{m:?}: {steps} steps");
        assert!(one.iter().all(|&b| f64::from_bits(b).is_finite()), "{m:?}");
        assert_eq!(one, many, "{m:?}");
        assert!(whole > 0 && kept == 0, "{m:?}: {kept} B of {whole} B");
        assert!(lean >= 2, "{m:?}: {lean} legs of two runs without a carried region");
    }
}

/// A run given up on a rejected attempt can end in a leg that holds no body, and its reverse
/// reads the leg before it. Such a run is unfinished, so its adjoints are `NaN` whatever its
/// legs; those of a run that finishes are, in many legs, those in one, bit for bit.
///
/// Mutations: `run_loop_rev` stepping back one leg at a time; the tail's points reversed as
/// saved ones.
#[test]
fn a_run_given_up_in_an_empty_leg_reverses_like_one_of_one() {
    let _resets = resets_shared();
    use crate::ode::solver::OdeMethod;
    let (mut empty, mut finished) = (0, 0);
    for m in [OdeMethod::Rk45, OdeMethod::Vern7, OdeMethod::Rodas5P] {
        for max_steps in 1..24 {
            let _rec = begin();
            let et: Vec<Tr> = (0..2).map(|k| Tr::eta(k, [0.1, -0.2][k])).collect();
            let y = case_ode_steps(m, max_steps)(&et);
            let rec = end(Some(y.iter().map(|v| v.reg()).collect())).expect("records");
            let plan = rec.plan(l2(), 2, 0).expect("plans");
            let du: Vec<f64> = (0..plan.n_out()).map(|i| (1.0 + 0.7 * i as f64).sin()).collect();
            let mut run = |leg: usize| {
                ode_loop::LEG_AT.with(|c| c.set(leg));
                let fwd = plan.forward_kept(Layout::F64, &[1.6, 1.2], &[]).expect("runs");
                let whole = (0..plan.n_out()).all(|i| plan.kept_out(&fwd, i)[0].is_finite());
                for lg in &fwd.logs {
                    if let CallLog::Ode(lg) = lg {
                        empty += usize::from(lg.ends_in_an_empty_leg());
                    }
                }
                // Nothing of this run's own tape is left in the thread's spare buffer.
                ode_loop::release_thread_buffers();
                let mut g = [0.0; 2];
                assert!(plan.reverse_from(&fwd, Layout::F64, 1, &mut g, &mut [], &du));
                ode_loop::LEG_AT.with(|c| c.set(1 << 20));
                (whole, g)
            };
            let (one, many) = (run(usize::MAX), run(1));
            let at = format!("{m:?}, {max_steps} steps");
            if one.0 {
                finished += 1;
                assert!(one.1.iter().all(|g| g.is_finite()), "{at}: {one:?}");
                assert_eq!(one.1.map(f64::to_bits), many.1.map(f64::to_bits), "{at}");
            } else {
                assert!(one.1.iter().chain(&many.1).all(|g| g.is_nan()), "{at}: {one:?} {many:?}");
            }
        }
    }
    assert!(empty > 0, "no run ended in an empty leg");
    assert!(finished >= 3, "{finished} runs finished");
}

/// A small run handed a large run's buffer keeps its own tape and holds no more than that needs,
/// so the thread's other runs keep theirs.
///
/// Mutation: `Log::settle` keeping the buffer it was handed.
#[test]
fn a_small_run_after_a_large_one_keeps_its_tape() {
    let _resets = resets_shared();
    let _rec = begin();
    let et: Vec<Tr> = (0..2).map(|k| Tr::eta(k, [0.1, -0.2][k])).collect();
    let y = case_ode_interp(crate::ode::solver::OdeMethod::Rk45)(&et);
    let rec = end(Some(y.iter().map(|v| v.reg()).collect())).expect("records");
    let plan = rec.plan(l2(), 2, 0).expect("plans");
    ode_loop::release_thread_buffers();
    ode_loop::give_spare(vec![0.0; 1 << 20]);
    let fwds: Vec<Fwd> =
        (0..3).map(|_| plan.forward_kept(Layout::F64, &[0.9, 0.6], &[]).expect("runs")).collect();
    let mut used = 0;
    for f in &fwds {
        for lg in &f.logs {
            if let CallLog::Ode(lg) = lg {
                assert!(lg.tape_bytes() > 0, "a small run lost its tape");
                used += lg.tape_bytes() / 8;
            }
        }
    }
    assert!(used > 0 && ode_loop::held() <= 2 * used, "{} held for {used}", ode_loop::held());
}

/// The tapes a thread's logs keep have one budget between them (#3078): of forwards held at once
/// those past it keep none, and a dropped one makes room again.
///
/// Mutations: `Log::settle` judging its own tape alone, or a dropped log not uncounted.
#[test]
fn a_threads_logs_share_one_budget_of_tape() {
    let _resets = resets_shared();
    let _rec = begin();
    let et: Vec<Tr> = (0..2).map(|k| Tr::eta(k, [0.1, -0.2][k])).collect();
    let y = case_ode_interp(crate::ode::solver::OdeMethod::Rk45)(&et);
    let rec = end(Some(y.iter().map(|v| v.reg()).collect())).expect("records");
    let plan = rec.plan(l2(), 2, 0).expect("plans");
    ode_loop::release_thread_buffers();
    let l = l2().lanes();
    let mut u = vec![0.0; 2 * l];
    (u[0], u[l], u[1], u[l + 2]) = (0.9, 0.6, 1.0, 1.0);
    let fwd = || plan.forward_kept(l2(), &u, &[]).expect("runs");
    let kept =
        |f: &Fwd| f.logs.iter().any(|c| matches!(c, CallLog::Ode(lg) if lg.tape_bytes() > 0));
    let first = fwd();
    assert!(kept(&first));
    // A budget the first run's tape fills.
    ode_loop::LEG_AT.with(|c| c.set(ode_loop::held()));
    let second = fwd();
    assert!(kept(&first) && !kept(&second));
    drop(first);
    ode_loop::release_thread_buffers();
    let third = fwd();
    ode_loop::LEG_AT.with(|c| c.set(ode_loop::LEG));
    assert!(kept(&third));
}

/// [`release_pool_thread_caches`] run on a pool leaves every one of its workers holding no plan
/// handle or buffer (#3077). The tighter ODE scope's pool (the covariance step's stencil, the
/// settle check, the stagnation guard's decrement) is cached for the next caller, and a phase
/// boundary on the fit's pool cannot reach it, so a worker's `LAST` would keep the plans the
/// boundary pruned alive. That `pool::with_fit_scope_ode` calls this is pinned in ferx-core
/// (`a_tighter_ode_scope_leaves_its_pools_workers_empty`, #3041).
/// Mutation: make `release_pool_thread_caches` release this thread only -> the other worker
/// keeps its buffers and plan handle.
#[test]
fn releasing_on_a_pool_leaves_every_worker_empty() {
    let _resets = resets_shared();
    let m = crate::types::test_helpers::analytical_model(crate::types::GradientMethod::default());
    let subs = vec![crate::types::Subject::default()];
    let pooled = || {
        POOL.with(|p| p.borrow().len())
            + LAST.with(|l| usize::from(l.borrow().is_some()))
            + super::ode_loop::pooled_buffers()
            + super::linear::kept()
    };
    let guard = register(&m, &subs);
    let fit = guard.fit;
    let key = SubjectKey::new(&m, &subs[0], 1, 2).with_variant(Desc::of_value(&0x3077_0006u64));
    add(&key, square_plan());
    let pool = rayon::ThreadPoolBuilder::new().num_threads(2).build().expect("a 2-worker pool");
    let filled = pool.install(|| {
        rayon::broadcast(|_| {
            give(vec![0.0; 1 << 12]);
            super::in_fit(fit, || assert!(matches!(lookup(&key), Lookup::Found(_))));
            super::ode_loop::Log::default().give();
            super::linear::flow_f64(&[-1.0], &[0.0], &[1.0], &[Some(0)], &[1.0]).expect("runs");
        });
        rayon::broadcast(|_| pooled())
    });
    assert!(filled.iter().all(|&n| n >= 3), "fixture: each worker holds some: {filled:?}");
    pool.install(release_pool_thread_caches);
    let after = pool.install(|| rayon::broadcast(|_| pooled()));
    assert_eq!(after, vec![0, 0], "every worker was left empty");
    drop(guard);
}

/// The exact Jacobian of a power at a zero base (`kernel_jit::jacobian`, what a Rosenbrock
/// step's start body records) is the forward duals' slope there, finite to second order: `0`
/// below 1 — not `0.56·0^(−0.44) = inf`, which left `W` singular at every step size, so a Hill
/// term on a concentration that starts at zero never took a stiff step (#3158) — and `1` for
/// `x¹`, which is `x` (#3158 review). Recorded on either side of the zero base and run on
/// either side. Dies when the `Flat::Pow` tangent drops its zero-base selection (the `inf`) or
/// its `e = 1` arm (`x¹`'s `J` reads `0`).
#[test]
fn a_recorded_jacobian_of_a_power_at_a_zero_base_is_the_duals_slope() {
    for n in [0.56, 1.0] {
        let jac_of = |e: &[Tr]| -> Vec<Tr> {
            let rhs = |u: &[Tr], p: &[Tr], _t: Tr, du: &mut [Tr]| {
                du[0] = PkNum::pow(u[0], Tr::k(n)) * p[0]
            };
            let (mut f, mut j, mut ft) = ([Tr::k(0.0)], [Tr::k(0.0)], [Tr::k(0.0)]);
            jacobian(&rhs, &e[..1], &e[1..], Tr::k(0.0), &mut f, &mut j, &mut ft);
            vec![j[0]]
        };
        for (record_at, at) in [(0.5, 0.0), (0.0, 0.0), (0.0, 0.5)] {
            let out = run2(jac_of, [record_at, 3.0], [at, 3.0]);
            let what = format!("n = {n}, recorded at {record_at}, run at {at}");
            assert!(out[0].iter().all(|x| x.is_finite()), "{what}: {:?}", out[0]);
            let slope = if n == 1.0 {
                1.0
            } else if at == 0.0 {
                0.0
            } else {
                n * f64::powf(at, n - 1.0)
            };
            close(out[0][0], slope * 3.0, &format!("J, {what}"));
            close(out[0][2], slope, &format!("dJ/dp, {what}"));
        }
    }
}

/// #3356: the open recording's direction masks, extended at each read ([`Rec::masks`]), are a
/// fresh walk of the whole recording — after more code, with a loop call's arguments split
/// across two reads, after a body's cut, and after a rollback that the next code regrows past.
#[test]
fn extended_masks_match_a_fresh_walk() {
    let _rec = begin();
    let fresh = || rec(|r| direction_masks(&r.code, r.n_regs as usize, &r.eta_regs, &r.loops, &[]));
    let check = |what: &str| assert_eq!(*rec(|r| r.masks()), fresh(), "{what}");
    let (e0, e1) = (Tr::eta(0, 1.5), Tr::eta(1, 2.5));
    let a = e0 * e0;
    check("the first read");
    let b = a + e1;
    check("more code");
    // A loop call whose output depends on both arguments, read between them: the walk carries
    // the call's accumulated inputs across the read.
    rec(|r| r.code.push(Flat::LoopArg { a: a.reg() }));
    check("between a call's arguments");
    rec(|r| r.code.push(Flat::LoopArg { a: e1.reg() }));
    rec(|r| r.code.push(Flat::Loop { id: 0 }));
    let out = node(None, |d| Flat::LoopOut { d, k: 0 });
    check("the call's output");
    let both = DirMask::eta(0) | &DirMask::eta(1);
    assert_eq!(rec(|r| r.masks())[out as usize], both);
    // A body: read inside it, then cut out of the recording.
    let start = rec(|r| r.code.len());
    let _ = b * e1;
    check("inside a body");
    rec(|r| r.cut(start));
    // A rollback past what the last read walked: the same number of instructions recorded
    // again, on η 1 where the rolled-back one was on η 0 (a stale walk keeps η 0).
    let before = rec(|r| r.snapshot());
    let c = a * a;
    assert_eq!(rec(|r| r.masks())[c.reg() as usize], DirMask::eta(0));
    rec(|r| r.restore(before));
    let d = e1 * e1;
    assert_eq!(c.reg(), d.reg(), "the rollback reuses the register");
    check("after a rollback");
    assert_eq!(rec(|r| r.masks())[d.reg() as usize], DirMask::eta(1));
    let _ = end(None);
}

/// A recording opened on a thread whose recording is still open — a job rayon steals while
/// the recording worker waits in a nested `join` — records on its own, and the outer one then
/// resumes as it was (#3116): its program, outputs and pending span hint are the ones the same
/// recording makes with nothing nested inside it. That holds both when the nested job ends its
/// recording and when it panics mid-recording (rayon catches a job's panic and re-raises it in
/// the job's owner, not here), the case that let the outer recording write into the
/// abandoned one: the `rhs_ir` lowering crash on a register never written.
///
/// Mutations: `begin` replacing the open recording (one slot, as before) -> the balanced case's
/// outer `end` takes nothing and panics, and the panicking case's outer ends with the inner's
/// code; `Open::drop` doing nothing -> the panicking case's outer ends with the inner's code
/// and the thread is left recording.
#[test]
fn a_nested_recording_leaves_the_open_one_intact() {
    // The outer recording, with `inner` run between its two halves.
    let outer = |inner: &dyn Fn()| {
        let _rec = begin();
        let e = Tr::eta(0, 0.5);
        let a = e.exp();
        Tr::span_hint(a, e);
        inner();
        let span = Tr::take_span().map(|(t0, t1)| (t0.reg(), t1.reg()));
        let y = a * e + Tr::from_f64(2.0);
        (end(Some(vec![y.reg()])).expect("the outer records"), span, (a.reg(), e.reg()))
    };
    let (alone, span_alone, regs) = outer(&|| {});
    assert_eq!(span_alone, Some(regs), "the span hint is taken back");
    let ended = || {
        let _rec = begin();
        let x = Tr::eta(0, 1.5).ln() * Tr::from_f64(3.0);
        let inner = end(Some(vec![x.reg()])).expect("the inner records");
        assert_eq!(inner.outs.len(), 1);
    };
    let panicked = || {
        let caught = std::panic::catch_unwind(|| {
            let _rec = begin();
            let x = Tr::eta(0, 1.5).ln() * Tr::from_f64(3.0);
            Tr::span_hint(x, x);
            panic!("a nested job fails mid-recording");
        });
        assert!(caught.is_err());
    };
    for (case, inner) in [("ended", &ended as &dyn Fn()), ("panicked", &panicked)] {
        let (nested, span_nested, _) = outer(&|| {
            inner();
            assert!(recording_open(), "{case}: the outer recording is still open");
        });
        assert!(!recording_open(), "{case}: nothing is left recording");
        assert_eq!(span_nested, span_alone, "{case}: the outer span hint survives");
        assert_eq!((nested.n_regs, &nested.outs), (alone.n_regs, &alone.outs), "{case}");
        assert_eq!(nested.code.len(), alone.code.len(), "{case}");
        let same = nested.code.iter().zip(&alone.code).all(|(a, b)| a.same(b));
        assert!(same, "{case}: the outer program");
    }
}

/// Two segments of a recording that form their system anew, each in its own chunk, read one set
/// of slots, so their call's reverse shares the exponential; systems equal in
/// value whose derivatives differ stay two. Against the closed form `x·e^{a·t}`.
/// Mutation: hash-consing restarted at a chunk mark -> two groups for one function.
#[test]
fn segments_that_form_one_system_share_its_exponential() {
    use crate::sens::num::RecHooks;
    let _resets = resets_shared();
    let eta = [0.3, 0.25];
    let run = |same: bool| {
        let _rec = begin();
        let e = [Tr::eta(0, eta[0]), Tr::eta(1, eta[1])];
        let rate = |k: usize| {
            Tr::chunk_mark();
            // `e₁·e₀/e₁` is `e₀` as a number here and another function.
            -if k == 0 || same { e[0].exp() } else { (e[0] * e[1] / Tr::k(eta[1])).exp() }
        };
        let step = |a: Tr, x: Tr| {
            let (z, h) = (Tr::k(0.0), Tr::k(1.0));
            <Tr as RecHooks>::linear_flow(&[a], &[z], &[x], &[Some(0)], &[h]).expect("records")[0]
        };
        let x = step(rate(0), Tr::k(2.0));
        let y = step(rate(1), x + Tr::k(1.0));
        let rec = end(Some(vec![y.reg()])).expect("records");
        let l1 = Layout { n: 2, m: 0, th: false, wide: false, tan: 0 };
        let plan = rec.plan(l1, 2, 0).expect("plans");
        let fwd = plan.forward_kept(Layout::F64, &eta, &[]).expect("runs");
        let mut g = [0.0; 2];
        assert!(plan.reverse_from(&fwd, Layout::F64, 1, &mut g, &mut [], &[1.0]));
        (fwd.lin.shared(), plan.kept_out(&fwd, 0)[0], g)
    };
    let a = -eta[0].exp();
    let (e, x) = (a.exp(), 2.0 * a.exp());
    // `y = (2e^a + 1)·e^{a′}`: through the first system `2e^a·e^{a′}·a`, the second `y·a′`.
    let (y, first, second) = ((x + 1.0) * e, x * e * a, (x + 1.0) * e * a);
    let (groups, v, g) = run(true);
    assert_eq!(groups, (1, 1));
    close(v, y, "value");
    close(g[0], first + second, "one system, ∂0");
    assert_eq!(g[1], 0.0);
    let (groups, v, g) = run(false);
    assert_eq!(groups.1, 2, "two functions");
    close(v, y, "value");
    close(g[0], first + second, "two systems, ∂0");
    close(g[1], second * eta[0] / eta[1], "two systems, ∂1");
}

/// #3431 r1 finding 2: a transit series and an interpreter division recorded over the same two
/// registers are two nodes, and each plan output carries its own value and gradient lanes: the
/// series the partials of `stats::special::transit_series_partial` (`a = 4 + η₀`, `y = η₁`),
/// the division `a/y`. Dies when the series takes `T_GAMMA + 2` (`T_VMDIV`) again: the second
/// output is hash-consed onto the first.
#[test]
fn a_transit_series_and_a_division_over_the_same_registers_are_two_nodes() {
    use crate::stats::special::transit_series_partial;
    let at = [0.3, 0.5];
    let out = run2(
        |e| {
            let a = e[0] + Tr::k(4.0);
            vec![a.transit_series(e[1]), Tr::vm_div(a, e[1])]
        },
        at,
        at,
    );
    let (a, y) = (4.0 + at[0], at[1]);
    for (c, (i, j)) in [(0, 0), (1, 0), (0, 1)].into_iter().enumerate() {
        close(out[0][c], transit_series_partial(a, y, i, j), &format!("series lane {c}"));
    }
    close(out[1][0], a / y, "division value");
    close(out[1][1], 1.0 / y, "division ∂/∂η₀");
    close(out[1][2], -a / (y * y), "division ∂/∂η₁");
}

/// The compiled `a mod b` is the native evaluator's, an infinite divisor included: the value is the
/// `f64` one to the bit, and the derivatives are the dual's, on lanes and in the reverse. The jet's
/// `b − stop(b)` was `NaN` there and took the value with it. Mutation: `x − stop(x)` left to the
/// arithmetic in a finished kernel (`settled`) -> `1.3 mod ∞` is `NaN`.
#[test]
fn a_compiled_mod_is_the_native_one_at_an_infinite_divisor_too() {
    use super::super::super::{
        compile_bytecode, eval_bytecode, eval_bytecode_g, BinOp, Expression,
    };
    use crate::sens::dual2::Dual2;
    let operand = |i| Box::new(Expression::VariableIdx(i));
    let bc = compile_bytecode(&Expression::BinOp(operand(0), BinOp::Mod, operand(1)));
    let lay = Layout { n: 1, m: 0, th: false, wide: false, tan: 0 };
    for (a, b) in [(1.3, 2.5), (7.1, 2.5), (-3.4, 2.5), (1.3, f64::INFINITY), (0.0, f64::INFINITY)]
    {
        let (_rec, eta) = (begin(), [a]);
        let vars = [Tr::eta(0, a), Tr::theta(0, b)];
        let y = eval_bytecode_g(&bc, &[], &[], &[], &vars, &[], &mut Vec::new());
        let plan = end(Some(vec![y.reg()])).expect("records").plan(lay, 1, 1).expect("plans");
        let value = eval_bytecode(&bc, &[], &[], &[], &[a, b], &[], &mut Vec::new());
        let vars = [Dual2::<1>::var(a, 0), Dual2::constant(b)];
        let native = eval_bytecode_g(&bc, &[], &[], &[], &vars, &[], &mut Vec::new());
        assert!(value.is_finite() && native.grad == [1.0], "{a} mod {b}: {native:?}");
        let fwd = plan.forward_kept(lay, &[a, 1.0], &[b, 0.0]).expect("runs");
        assert_eq!(plan.kept_out(&fwd, 0), [value, native.grad[0]], "{a} mod {b}");
        let own = plan.forward_kept(Layout::F64, &eta, &[b]).expect("runs on values");
        assert_eq!(plan.kept_out(&own, 0), [value], "{a} mod {b}: on values");
        let mut back = [0.0];
        assert!(plan.reverse_from(&own, Layout::F64, 1, &mut back, &mut [0.0], &[1.0]));
        assert_eq!(back, native.grad, "{a} mod {b}: the reverse");
    }
}
