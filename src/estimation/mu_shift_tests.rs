use super::*;

const WIDE: (f64, f64) = (-1e3, 1e3);

/// The objective the step minimises, for damped steps `d`.
fn objective(classes: &[ShiftClass<'_>], d: &[f64]) -> f64 {
    classes
        .iter()
        .map(|c| {
            let r = DVector::from_iterator(
                c.mean.len(),
                c.mean.iter().zip(&c.theta).map(|(m, t)| m - t.map_or(0.0, |t| d[t])),
            );
            let w = c.omega.clone().try_inverse().expect("Ω is invertible");
            c.weight * (r.transpose() * w * &r)[(0, 0)]
        })
        .sum()
}

fn omega3() -> DMatrix<f64> {
    DMatrix::from_row_slice(3, 3, &[0.09, 0.05, 0.02, 0.05, 0.08, -0.01, 0.02, -0.01, 0.2])
}

/// No feasible move of any one θ lowers the objective: the minimum of a convex problem over a
/// box.
fn assert_minimum(classes: &[ShiftClass<'_>], step: &[Option<f64>], room: &[(f64, f64)]) {
    let at: Vec<f64> =
        step.iter().zip(room).map(|(s, r)| s.unwrap_or(0.0).max(r.0).min(r.1)).collect();
    let best = objective(classes, &at);
    assert!(best.is_finite());
    for t in 0..at.len() {
        for h in [-1e-3, 1e-3] {
            let mut d = at.clone();
            d[t] = (d[t] + h).max(room[t].0).min(room[t].1);
            if step[t].is_none() || d[t] == at[t] {
                continue;
            }
            let rise = objective(classes, &d) - best;
            assert!(rise > 0.0, "moving θ{t} by {h} changes the objective by {rise:.3e}");
        }
    }
}

/// Beside a correlated η whose typical value holds, the step is `η̄_J − Ω_JN Ω_NN⁻¹ η̄_N`.
#[test]
fn a_held_partner_enters_through_the_correlation() {
    let omega = DMatrix::from_row_slice(2, 2, &[0.09, 0.063, 0.063, 0.09]);
    let class =
        ShiftClass { weight: 1.0, mean: vec![0.1, 0.3], omega: &omega, theta: vec![Some(0), None] };
    let step = joint_mu_shift(&[class], vec![Some(0.1), None], &[WIDE, WIDE]);
    let want = 0.1 - 0.7 * 0.3;
    assert!((step[0].expect("θ0 moves") - want).abs() < 1e-14, "{step:?}, want {want}");
    assert_eq!(step[1], None);
}

/// With every correlated partner free, or no correlation, the step is the mean itself, bit for
/// bit: such fits do not change.
#[test]
fn free_or_uncorrelated_partners_leave_the_means() {
    let full = omega3();
    let diagonal = DMatrix::from_diagonal(&full.diagonal());
    let mean = vec![0.1, -0.3, 0.2];
    for (omega, theta) in
        [(&full, vec![Some(0), Some(1), Some(2)]), (&diagonal, vec![Some(0), None, Some(2)])]
    {
        let means = vec![Some(0.1), theta[1].map(|_| -0.3), Some(0.2)];
        let class = ShiftClass { weight: 1.0, mean: mean.clone(), omega, theta };
        assert_eq!(joint_mu_shift(&[class], means.clone(), &[WIDE; 3]), means);
    }
}

/// A θ its bound stops is a held partner to the others, from inside its room and from the bound.
#[test]
fn a_bound_makes_a_partner_held() {
    let omega = omega3();
    for hi in [0.05, 0.0] {
        let room = [WIDE, (-1.0, hi), WIDE];
        let mean = vec![0.1, 0.3, -0.2];
        let means: Vec<Option<f64>> = mean.iter().copied().map(Some).collect();
        let class = [ShiftClass {
            weight: 1.0,
            mean,
            omega: &omega,
            theta: vec![Some(0), Some(1), Some(2)],
        }];
        let step = joint_mu_shift(&class, means.clone(), &room);
        assert_eq!(step[1], Some(hi), "the bound stops θ1");
        assert!((step[0].expect("θ0 steps") - 0.1).abs() > 0.05, "θ0 answers to it: {step:?}");
        assert_minimum(&class, &step, &room);
    }
}

/// Classes that share one θ and not another: no θ's own mean is the minimiser, though none holds.
#[test]
fn classes_are_solved_jointly() {
    let (base, other) = (omega3(), omega3() * 2.0);
    let class = |weight, mean: [f64; 3], omega, first| ShiftClass {
        weight,
        mean: mean.to_vec(),
        omega,
        theta: vec![Some(first), Some(2), None],
    };
    let classes =
        [class(30.0, [0.1, 0.3, 0.1], &base, 0), class(10.0, [-0.2, -0.1, 0.4], &other, 1)];
    let means = vec![Some(0.1), Some(-0.2), Some(0.2)];
    let step = joint_mu_shift(&classes, means.clone(), &[WIDE; 3]);
    for t in 0..3 {
        assert!((step[t].expect("steps") - means[t].expect("mean")).abs() > 1e-2, "{step:?}");
    }
    assert_minimum(&classes, &step, &[WIDE; 3]);
}

/// An η with no variance is no partner, and an Ω that is not positive definite leaves the means.
#[test]
fn degenerate_omegas_keep_a_step() {
    let mut omega = omega3();
    omega.row_mut(2).fill(0.0);
    omega.column_mut(2).fill(0.0);
    let class = |omega| ShiftClass {
        weight: 1.0,
        mean: vec![0.1, 0.3, 0.0],
        omega,
        theta: vec![Some(0), None, None],
    };
    let means = vec![Some(0.1), None, None];
    let step = joint_mu_shift(&[class(&omega)], means.clone(), &[WIDE; 3]);
    assert!((step[0].expect("steps") - (0.1 - 0.05 / 0.08 * 0.3)).abs() < 1e-14, "{step:?}");
    let singular = DMatrix::from_element(3, 3, 0.1);
    assert_eq!(joint_mu_shift(&[class(&singular)], means.clone(), &[WIDE; 3]), means);
}

/// A θ whose own mean leaves its room is not held there once its partners are accounted for: here
/// both means do, and only the first belongs on its bound.
#[test]
fn a_bound_met_on_the_way_is_left_again() {
    let omega = DMatrix::from_row_slice(2, 2, &[1.0, 0.9, 0.9, 1.0]);
    let class = [ShiftClass {
        weight: 1.0,
        mean: vec![1.0, 0.1],
        omega: &omega,
        theta: vec![Some(0), Some(1)],
    }];
    let room = [(-5.0, 0.0), (-5.0, 0.0)];
    let step = joint_mu_shift(&class, vec![Some(1.0), Some(0.1)], &room);
    assert_eq!(step[0], Some(0.0));
    assert!((step[1].expect("steps") + 0.8).abs() < 1e-12, "{step:?}");
    assert_minimum(&class, &step, &room);
}

/// Classes with their own variances weight a shared θ by precision, though no Ω correlates.
#[test]
fn class_variances_weight_a_shared_theta() {
    let (narrow, wide) = (DMatrix::from_element(1, 1, 0.01), DMatrix::from_element(1, 1, 1.0));
    let class =
        |mean, omega| ShiftClass { weight: 1.0, mean: vec![mean], omega, theta: vec![Some(0)] };
    let step = joint_mu_shift(&[class(0.0, &narrow), class(0.4, &wide)], vec![Some(0.2)], &[WIDE]);
    assert!((step[0].expect("steps") - 0.4 / 101.0).abs() < 1e-14, "{step:?}");
    let same = joint_mu_shift(&[class(0.0, &wide), class(0.4, &wide)], vec![Some(0.2)], &[WIDE]);
    assert_eq!(same, vec![Some(0.2)], "one variance: the own mean, as it is");
}

/// The box solve against its optimality conditions, over random problems and rooms: the slope is
/// zero at an inner coordinate and points outward at one on a bound.
#[test]
fn the_box_solve_meets_its_optimality_conditions() {
    use rand::{RngExt, SeedableRng};
    let mut rng = rand::rngs::StdRng::seed_from_u64(3717);
    let (mut on_bound, mut inner) = (0, 0);
    for case in 0..500 {
        let q = 1 + case % 6;
        let m = DMatrix::from_fn(q, q, |_, _| rng.random::<f64>() - 0.5);
        let a = &m * m.transpose() + DMatrix::identity(q, q) * 0.01;
        let g = DVector::from_fn(q, |_, _| rng.random::<f64>() - 0.5);
        let side = |v: f64| if v < 0.2 { 0.0 } else { v };
        let room: Vec<(f64, f64)> =
            (0..q).map(|_| (-side(rng.random()), side(rng.random()))).collect();
        let x = DVector::from_vec(minimise_in_box(&a, &g, &room).expect("solvable"));
        let slope = &a * &x - &g;
        for t in 0..q {
            let ((lo, hi), s) = (room[t], slope[t]);
            assert!(x[t] >= lo && x[t] <= hi, "case {case}: {x} in {room:?}");
            if lo < hi && x[t] > lo && x[t] < hi {
                inner += 1;
                assert!(s.abs() < 1e-10, "case {case}, inner {t}: slope {s:.2e}");
            } else if lo < hi {
                on_bound += 1;
                let outward = if x[t] <= lo { s } else { -s };
                assert!(outward > -1e-10, "case {case}, bound {t}: slope {s:.2e}");
            }
        }
    }
    assert!(on_bound > 300 && inner > 300, "both kinds occur: {on_bound}, {inner}");
}
