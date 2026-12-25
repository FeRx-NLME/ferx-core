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
/// box. Returns the smallest rise seen, so that a caller can show the probe is not blind.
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
    let step = joint_mu_shift(&[class], vec![Some(0.1), None], 1.0, &[WIDE, WIDE]);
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
        assert_eq!(joint_mu_shift(&[class], means.clone(), 0.5, &[WIDE; 3]), means);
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
        let step = joint_mu_shift(&class, means.clone(), 1.0, &room);
        assert!(step[1].expect("θ1 steps") > hi, "the bound stops θ1");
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
    let step = joint_mu_shift(&classes, means.clone(), 1.0, &[WIDE; 3]);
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
    let step = joint_mu_shift(&[class(&omega)], means.clone(), 1.0, &[WIDE; 3]);
    assert!((step[0].expect("steps") - (0.1 - 0.05 / 0.08 * 0.3)).abs() < 1e-14, "{step:?}");
    let singular = DMatrix::from_element(3, 3, 0.1);
    assert_eq!(joint_mu_shift(&[class(&singular)], means.clone(), 1.0, &[WIDE; 3]), means);
}
