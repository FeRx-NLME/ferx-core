//! Tier 1 for the non-smooth individual objective (#3159), on a V-shaped valley with a closed
//! form, where the end-to-end fixture (`tests/inner_kink_nonsmooth.rs`) has none.

use super::kink::{
    everywhere, kick_restarts, kicks_allowed, kink_escape_allowed, kink_minimum, may_kink,
    min_norm_hull, stall_escape, Stall, STALL_GNORM,
};
use crate::types::InnerKick;

/// `f = 10|x| + ½(y − 3)²`: a kink along `x = 0` whose floor falls toward `y = 3`. The gradient
/// on the floor is `(±10, y − 3)`, across the valley, and every gradient step crosses the kink.
fn valley(p: &[f64]) -> f64 {
    10.0 * p[0].abs() + 0.5 * (p[1] - 3.0).powi(2)
}

fn valley_grad(p: &[f64]) -> Vec<f64> {
    vec![10.0 * if p[0] >= 0.0 { 1.0 } else { -1.0 }, p[1] - 3.0]
}

/// The segment between `(3, 0)` and `(−1, 2)` has its minimum-norm point at `t = 0.6`, `(0.6, 1.2)`;
/// two opposite gradients contain zero; one gradient is its own hull.
#[test]
fn the_min_norm_point_of_a_hull_is_found() {
    let v = min_norm_hull(&[vec![3.0, 0.0], vec![-1.0, 2.0]]);
    assert!((v[0] - 0.6).abs() < 1e-9 && (v[1] - 1.2).abs() < 1e-9, "{v:?}");
    let z = min_norm_hull(&[vec![10.0, 2.0], vec![-10.0, 2.0], vec![0.0, -4.0]]);
    assert!(z.iter().all(|c| c.abs() < 1e-9), "{z:?}");
    assert_eq!(min_norm_hull(&[vec![1.5, -2.0]]), vec![1.5, -2.0]);
}

/// On the valley floor off its minimum the sampled gradients straddle the kink, the hull's
/// minimum-norm point drops the cross-valley component, and the escape moves along the valley.
/// At the minimum zero is in the hull (a kink minimum, certified); below the gradient threshold
/// nothing is sampled, whether the pre-step gradient or the stalled point's own is below it; a
/// non-finite gradient declines; and a non-finite objective ends the walk (#3159 review).
#[test]
fn a_stall_on_a_valley_floor_escapes_along_it_and_a_kink_minimum_is_certified() {
    let x = [1e-9, 5.0];
    let g = valley_grad(&x);
    let e = match stall_escape(&valley, &valley_grad, &x, valley(&x), &g) {
        Stall::Escape(e) => e,
        _ => panic!("a descent exists"),
    };
    assert!(e.f < valley(&x) - 1e-3 && e.x[1] < 5.0 - 1e-3, "{:?} {}", e.x, e.f);
    assert_eq!(e.g, valley_grad(&e.x));

    let min = [1e-9, 3.0];
    assert!(matches!(stall_escape(&valley, &valley_grad, &min, valley(&min), &g), Stall::Clean));
    // #3205: a small step-from gradient declines without reading ∇f(x) (no gradient is taken:
    // `unread` panics), and leaves ∇f(x), here ‖(10, 2)‖, to the caller: not certified clean.
    let small = [STALL_GNORM * 0.5, 0.0];
    let unread = |_: &[f64]| -> Vec<f64> { panic!("declined without a gradient") };
    assert!(matches!(stall_escape(&valley, &unread, &x, valley(&x), &small), Stall::Unchecked));
    let flat = |p: &[f64]| valley(p) * 0.01;
    let flat_grad = |p: &[f64]| valley_grad(p).iter().map(|v| v * 0.01).collect();
    assert!(
        matches!(stall_escape(&flat, &flat_grad, &x, flat(&x), &g), Stall::Clean),
        "stale norm"
    );
    let nan = |p: &[f64]| if p == x { valley_grad(p) } else { vec![f64::NAN, 0.0] };
    // #3205: a stall the samples or the walk cannot clear is flagged, not certified clean.
    assert!(matches!(stall_escape(&valley, &nan, &x, valley(&x), &g), Stall::Unchecked));
    // NaN on a band just below `x`, lower beyond it: the walk stops at the band.
    let blows_up =
        |p: &[f64]| if (4.999..5.0 - 1e-6).contains(&p[1]) { f64::NAN } else { valley(p) };
    assert!(matches!(stall_escape(&blows_up, &valley_grad, &x, valley(&x), &g), Stall::Unchecked));
}

/// An identity `probe` (no descent) and `finish` (so the walk's own kicked point is what is
/// finally compared and adopted). A kick moves one informative coordinate by a quarter of its
/// prior SD and keeps a result lower by more than 1e-9; a placeholder coordinate (SD below
/// 1e-3) is not kicked, and each accepted result is the next kick's incumbent.
#[test]
fn a_kick_restart_keeps_only_a_lower_mode_and_skips_placeholder_coordinates() {
    let obj = |p: &[f64]| p.iter().map(|v| (v - 1.0).powi(2)).sum::<f64>();
    let x = [0.0, 0.0, 0.0];
    let mut kicked = Vec::new();
    let probe = |cand: &mut Vec<f64>| kicked.push(cand.clone());
    let r = kick_restarts(&x, obj(&x), &[2.0, 0.0, 4.0], &obj, probe, |_: &mut Vec<f64>| ());
    // The widest prior first: coordinate 2 kicks to +1.0 (lower, taken) and −1.0 (higher,
    // dropped); coordinate 1 is a placeholder; coordinate 0 kicks from the new incumbent to +0.5.
    let (best, f, ()) = r.expect("a kick finds a lower point");
    assert_eq!(best, vec![0.5, 0.0, 1.0]);
    assert!((f - obj(&best)).abs() < 1e-15);
    assert_eq!(kicked.len(), 4, "{kicked:?}");
    assert!(kicked.iter().all(|k| k[1] == 0.0), "the placeholder coordinate was kicked");

    let at_min = [1.0, 1.0, 1.0];
    let none = kick_restarts(
        &at_min,
        0.0,
        &[2.0, 2.0, 2.0],
        &obj,
        |_: &mut Vec<f64>| (),
        |_: &mut Vec<f64>| (),
    );
    assert!(none.is_none());
}

/// `finish` re-checks the walk's end point against the incumbent's objective, not `probe`'s: a
/// `finish` that moves the walk's end point back to `x` finds nothing to adopt, even though a
/// raw kicked point was lower (#3159 review).
#[test]
fn finish_decides_the_final_accept_reject_not_probe() {
    let obj = |p: &[f64]| p.iter().map(|v| (v - 1.0).powi(2)).sum::<f64>();
    let x = [0.0, 0.0];
    let mut probed_lower = false;
    let probe = |cand: &mut Vec<f64>| probed_lower |= obj(cand) + 1e-9 < obj(&x.to_vec());
    let finish = |cand: &mut Vec<f64>| cand.copy_from_slice(&[0.0, 0.0]); // undo the walk
    assert!(kick_restarts(&x, obj(&x), &[2.0, 2.0], &obj, probe, finish).is_none());
    assert!(probed_lower, "premise: a raw kick was lower");
}

/// A subject with 40 informative coordinates is kicked on 16 of them, the widest priors first.
/// `obj` is constant, so no kick is ever lower and `finish` never runs.
#[test]
fn a_kick_restart_visits_at_most_sixteen_coordinates_the_widest_first() {
    let sds: Vec<f64> = (0..40).map(|i| 1.0 + i as f64).collect();
    let mut visited = Vec::new();
    let x = vec![0.0; 40];
    let probe = |cand: &mut Vec<f64>| visited.push(cand.iter().position(|v| *v != 0.0).unwrap());
    let finish = |_: &mut Vec<f64>| panic!("obj is constant: no kick is ever lower");
    let r = kick_restarts(&x, 0.0, &sds, &|_: &[f64]| 1.0, probe, finish);
    assert!(r.is_none());
    assert_eq!(visited.len(), 32, "{visited:?}");
    assert!(visited.iter().all(|&j| j >= 24), "{visited:?}");
}

/// The escape's gate (#3210), all eight cells of analytic × `inner_kick` × kink flag: it runs on
/// an analytic gradient where the model has a kink or `inner_kick` asks for it, and never on an
/// FD gradient. Swapping either `&&`/`||`, or dropping any one term, flips at least one cell.
#[test]
fn the_stall_escape_runs_on_an_analytic_gradient_with_a_kink_or_inner_kick() {
    let mut model = crate::types::test_helpers::ode_model(crate::types::GradientMethod::Auto);
    // (analytic, inner_kick, kink) → runs.
    let table = [
        ((false, false, false), false),
        ((false, false, true), false),
        ((false, true, false), false),
        ((false, true, true), false),
        ((true, false, false), false),
        ((true, false, true), true),
        ((true, true, false), true),
        ((true, true, true), true),
    ];
    for ((analytic, kick, kink), want) in table {
        model.prediction_has_kink = kink;
        let got = kink_escape_allowed(&model, analytic, kick);
        assert_eq!(got, want, "analytic {analytic}, inner_kick {kick}, kink {kink}");
    }
}

/// `find_ebe_for_stage` (`find_ebe_for_stage_with_prev`) kicks when its stage says `inner_kick`
/// (#3212), and by default (`auto`) on this flagged model (#3219): the stage forwards all three
/// values.
/// The clipped fixture of `tests/inner_kink_nonsmooth.rs` without IOV, occasion 1 only, subject
/// 20 at the fixture's initial estimates: the unkicked solve ends in a second mode and the kicked
/// one reaches the minimum, `[-0.292328, 0.568448]` (`oracle.py clipped.csv occ1`), as in
/// `without_iov_the_kicks_reach_a_second_mode`. None of that test file's fits calls the
/// stage solve (a print probe in it never fired), so they cannot see one that drops the kicks.
/// Measured (macOS): kicked 2.9e-7 (`true` and `auto` alike), bound 1e-4; unkicked 3.4e-2, at
/// `[-0.2724, 0.6029]`; with the policy literal mutated to `kick: false` the kicked solve ends
/// 3.4e-2 away too.
#[test]
fn a_stage_solve_kicks_when_the_stage_asks() {
    let (model, pop, opts) =
        crate::estimation::inner_optimizer::test_helpers::clipped_fixture(false);
    let s = pop.subjects.iter().find(|s| s.id == "20").expect("subject 20");
    let model = &model;
    let dist = |kick: InnerKick| {
        let stage = crate::types::FitOptions { inner_kick: kick, ..opts.clone() };
        let e = crate::estimation::inner_optimizer::find_ebe_for_stage(
            model,
            s,
            &model.default_params,
            stage.inner_maxiter,
            stage.inner_tol,
            None,
            None,
            0,
            &stage,
        );
        assert!(e.eta.iter().all(|v| v.is_finite()), "{:?}", e.eta);
        let d = (e.eta[0] + 0.292328).abs().max((e.eta[1] - 0.568448).abs()); // nan-ok: asserted above
        eprintln!("MEASURE kick {kick:?}: {d:.2e} {:?}", e.eta.as_slice());
        d
    };
    assert!(
        dist(InnerKick::Never) > 1e-2,
        "premise: the unkicked stage solve stays in the second mode"
    );
    assert!(dist(InnerKick::Always) < 1e-4, "the stage solve dropped the kicks");
    assert!(dist(InnerKick::Auto) < 1e-4, "the stage solve dropped the default kicks");
}

/// #3219 T1: the kicks' gate, all 24 cells of analytic × `inner_kick` × kink flag × settling.
/// `true` kicks and `false` does not in every cell; `auto` kicks exactly where the stall escape
/// runs by default (analytic and flagged) outside a settlement re-score. And `everywhere`, the
/// one reading the escape and the verified step make of `inner_kick`, holds for `true` alone.
/// Mutations: dropping any term of the `auto` arm, `&&` → `||`, `!settling` → `settling`,
/// swapping the `true`/`false` arms, `everywhere` true for `auto`: each flips a cell.
#[test]
fn the_kicks_run_under_true_never_under_false_and_under_auto_where_the_escape_does() {
    let mut model = crate::types::test_helpers::ode_model(crate::types::GradientMethod::Auto);
    let mut n = 0;
    for kick in [InnerKick::Auto, InnerKick::Always, InnerKick::Never] {
        for analytic in [false, true] {
            for kink in [false, true] {
                for settling in [false, true] {
                    model.prediction_has_kink = kink;
                    let want = match kick {
                        InnerKick::Always => true,
                        InnerKick::Never => false,
                        InnerKick::Auto => analytic && kink && !settling,
                    };
                    let got = kicks_allowed(&model, analytic, kick, settling);
                    assert_eq!(
                        got, want,
                        "{kick:?}, analytic {analytic}, kink {kink}, settling {settling}"
                    );
                    n += 1;
                }
            }
        }
    }
    assert_eq!(n, 24);
    assert_eq!(
        [InnerKick::Auto, InnerKick::Always, InnerKick::Never].map(everywhere),
        [false, true, false]
    );
}

/// #3219 T3: on a model without a flagged kink the default (`auto`) runs no kick in a fit, on
/// either kick site; `inner_kick = true` does (the discriminator, so a recording that counts
/// nothing cannot pass). `warfarin_iov` as `[odes]` (no kink): its IOV subjects solve in
/// `find_ebe_iov_seeded`, its `NO_OCC` copy in `find_ebe_solve`, both on the analytic inner
/// gradient. One outer iteration, one thread, so every solve is recorded. Mutation: the kink
/// term dropped from `kicks_allowed`'s `auto` arm → both sites kick and the `auto` count is
/// positive.
#[test]
fn an_unflagged_model_runs_no_kick_by_default() {
    use crate::estimation::inner_optimizer::record_inner_solves;
    use crate::estimation::inner_optimizer::test_helpers::{
        on_one_thread, warfarin_iov_ode_fixture,
    };
    let (model, pop, opts) = warfarin_iov_ode_fixture();
    assert!(!model.prediction_has_kink, "premise: no flagged kink");
    let kicked = |kick: InnerKick| {
        let opts = crate::types::FitOptions { inner_kick: kick, ..opts.clone() };
        let rec = on_one_thread(|| {
            record_inner_solves(|| {
                crate::estimation::outer_optimizer::optimize_population(
                    &model,
                    &pop,
                    &model.default_params,
                    &opts,
                )
            })
            .1
        });
        let mut ids = rec.kicked;
        ids.sort();
        ids.dedup();
        ids
    };
    assert_eq!(kicked(InnerKick::Auto), Vec::<String>::new(), "auto kicked an unflagged model");
    let all: Vec<String> = {
        let mut v: Vec<String> = pop.subjects.iter().map(|s| s.id.clone()).collect();
        v.sort();
        v
    };
    assert_eq!(kicked(InnerKick::Always), all, "`true` kicks every subject, on both sites");
}

/// [`kink_minimum`] from a search's end just off the kink (4e-3, where a Nelder–Mead stopped in
/// #3774, further than the gradients are sampled) and off the valley's minimum: it reaches the
/// minimum `(0, 3)`. A search that stopped short on a smooth objective is refused, on a slope
/// with no minimum and in a curved valley; so are a smooth mode and a saddle, where the
/// gradients cancel without a jump, a kink whose slope keeps its sign, and an objective that is
/// not finite. Starts 1.1e-6 to 1e-5 off the kink are inside the gradient samples but not on it.
/// Mutations: no halving onto the kink, or no step along it -> the first loop; no look at the
/// neighbours in `onto_kink` -> `no change of sign`; no test of the jump -> `a smooth mode`.
#[test]
fn a_minimum_on_a_kink_is_found_and_a_smooth_search_that_stopped_short_is_not() {
    for from in
        [[4e-3, 3.05], [-4e-3, 2.9], [1e-9, 3.0], [1.1e-6, 3.0], [-8e-6, 3.0], [9.9e-6, 3.05]]
    {
        let taken = std::cell::Cell::new(0);
        let counted = |p: &[f64]| {
            taken.set(taken.get() + 1);
            valley_grad(p)
        };
        let at = kink_minimum(&valley, &counted, &from).expect("a minimum on the kink");
        eprintln!("{} gradients", taken.get());
        // The most measured is 189; back on the kink only at the end, the walk crept.
        assert!(taken.get() < 400, "from {from:?}: {} gradients", taken.get());
        let gap = [at[0].abs(), (at[1] - 3.0).abs()];
        eprintln!("from {from:?}: {gap:?}");
        // The objective is flat to 1e-7 there: 1e-8 across the valley, 4e-4 along it.
        assert!(gap[0] < 1e-7 && gap[1] < 1e-3, "from {from:?}: {at:?}");
    }
    let slope = |p: &[f64]| p[0] + 0.5 * p[1] * p[1];
    assert!(kink_minimum(&slope, &|p| vec![1.0, p[1]], &[0.0, 0.5]).is_none(), "a slope");
    let bend = |p: &[f64]| 100.0 * (p[1] - p[0] * p[0]).powi(2) + (1.0 - p[0]).powi(2);
    let bend_grad = |p: &[f64]| {
        let d = p[1] - p[0] * p[0];
        vec![-400.0 * p[0] * d - 2.0 * (1.0 - p[0]), 200.0 * d]
    };
    assert!(kink_minimum(&bend, &bend_grad, &[-1.0, 1.0]).is_none(), "a curved valley");
    let bowl = |p: &[f64]| 50.0 * p[0] * p[0] + p[1] * p[1];
    let bowl_grad = |p: &[f64]| vec![100.0 * p[0], 2.0 * p[1]];
    assert!(kink_minimum(&bowl, &bowl_grad, &[1e-6, 0.0]).is_none(), "a smooth mode");
    let saddle = |p: &[f64]| p[0] * p[0] - p[1] * p[1];
    let saddle_grad = |p: &[f64]| vec![2.0 * p[0], -2.0 * p[1]];
    assert!(kink_minimum(&saddle, &saddle_grad, &[1e-8, 1e-8]).is_none(), "a saddle");
    let steeper = |p: &[f64]| if p[0] > 0.0 { 3.0 * p[0] } else { p[0] };
    let steeper_grad = |p: &[f64]| vec![if p[0] > 0.0 { 3.0 } else { 1.0 }, 0.0];
    assert!(kink_minimum(&steeper, &steeper_grad, &[0.0, 0.5]).is_none(), "no change of sign");
    let nan = |_: &[f64]| f64::NAN;
    assert!(kink_minimum(&nan, &valley_grad, &[1e-9, 3.0]).is_none(), "no objective");
}

/// Where the gradients cancel across a kink but the objective is lower beside it, the point is no
/// minimum: a ridge, a saddle on a kink, and the edge of a drop.
/// Mutation: no look at the neighbours in `onto_kink` -> all three accepted.
#[test]
fn a_ridge_a_saddle_on_a_kink_and_the_edge_of_a_drop_are_no_minimum() {
    let sign = |v: f64| if v >= 0.0 { 1.0 } else { -1.0 };
    let ridge = |p: &[f64]| -3.0 * p[0].abs();
    assert!(kink_minimum(&ridge, &|p| vec![-3.0 * sign(p[0])], &[0.0]).is_none(), "a ridge");
    let saddle = |p: &[f64]| 10.0 * p[0].abs() - 3.0 * p[1].abs();
    let saddle_grad = |p: &[f64]| vec![10.0 * sign(p[0]), -3.0 * sign(p[1])];
    assert!(kink_minimum(&saddle, &saddle_grad, &[0.0, 0.0]).is_none(), "a saddle on a kink");
    let drop = |p: &[f64]| valley(p) - if p[1] > 3.0 + 5e-7 { 5.0 } else { 0.0 };
    assert!(kink_minimum(&drop, &valley_grad, &[0.0, 3.0]).is_none(), "the edge of a drop");
}

/// On a kink that is not parallel to an axis (a duration that reads two etas, or an occasion
/// effect on it) every step along an axis climbs both sides, so only the walk sees the slope left
/// along the kink; and at a large objective the look at the neighbours misses it on any kink.
/// Both must still end at the minimum. On a sharply curved kink the walk runs out of steps: refused.
/// Worst measured 1.9e-5 across and along the slanted kink, 4.8e-4 along the other at 500.
/// Mutation: accept a point before the walk is asked -> each assertion.
#[test]
fn a_slope_left_along_a_kink_is_followed_or_refused() {
    let sign = |v: f64| if v >= 0.0 { 1.0 } else { -1.0 };
    let slanted = |p: &[f64]| 10.0 * (p[0] + p[1]).abs() + 0.25 * (p[0] - p[1] - 6.0).powi(2);
    let slanted_grad = |p: &[f64]| {
        let (s, d) = (10.0 * sign(p[0] + p[1]), 0.5 * (p[0] - p[1] - 6.0));
        vec![s + d, s - d]
    };
    for from in [[2.0, -2.0], [2.004, -2.0], [0.0, 0.0], [2.9, -2.9]] {
        let at = kink_minimum(&slanted, &slanted_grad, &from).expect("a minimum on the kink");
        let gap = [(at[0] - 3.0).abs(), (at[1] + 3.0).abs()];
        eprintln!("slanted, from {from:?}: {gap:?}");
        assert!(gap[0] < 1e-4 && gap[1] < 1e-4, "from {from:?}: {at:?}");
    }
    let raised = |p: &[f64]| 500.0 + valley(p);
    let at = kink_minimum(&raised, &valley_grad, &[1e-9, 2.7]).expect("a minimum on the kink");
    eprintln!("raised: {at:?}");
    assert!((at[1] - 3.0).abs() < 5e-3, "{at:?}");
    let curved = |p: &[f64]| 10.0 * (p[1] - 0.5 * p[0] * p[0]).abs() + 0.5 * (p[0] - 1.0).powi(2);
    let curved_grad = |p: &[f64]| {
        let s = 10.0 * sign(p[1] - 0.5 * p[0] * p[0]);
        vec![-s * p[0] + p[0] - 1.0, s]
    };
    assert!(kink_minimum(&curved, &curved_grad, &[0.5, 0.125]).is_none(), "a curved kink");
}

/// Two equal kinks inside one bracket leave half of the gradient's change on the one the
/// halvings end on. Mutation: `KINK_KEEPS` at 0.5 -> refused.
#[test]
fn two_kinks_close_together_still_hold_a_minimum() {
    let sign = |v: f64| if v >= 0.0 { 1.0 } else { -1.0 };
    let twin = |p: &[f64]| 5.0 * (p[0].abs() + (p[0] - 4e-6).abs());
    let twin_grad = |p: &[f64]| vec![5.0 * (sign(p[0]) + sign(p[0] - 4e-6))];
    let at = kink_minimum(&twin, &twin_grad, &[1e-6]).expect("a minimum between the kinks");
    assert!((-1e-9..4.001e-6).contains(&at[0]), "{at:?}");
}

/// Test 4 of `FallbackCertifier` on the valley, whose other tests one iteration cannot pass: it
/// needs an objective that can have a kink, no solver noise floor, and an admissible end point.
/// The point it certifies is the one it found. And `certify_adopted` runs it on a refused point
/// that is not the solve's own, under the same conditions.
/// Mutations: each of the three conditions dropped -> its own assertion; the point not moved ->
/// `the kink's minimum`; a condition of `certify_adopted` dropped -> its own assertion.
#[test]
fn the_kink_test_runs_only_on_an_exact_objective_that_can_have_one() {
    let from = vec![4e-3, 3.05];
    let on_kink = |x: &[f64]| x[0].abs() < 1e-7 && (x[1] - 3.0).abs() < 1e-3;
    // (certified, or for `certify_adopted` whether it ran, the end point); `adopted`: through `certify_adopted`, in place of `was`.
    let run =
        |may_kink: bool, noisy: bool, limit: f64, adopted: Option<(&[f64], super::InnerExit)>| {
            let stall_at = |_: &[f64]| noisy;
            let cert = super::FallbackCertifier {
                grad: &valley_grad,
                precond: None,
                stop_precond: None,
                stall_at: &stall_at,
                may_kink,
                n: 2,
                max_iter: 1,
                tol: 1e-8,
            };
            let mut x = from.clone();
            let ok = match adopted {
                Some((was, mut exit)) => {
                    let ran = cert.certify_adopted(&valley, was, &mut x, &mut exit);
                    assert!(!ran || exit.converged());
                    ran
                }
                None => cert.certify_within(&valley, &mut x, &|p| p[1] > limit),
            };
            (ok, x)
        };
    let (ok, at) = run(true, false, 0.0, None);
    assert!(ok && on_kink(&at), "the kink's minimum: {at:?}");
    assert!(!run(false, false, 0.0, None).0, "no kink expected");
    assert!(!run(true, true, 0.0, None).0, "a noise floor");
    assert!(!run(true, false, 4.0, None).0, "not admissible");

    let (other, refused) = ([1.0, 1.0], super::InnerExit::certified(false));
    let (ok, at) = run(true, false, 0.0, Some((&other, refused)));
    assert!(ok && on_kink(&at), "an adopted mode: {at:?}");
    let untouched = [
        ("no kink expected", run(false, false, 0.0, Some((&other, refused)))),
        ("a noise floor", run(true, true, 0.0, Some((&other, refused)))),
        ("the solve's own point", run(true, false, 0.0, Some((&from, refused)))),
        (
            "converged already",
            run(true, false, 0.0, Some((&other, super::InnerExit::certified(true)))),
        ),
    ];
    for (why, got) in untouched {
        assert_eq!(got, (false, from.clone()), "adopted, {why}");
    }
}

/// The objective can have a kink with an eta on the infusion's duration, on a flagged closed-form
/// model, and under `inner_kick = true`; not with an eta on clearance and volume alone.
#[test]
fn an_objective_can_have_a_kink_where_an_eta_moves_a_dose_time_or_the_model_is_flagged() {
    let pop = ss_population(0);
    let ask = |text: &str, kick: InnerKick| {
        let model = crate::parser::model_parser::parse_model_string(text).expect("parse");
        may_kink(&model, &pop.subjects[0], kick)
    };
    let fixed_end = SS_MODEL.replace("D1 = TVD*exp(E3)", "D1 = TVD\n  KA = exp(E3)");
    let flagged = fixed_end.replace("CL = TVCL*exp(E1)", "CL = max(TVCL*exp(E1), 1)");
    assert!(ask(SS_MODEL, InnerKick::Auto), "an estimated duration");
    assert!(!ask(&fixed_end, InnerKick::Auto), "a smooth model");
    assert!(ask(&fixed_end, InnerKick::Always), "`inner_kick = true`");
    assert!(ask(&flagged, InnerKick::Auto), "a flagged model");
}

/// Twelve simulated subjects of a steady-state infusion with an estimated duration, sampled at
/// [`SS_TIMES`]; the ones at a corner are in [`SS_MODES`].
#[rustfmt::skip]
const SS_DV: [[f64; 7]; 12] = [
    [3.0376, 2.4533, 3.2099, 2.7395, 3.6922, 2.5087, 2.9337],
    [3.2051, 2.7657, 2.7055, 2.1727, 2.8788, 2.6397, 2.5232],
    [2.5024, 4.1684, 2.6375, 3.6185, 3.091, 3.2864, 2.6868],
    [2.5231, 2.5524, 2.9047, 2.6673, 2.5412, 2.8566, 2.2224],
    [2.6747, 2.0459, 1.9411, 2.204, 2.6517, 2.4425, 2.7185],
    [2.5214, 2.4823, 2.7361, 2.2411, 2.8296, 2.3764, 2.0897],
    [1.9002, 1.9833, 2.0353, 2.029, 2.0345, 2.0772, 1.288],
    [5.6597, 4.4726, 3.6601, 4.3432, 5.2802, 3.1879, 4.6217],
    [1.5647, 1.7469, 1.4512, 1.6807, 1.7861, 2.2343, 1.4863],
    [3.5311, 2.9519, 2.7887, 3.7491, 3.4914, 3.3081, 2.9499],
    [2.8086, 2.419, 3.3494, 3.0343, 4.2397, 3.5957, 2.9716],
    [3.541, 3.7727, 2.8183, 3.7373, 3.3628, 2.9344, 3.0606],
];
const SS_TIMES: [f64; 7] = [0.5, 1.0, 2.0, 4.0, 6.0, 9.0, 11.9];
/// The subjects (from 0) whose best duration ends a pulse exactly at a sample, by a minimisation
/// outside ferx (the closed form profiled over `CL` and `V` on a grid of durations), as far as
/// one cold descent finds that mode: subjects 1 and 10 have theirs at 18 and 16 h and end in
/// another local minimum on that reference's list.
const SS_MODES: [(usize, f64); 6] =
    [(1, 12.5), (2, 13.0), (3, 14.0), (4, 11.9), (7, 12.5), (11, 13.0)];
const SS_MODEL: &str = "
[parameters]
  theta TVCL(3.0, 0.01, 100)
  theta TVV(30, 0.1, 1000)
  theta TVD(12.0, 0.05, 1000)
  omega E1 ~ 0.1
  omega E2 ~ 0.1
  omega E3 ~ 0.2
  sigma PROP ~ 0.15 (sd)
[individual_parameters]
  CL = TVCL*exp(E1)
  V = TVV*exp(E2)
  D1 = TVD*exp(E3)
[structural_model]
  pk one_cpt_iv(cl=CL, v=V)
[error_model]
  DV ~ proportional(PROP)
";

/// `wt_step`: how much the covariate `WT`, which no model reads, rises per sample. Where it does,
/// the multi-start scans every random effect.
fn ss_population(wt_step: usize) -> crate::types::Population {
    let mut csv = String::from("ID,TIME,DV,EVID,AMT,CMT,RATE,II,SS,MDV,OCC,WT\n");
    for (i, dv) in SS_DV.iter().enumerate() {
        csv += &format!("{},0,.,1,100,1,-2,12,1,1,1,70\n", i + 1);
        for (j, (t, y)) in SS_TIMES.iter().zip(dv).enumerate() {
            csv += &format!("{},{t},{y},0,0,1,0,0,0,0,1,{}\n", i + 1, 70 + j * wt_step);
        }
    }
    let dir = tempfile::tempdir().expect("tmp");
    let path = dir.path().join("d.csv");
    std::fs::write(&path, csv).expect("write");
    crate::io::datareader::read_nonmem_csv(&path, None, Some("OCC")).expect("data")
}

/// Whether each subject's cold solve, as a fit runs it, converged, and its duration.
fn ss_modes(text: &str, wt_step: usize, tol: f64, restarts: usize) -> Vec<(bool, f64)> {
    let model = crate::parser::model_parser::parse_model_string(text).expect("parse");
    (ss_population(wt_step).subjects.iter())
        .map(|s| {
            let (start, stage) = (&model.default_params, crate::types::FitOptions::default());
            let e =
                super::find_ebe_for_stage(&model, s, start, 200, tol, None, None, restarts, &stage);
            (e.converged, 12.0 * e.eta[2].exp())
        })
        .collect()
}

fn assert_on_kinks(modes: &[(bool, f64)], on_kinks: &[(usize, f64)]) {
    assert_eq!(modes.iter().filter(|m| !m.0).count(), 0, "{modes:?}");
    for &(i, want) in on_kinks {
        assert!((modes[i].1 - want).abs() < 1e-5, "subject {}: {:?}, not {want}", i + 1, modes[i]);
    }
}

/// #3774: where a sample time meets the end of an estimated infusion the individual objective has
/// a corner, and six of these twelve subjects end on one. All are converged. The multi-start
/// finds the modes of subjects 1 and 10 on that reference's list, and they are converged too.
/// Mutations: no fourth test in `FallbackCertifier::certify` -> the first two; no
/// `certify_adopted` -> the third.
#[test]
fn a_mode_at_which_an_infusion_ends_at_a_sample_is_converged() {
    assert_on_kinks(&ss_modes(SS_MODEL, 0, 1e-5, 0), &SS_MODES);
    assert_on_kinks(&ss_modes(SS_MODEL, 0, 1e-8, 0), &SS_MODES);
    let mut found = SS_MODES.to_vec();
    found.extend([(0, 18.0), (9, 16.0)]);
    let modes = ss_modes(SS_MODEL, 0, 1e-5, 1);
    eprintln!("{modes:?}");
    assert_on_kinks(&modes, &found);
}

/// The same on the inter-occasion path, with an occasion effect on clearance.
/// Mutations: `may_kink` off there -> the first; no `certify_adopted` there -> the second.
#[test]
fn a_mode_on_a_kink_is_converged_with_an_occasion_effect() {
    let text = SS_MODEL
        .replace("  sigma PROP", "  kappa K1 ~ 0.01\n  sigma PROP")
        .replace("exp(E1)", "exp(E1 + K1)")
        + "[fit_options]\n  iov_column = OCC\n";
    let modes = ss_modes(&text, 0, 1e-8, 0);
    eprintln!("{modes:?}");
    assert_on_kinks(&modes, &[]);
    let modes = ss_modes(&text, 1, 1e-5, 1);
    eprintln!("{modes:?}");
    assert_on_kinks(&modes, &[]);
}

/// #3814: `W_INNER_KICK_AUTO` counts the subjects whose solves kick, by the gate the solves
/// read. On the clipped fixture, with IOV (`find_ebe_iov_seeded`) and without
/// (`find_ebe_solve`), on the analytic inner gradient and under `gradient = fd`, the count the
/// note prints equals the subjects a recorded final solve kicked (one thread, so every solve is
/// recorded), and the analytic side kicks every subject (the discriminator: under FD none does,
/// and the note is absent). Under `true` and `false` the user chose, so no note; an unflagged
/// model kicks nothing under `auto`, so no note. Mutations: the route dropped from the count
/// (`kicks_allowed(.., true, ..)`) → the FD side prints a note; the `Auto` guard dropped →
/// `true` prints one.
#[test]
fn the_auto_kick_note_counts_the_subjects_that_kick() {
    use crate::estimation::inner_optimizer::test_helpers::{
        clipped_fixture, on_one_thread, warfarin_iov_ode_fixture,
    };
    use crate::estimation::inner_optimizer::{inner_kick_auto_note, record_inner_solves};
    use crate::types::GradientMethod;
    for iov in [true, false] {
        for fd in [false, true] {
            let (mut model, pop, opts) = clipped_fixture(iov);
            if fd {
                model.gradient_method = GradientMethod::Fd;
            }
            let theta = &model.default_params.theta;
            let note = inner_kick_auto_note(&model, &pop, InnerKick::Auto, theta);
            let opts = crate::types::FitOptions { inner_kick: InnerKick::Auto, ..opts };
            let mu_k = crate::estimation::parameterization::compute_mu_k(
                &model,
                theta,
                opts.mu_referencing,
            );
            let mut kicked = on_one_thread(|| {
                record_inner_solves(|| {
                    crate::estimation::outer_optimizer::final_inner_solve(
                        &model,
                        &pop,
                        &model.default_params,
                        &mu_k,
                        None,
                        &opts,
                    )
                })
                .1
                .kicked
            });
            kicked.sort();
            kicked.dedup();
            let n = pop.subjects.len();
            assert_eq!(kicked.len(), if fd { 0 } else { n }, "iov {iov} fd {fd}: premise");
            match note {
                None => assert!(kicked.is_empty(), "iov {iov} fd {fd}: kicks with no note"),
                Some(msg) => {
                    let counted = format!("solves of {} of {n} subjects", kicked.len());
                    assert!(msg.starts_with("W_INNER_KICK_AUTO: "), "{msg}");
                    assert!(msg.contains(&counted), "iov {iov} fd {fd}: {msg}");
                    assert!(msg.contains("`inner_kick = false`"), "{msg}");
                    // Informational, under its own token arm: the prose ("slower", "solves")
                    // must not reach an estimation arm at warning severity.
                    let e = crate::types::classify_warning(&msg);
                    assert_eq!(e.severity, crate::types::WarningSeverity::Info, "{msg}");
                    assert_eq!(e.category, crate::types::WarningCode::OptimizerConfig, "{msg}");
                }
            }
            for chosen in [InnerKick::Always, InnerKick::Never] {
                assert_eq!(inner_kick_auto_note(&model, &pop, chosen, theta), None, "{chosen:?}");
            }
        }
    }
    let (model, pop, _) = warfarin_iov_ode_fixture();
    assert!(!model.prediction_has_kink, "premise: no flagged kink");
    let note = inner_kick_auto_note(&model, &pop, InnerKick::Auto, &model.default_params.theta);
    assert_eq!(note, None, "an unflagged model");
}
