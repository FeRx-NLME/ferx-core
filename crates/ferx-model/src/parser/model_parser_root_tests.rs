//! DAE spike: `root(NAME, lo, hi) = residual` in `[odes]` (`Op::Root`).
//!
//! The single-target binding root has a closed form, so the solve's value and its jets
//! (value, gradient, Hessian over `Dual2`) are checked against that closed form, evaluated on
//! the same type: an oracle outside the solve.
use super::*;
use crate::sens::dual2::Dual2;
use crate::sens::num::PkNum;

/// `cf = root(cf, 0, ctot) : cf + rtot·cf/(KD + cf) − ctot`, over `vars = [ctot, rtot, cf, KD]`.
fn binding_root() -> Bytecode {
    let v = |i| Box::new(Expression::VariableIdx(i));
    let bin = |a: Box<Expression>, op, b: Box<Expression>| Box::new(Expression::BinOp(a, op, b));
    let (ctot, rtot, cf, kd) = (v(0), v(1), v(2), v(3));
    let bound = bin(bin(rtot, BinOp::Mul, cf.clone()), BinOp::Div, bin(kd, BinOp::Add, cf.clone()));
    let residual = bin(bin(cf.clone(), BinOp::Add, bound), BinOp::Sub, ctot.clone());
    let lo = Box::new(Expression::Literal(0.0));
    let arg = bin(bin(bin(cf, BinOp::Add, lo), BinOp::Add, ctot), BinOp::Add, residual);
    compile_bytecode(&Expression::UnaryFn(ROOT_FN.into(), arg))
}

/// The positive root of `cf² − B·cf − KD·ctot`, `B = ctot − rtot − KD`, in the spelling that
/// does not cancel for the sign of `B` (#2846): `(B + S)/2` for `B > 0`, `2·KD·ctot/(S − B)`
/// otherwise.
fn closed_form<T: PkNum>(ctot: T, rtot: T, kd: T, b_positive: bool) -> T {
    let b = ctot - rtot - kd;
    let s = (b * b + T::from_f64(4.0) * kd * ctot).sqrt();
    if b_positive {
        T::from_f64(0.5) * (b + s)
    } else {
        T::from_f64(2.0) * kd * ctot / (s - b)
    }
}

/// Dies under: the chord steps removed (zero gradient), fewer than two of them (wrong Hessian),
/// a slope that is not `R_c` at the root, or the value lane moved by a step.
#[test]
fn root_jets_match_the_closed_form_through_second_order() {
    let bc = binding_root();
    let mut worst = [0.0_f64; 3];
    // Drug-excess, target-excess (B ≪ 0), and near-equimolar points.
    for &(ctot, rtot, kd) in
        &[(100.0, 5.0, 1.0), (0.5, 30.0, 1.0), (1e-2, 1e5, 2.0), (5.0, 5.0, 0.3)]
    {
        let vars: [Dual2<3>; 4] =
            [Dual2::var(ctot, 0), Dual2::var(rtot, 1), Dual2::constant(0.0), Dual2::var(kd, 2)];
        let mut st = Vec::new();
        let got = eval_bytecode_g::<Dual2<3>>(&bc, &[], &[], &[], &vars, &[], &mut st);
        let want = closed_form(vars[0], vars[1], vars[3], ctot - rtot - kd > 0.0);
        let rel = |a: f64, b: f64, scale: f64| (a - b).abs() / scale.max(f64::MIN_POSITIVE);
        assert!(got.value.is_finite() && want.value.is_finite());
        worst[0] = worst[0].max(rel(got.value, want.value, want.value.abs()));
        let gs = want.grad.iter().fold(0.0_f64, |m, x| m.max(x.abs()));
        let hs = want.hess.iter().flatten().fold(0.0_f64, |m, x| m.max(x.abs()));
        for i in 0..3 {
            assert!(got.grad[i].is_finite());
            worst[1] = worst[1].max(rel(got.grad[i], want.grad[i], gs));
            for j in 0..3 {
                assert!(got.hess[i][j].is_finite());
                worst[2] = worst[2].max(rel(got.hess[i][j], want.hess[i][j], hs));
            }
        }
        // The plain-value path (the lane evaluator declines, the generic one runs) agrees.
        let plain = [ctot, rtot, 0.0, kd];
        let v = eval_bytecode(&bc, &[], &[], &[], &plain, &[], &mut Vec::new());
        assert_eq!(v.to_bits(), got.value.to_bits(), "f64 and Dual2 value lanes differ");
    }
    eprintln!(
        "worst relative error: value {:.1e} gradient {:.1e} Hessian {:.1e}",
        worst[0], worst[1], worst[2]
    );
    // Measured (Linux x86_64): value 2.1e-16, gradient 2.8e-16, Hessian 1.6e-15, the last at
    // the near-equimolar point; bounds about 10× those.
    assert!(worst[0] <= 2e-15 && worst[1] <= 3e-15 && worst[2] <= 2e-14, "{worst:?}");
}

/// A bracket without a sign change is `NaN`, never a silent value.
#[test]
fn root_without_a_sign_change_is_nan() {
    let bc = binding_root();
    // rtot < 0: R(0) = −1 and R(1) = −5, no sign change over the bracket [0, ctot = 1].
    let v = eval_bytecode(&bc, &[], &[], &[], &[1.0, -10.0, 0.0, 1.0], &[], &mut Vec::new());
    assert!(v.is_nan(), "{v}");
}
