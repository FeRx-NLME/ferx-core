use super::*;
use crate::parser::model_parser::parse_model_string;
use crate::types::PkParams;
use std::collections::HashMap;

fn model(random: &str, cl: &str) -> CompiledModel {
    parse_model_string(&format!(
        "
[parameters]
  theta TVCL(5.0, 0.1, 50.0)
  theta TVV(50.0, 1.0, 500.0)
{random}
  sigma PROP ~ 0.02
[individual_parameters]
  CL = {cl}
  V  = TVV * exp(ETA_V)
[structural_model]
  pk one_cpt_iv(cl=CL, v=V)
[error_model]
  DV ~ proportional(PROP)
"
    ))
    .expect("parses")
}

fn twin(m: &CompiledModel) -> &NormalScores {
    m.normal_scores.as_ref().expect("wants a twin").as_ref().expect("has one")
}

fn cases() -> Vec<CompiledModel> {
    let v = "  omega ETA_V ~ 0.04\n";
    vec![
        model(&format!("  omega ETA_CL ~ 0.1 density uniform\n{v}"), "TVCL * exp(ETA_CL)"),
        model(&format!("  omega ETA_CL ~ 0.3 density pareto\n{v}"), "TVCL * ETA_CL"),
        model(
            &format!(
                "  theta P(1.4, 0.8, 5.0)\n  omega ETA_CL ~ 0.1 density pgeneralizedgaussian(P)\n{v}"
            ),
            "TVCL * exp(ETA_CL)",
        ),
        model(
            &format!("  omega ETA_CL ~ 0.2 density truncated(laplace, -0.5, 0.8)\n{v}"),
            "TVCL * exp(ETA_CL)",
        ),
        model(
            "  block_omega (ETA_CL, ETA_V) = [0.1, 0.03, 0.2] density copula(ETA_CL = uniform, \
             ETA_V = laplace)\n",
            "TVCL * exp(ETA_CL)",
        ),
        model(
            "  theta NU(6.0, 3.0, 50.0)\n  block_omega (ETA_CL, ETA_V) = [0.1, 0.03, 0.2] density \
             copula(ETA_CL = uniform, ETA_V = logistic, family = t(NU))\n",
            "TVCL * exp(ETA_CL)",
        ),
        model(
            "  theta TH(1.5, 0.1, 10.0)\n  omega ETA_CL ~ 0.1 density uniform\n  omega ETA_V ~ 0.2 \
             density laplace\n  copula (ETA_CL, ETA_V) ~ clayton(TH)\n",
            "TVCL * exp(ETA_CL)",
        ),
        // Shapes far from the usual ones: a cusp, and a variance ten times the typical value's.
        model(
            &format!(
                "  theta P(0.4, 0.3, 5.0)\n  omega ETA_CL ~ 0.1 density pgeneralizedgaussian(P)\n{v}"
            ),
            "TVCL * exp(ETA_CL)",
        ),
        model(&format!("  omega ETA_CL ~ 10.0 density gpd\n{v}"), "TVCL * ETA_CL"),
        // One side of a truncation open.
        model(
            &format!("  omega ETA_CL ~ 0.2 density truncated(laplace, -0.5, inf)\n{v}"),
            "TVCL * exp(ETA_CL)",
        ),
        model(
            &format!("  omega ETA_CL ~ 0.2 density truncated(laplace, -inf, 0.8)\n{v}"),
            "TVCL * exp(ETA_CL)",
        ),
        // Bounds that are θs, the lower one beside the gamma density's singular edge.
        model(
            &format!(
                "  theta LO(0.00001, 0.000001, 0.5)\n  theta HI(3.0, 1.0, 10.0)\n  \
                 omega ETA_CL ~ 2.0 density truncated(gamma, LO, HI)\n{v}"
            ),
            "TVCL * ETA_CL",
        ),
        // A mixture's own variance of the effect.
        parse_model_string(
            "[parameters]\n  theta TVCL(5.0, 0.1, 50.0)\n  theta TVV(50.0, 1.0, 500.0)\n  \
             omega ETA_CL ~ 0.1 density uniform\n  omega ETA_V ~ 0.04\n  sigma PROP ~ 0.02\n\
             [individual_parameters]\n  CL = if (MIXNUM == 1) TVCL * exp(ETA_CL) else 2 * TVCL * \
             exp(ETA_CL)\n  V = TVV * exp(ETA_V)\n[structural_model]\n  pk one_cpt_iv(cl=CL, \
             v=V)\n[error_model]\n  DV ~ proportional(PROP)\n[mixture]\n  nsub = 2\n  logit(1) \
             = 0\n  omega(2) ETA_CL ~ 0.3\n",
        )
        .expect("parses"),
    ]
}

/// A model without an edge or a kink gets no twin.
#[test]
fn a_smooth_model_has_no_twin() {
    let m = model("  omega ETA_CL ~ 0.1 density gamma\n  omega ETA_V ~ 0.04\n", "TVCL * ETA_CL");
    assert!(m.normal_scores.is_none());
}

/// `lift ∘ lower` is the identity, and the twin at `z` is the model at the lifted latent.
#[test]
fn the_twin_is_the_model_at_the_lifted_latent() {
    for (case, m) in cases().into_iter().enumerate() {
        let t = twin(&m);
        let p = &m.default_params;
        let low = t.lower(p);
        assert!(low.omega_fixed.iter().zip(&low.omega.eta_names).any(|(f, _)| *f), "fixed scores");
        let back = t.lift(&low, p);
        assert!((&back.omega.matrix - &p.omega.matrix).amax() <= 1e-15, "{:?}", back.omega.matrix);
        assert_eq!(back.theta, p.theta);
        for z in [
            [0.4, -0.7],
            [-1.6, 0.2],
            [2.1, 1.3],
            [6.0, -8.0],
            [-6.0, 8.0],
            [8.0, -6.0],
            [-8.0, 6.0],
        ] {
            let (latent, jac) = t.lift_eta(&low.theta, &DVector::from_row_slice(&z), false, 1);
            let back = t.lower_eta(&low.theta, &latent, false, 1);
            // What rounding the latent leaves of the scores: its ulps through `∂z/∂latent`,
            // large where an untruncated effect has all but reached its support's edge.
            let ulps = latent.map(|x| 4.0 * f64::EPSILON * (1.0 + x.abs()));
            let room = jac.clone().try_inverse().map(|j| j.abs() * ulps);
            for k in 0..2 {
                let off = (back[k] - z[k]).abs();
                let bound = 1e-12 + room.as_ref().map_or(f64::INFINITY, |r| r[k]);
                assert!(off <= bound, "case {case} at {z:?}: score {k} off by {off:e} > {bound:e}");
            }
            let read = |m: &CompiledModel, th: &[f64], eta: &[f64]| -> PkParams {
                (m.pk_param_fn)(th, eta, &HashMap::new(), 0.0)
            };
            let (a, b) = (read(&m, &p.theta, latent.as_slice()), read(&t.model, &low.theta, &z));
            for k in 0..2 {
                assert!((a.values[k] / b.values[k] - 1.0).abs() <= 1e-13, "{k}: {a:?} {b:?}");
            }
            // Differences of the latent resolve its slope only away from the edges.
            for j in (0..2).filter(|_| z.iter().all(|v| v.abs() < 3.0)) {
                let at = |h: f64| {
                    let mut w = DVector::from_row_slice(&z);
                    w[j] += h;
                    t.lift_eta(&low.theta, &w, false, 1).0
                };
                let fd = (at(1e-5) - at(-1e-5)) / 2e-5;
                assert!((fd - jac.column(j)).amax() <= 1e-8 * (1.0 + jac.amax()), "{jac}");
            }
        }
    }
}

/// The packed Jacobian against differences of `lift` in the twin's packed coordinates.
///
/// Mutation: `½` left out of a variance's row doubles it.
#[test]
fn the_packed_jacobian_is_that_of_lift() {
    use crate::estimation::parameterization::{pack_params, packed_fixed_mask, unpack_params};
    for m in cases() {
        let t = twin(&m);
        let low = t.lower(&m.default_params);
        let x = pack_params(&low);
        let at = |x: &[f64]| {
            DVector::from_vec(pack_params(&t.lift(&unpack_params(x, &low), &m.default_params)))
        };
        let jac = t.packed_jacobian(&low, &m.default_params);
        for k in (0..x.len()).filter(|&k| !packed_fixed_mask(&low)[k]) {
            let moved = |h: f64| {
                let mut y = x.clone();
                y[k] += h;
                at(&y)
            };
            let fd = (moved(1e-5) - moved(-1e-5)) / 2e-5;
            let gap = (fd - jac.column(k)).amax();
            assert!(gap <= 1e-8 * (1.0 + jac.column(k).amax()), "{k}: {gap:e}\n{jac}");
        }
    }
}

/// A prior on an effect's variance is the same normal on `ln ω` in the twin.
#[test]
fn a_prior_on_a_variance_moves_to_its_theta() {
    for (line, value) in [
        ("0.1 density uniform prior(0.1, rse = 20%)", 0.1),
        ("0.3 (sd) density uniform prior(0.3, rse = 20%)", 0.09),
    ] {
        let m = model(
            &format!("  omega ETA_CL ~ {line}\n  omega ETA_V ~ 0.04\n"),
            "TVCL * exp(ETA_CL)",
        );
        let p = &twin(&m).model.priors[0];
        assert_eq!(
            (p.name.as_str(), p.kind),
            ("OMEGA(ETA_CL)", Some(crate::types::ParameterKind::Theta))
        );
        assert!((p.value - value).abs() < 1e-15);
        let crate::types::PriorSpread::Rse(rse) = p.spread else { panic!("{:?}", p.spread) };
        let on_sd = if value == 0.1 { 1.0 } else { 2.0 };
        let spread = |r: f64| (1.0 + r * r).ln().sqrt();
        assert!((spread(rse) - on_sd * spread(0.2)).abs() < 1e-14);
    }
}
