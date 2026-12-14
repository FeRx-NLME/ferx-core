//! `CompiledModel::theta_transform` for a probability-scale θ written
//! `inv_logit(logit(TH) + …)` beyond the exact two-term form (#3625). SIR, the
//! asymptotic uncertainty draws and Bayes read `LogitProbability` to keep such a
//! θ inside (0, 1); `Identity` sends it log-normal.

use crate::parser::model_parser::parse_model_string;
use crate::types::ThetaTransform;

/// `theta_transform` of `TH` (index 2) for an `[individual_parameters]` body that
/// assigns `FR`; `FR` scales the volume so the model compiles.
fn th_transform(indiv: &str) -> ThetaTransform {
    th_transform_with(indiv, "pk one_cpt_iv(cl=CL, v=V)")
}

/// [`th_transform`] with the structural model's `pk` line.
fn th_transform_with(indiv: &str, pk: &str) -> ThetaTransform {
    let text = format!(
        r#"
[parameters]
  theta TVCL(0.2, 0.001, 10.0)
  theta TVV(10.0, 0.1, 500.0)
  theta TH(0.4, 0.001, 0.999)
  omega ETA_CL ~ 0.09
  omega ETA_V  ~ 0.04
  sigma PROP_ERR ~ 0.02 (sd)

[individual_parameters]
  CL = TVCL * exp(ETA_CL)
{indiv}
  V = TVV * FR

[structural_model]
  {pk}

[error_model]
  DV ~ proportional(PROP_ERR)
"#
    );
    let model = parse_model_string(&text).expect("model parses");
    model.theta_transform[2]
}

#[test]
fn probability_scale_theta_with_covariate_eta_or_alone_is_logit_probability() {
    for indiv in [
        // The exact two-term form, already named by `classify_expr`, and
        // written out by hand (`-x` desugars to `0 - x`).
        "  FR = inv_logit(logit(TH) + ETA_V)",
        "  FR = 1 / (1 + exp(-(logit(TH) + ETA_V)))",
        "  FR = 1 / (exp(0 - logit(TH) - ETA_V) + 1)",
        // The rows #3625 measured as `Identity`.
        "  FR = inv_logit(logit(TH) + 0.1*WT + ETA_V)",
        "  FR = inv_logit(logit(TH))",
        // Other `+`/`-` positions and the `expit` spelling.
        "  FR = inv_logit(0.1*WT + ETA_V + logit(TH))",
        "  FR = expit(logit(TH) - 0.1*WT + ETA_V)",
        // Through intermediates: the sum, a chain of sums, and an
        // `inv_logit` that is itself an intermediate.
        "  LP = logit(TH) + 0.1*WT\n  FR = inv_logit(LP + ETA_V)",
        "  LT = logit(TH)\n  LP = LT - 0.1*WT\n  FR = inv_logit(ETA_V + LP)",
        "  TVF = inv_logit(logit(TH) + 0.1*WT)\n  FR = inv_logit(logit(TVF) + ETA_V)",
        // Two appearances.
        "  F1 = inv_logit(logit(TH) + ETA_V)\n  FR = F1 * inv_logit(logit(TH) + 0.2*WT)",
    ] {
        assert_eq!(th_transform(indiv), ThetaTransform::LogitProbability, "{indiv}");
    }
}

#[test]
fn theta_with_any_appearance_off_the_probability_scale_stays_identity() {
    for indiv in [
        // A second, bare appearance: θ is not only a probability, with and
        // without the two-term form `classify_expr` names on its own.
        "  F1 = inv_logit(logit(TH) + 0.1*WT + ETA_V)\n  FR = F1 * TH",
        "  F1 = inv_logit(logit(TH) + ETA_V)\n  FR = F1 * TH",
        "  F1 = 1 / (1 + exp(-(logit(TH) + ETA_V)))\n  FR = F1 * TH",
        // `logit(θ)` scaled, or outside an `inv_logit` argument.
        "  FR = inv_logit(2*logit(TH) + ETA_V)",
        "  FR = exp(logit(TH) + ETA_V)",
        // θ itself inside a logit argument term, not `logit(θ)`.
        "  FR = inv_logit(logit(TH*0.5) + ETA_V)",
        // An intermediate with a use off the probability scale.
        "  LP = logit(TH) + 0.1*WT\n  FR = inv_logit(LP + ETA_V) * exp(LP)",
        // ... one step further down a chain.
        "  LT = logit(TH)\n  LP = LT + 0.1*WT\n  FR = inv_logit(LP + ETA_V) * exp(LP)",
        // Assigned twice (here in an `if`): not one definition.
        "  LP = logit(TH)\n  if (WT > 70) { LP = 0.2 }\n  FR = inv_logit(LP + 0.1*WT + ETA_V)",
    ] {
        assert_eq!(th_transform(indiv), ThetaTransform::Identity, "{indiv}");
    }
}

#[test]
fn intermediate_another_block_reads_is_not_only_an_argument_term() {
    let indiv = "  LP = logit(TH) + 0.1*WT\n  FR = inv_logit(LP + ETA_V)";
    assert_eq!(th_transform(indiv), ThetaTransform::LogitProbability);
    // The structural model reading `LP` (as the depot rate) is a use the
    // `[individual_parameters]` count cannot see.
    let ka = "pk one_cpt_oral(cl=CL, v=V, ka=LP)";
    assert_eq!(th_transform_with(indiv, ka), ThetaTransform::Identity);
}

#[test]
fn logit_scale_theta_keeps_logit() {
    // `inv_logit(TH + ETA)`: θ on the logit scale, not a probability.
    assert_eq!(th_transform("  FR = inv_logit(TH + ETA_V)"), ThetaTransform::Logit);
}
