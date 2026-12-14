//! `CompiledModel::theta_transform` beyond the exact two-term patterns: a
//! probability-scale θ written `inv_logit(logit(TH) + …)` (#3625), whose
//! `LogitProbability` SIR, the asymptotic uncertainty draws and Bayes read to keep it
//! inside (0, 1), and a log- or logit-scale θ (`exp(TVCL) * exp(ETA_CL)`,
//! `inv_logit(TH + 0.1*WT + ETA)`, #3624), whose `Log` / `Logit` is reported only.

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

/// A body that assigns `CL` and `V`, with a log-scale `TVCL`, a logit-scale `TH` and a
/// shape `L`, and the `ETA_CL` / `ETA_V` / `K` the rows read.
fn parsed(indiv: &str) -> crate::types::CompiledModel {
    let text = format!(
        "[parameters]\n  theta TVCL(0.5, -10.0, 10.0)\n  theta TVV(10.0, 0.1, 500.0)\n  \
         theta TH(0.4, 0.001, 0.999)\n  theta L(0.3, -3.0, 3.0)\n  \
         omega ETA_CL ~ 0.09\n  omega ETA_V ~ 0.04\n  kappa K ~ 0.04\n  sigma EPS ~ 0.02\n\n\
         [individual_parameters]\n{indiv}\n\n\
         [structural_model]\n  pk one_cpt_iv(cl=CL, v=V)\n\n\
         [error_model]\n  DV ~ proportional(EPS)\n"
    );
    parse_model_string(&text).unwrap_or_else(|e| panic!("parse failed: {e}\n{text}"))
}

/// `transform` of θ `name`, and every ETA entry as `eta:parameter:type:linked θ`.
fn transform_and_etas(indiv: &str, name: &str) -> (ThetaTransform, Vec<String>) {
    let m = parsed(indiv);
    let i = m.theta_names.iter().position(|n| n == name).expect("θ declared");
    let etas = m
        .eta_param_info
        .iter()
        .map(|e| {
            let p = &e.individual_param_name;
            format!("{}:{p}:{:?}:{:?}", e.eta_name, e.param_type, e.linked_theta)
        })
        .collect();
    (m.theta_transform[i], etas)
}

/// Every row reported `Identity` before #3624, except the exact `exp(TVCL + ETA_CL)`
/// (either order). θ is a positive term of its own `exp` argument in each; what sits
/// above that `exp`, the ETA's label and its shape do not matter. The ETA entries are
/// frozen at the merge-base (`193647da2`): the transform rule moves none of them.
/// Dies under: the `Log` count dropped from `scale_thetas` (every row).
#[test]
fn a_log_scale_theta_reports_log() {
    let rows: [(&str, &[&str]); 18] = [
        ("  CL = exp(TVCL + ETA_CL)\n  V = TVV * exp(ETA_V)", &["ETA_CL:CL:LogNormal:Some(\"TVCL\")", "ETA_V:V:LogNormal:Some(\"TVV\")"]),
        ("  CL = exp(ETA_CL + TVCL)\n  V = TVV * exp(ETA_V)", &["ETA_CL:CL:LogNormal:Some(\"TVCL\")", "ETA_V:V:LogNormal:Some(\"TVV\")"]),
        ("  CL = exp(TVCL) * exp(ETA_CL)\n  V = TVV * exp(ETA_V)", &["ETA_CL:CL:LogNormal:None", "ETA_V:V:LogNormal:Some(\"TVV\")"]),
        ("  CL = exp(ETA_CL) * exp(TVCL)\n  V = TVV * exp(ETA_V)", &["ETA_CL:CL:LogNormal:None", "ETA_V:V:LogNormal:Some(\"TVV\")"]),
        ("  CL = exp(TVCL)\n  V = TVV * exp(ETA_V)", &["ETA_V:V:LogNormal:Some(\"TVV\")"]),
        ("  TCL = exp(TVCL)\n  CL = TCL * exp(ETA_CL)\n  V = TVV * exp(ETA_V)", &["ETA_CL:CL:LogNormal:None", "ETA_V:V:LogNormal:Some(\"TVV\")"]),
        ("  CL = exp(TVCL) * (WT/70)^0.75 * exp(ETA_CL)\n  V = TVV * exp(ETA_V)", &["ETA_CL:CL:LogNormal:None", "ETA_V:V:LogNormal:Some(\"TVV\")"]),
        ("  CL = exp(TVCL + 0.75*log(WT/70) + ETA_CL)\n  V = TVV * exp(ETA_V)", &["ETA_CL:CL:LogNormal:None", "ETA_V:V:LogNormal:Some(\"TVV\")"]),
        ("  CL = exp(TVCL - 0.1*WT + ETA_CL)\n  V = TVV * exp(ETA_V)", &["ETA_CL:CL:LogNormal:None", "ETA_V:V:LogNormal:Some(\"TVV\")"]),
        ("  CL = exp(TVCL + ETA_CL + K)\n  V = TVV * exp(ETA_V)", &["ETA_CL:CL:LogNormal:None", "ETA_V:V:LogNormal:Some(\"TVV\")"]),
        ("  CL = exp(TVCL) * exp(ETA_CL + K)\n  V = TVV * exp(ETA_V)", &["ETA_CL:CL:LogNormal:None", "ETA_V:V:LogNormal:Some(\"TVV\")"]),
        ("  CL = exp(TVCL + boxcox(ETA_CL, L))\n  V = TVV * exp(ETA_V)", &["ETA_CL:CL:Custom:None", "ETA_V:V:LogNormal:Some(\"TVV\")"]),
        ("  CL = exp(TVCL) + ETA_CL\n  V = TVV * exp(ETA_V)", &["ETA_CL:CL:Additive:None", "ETA_V:V:LogNormal:Some(\"TVV\")"]),
        ("  CL = TVV / exp(TVCL) * exp(ETA_CL)\n  V = TVV * exp(ETA_V)", &["ETA_CL:CL:LogNormal:None", "ETA_V:V:LogNormal:Some(\"TVV\")"]),
        ("  CL = exp(TVCL)^0.5 * exp(ETA_CL)\n  V = TVV * exp(ETA_V)", &["ETA_CL:CL:LogNormal:None", "ETA_V:V:LogNormal:Some(\"TVV\")"]),
        ("  if (WT > 70) {\n    CL = exp(TVCL) * exp(ETA_CL)\n  } else {\n    CL = exp(TVCL + 0.1) * exp(ETA_CL)\n  }\n  V = TVV * exp(ETA_V)", &["ETA_CL:CL:LogNormal:None", "ETA_V:V:LogNormal:Some(\"TVV\")"]),
        ("  ECL = TVCL + ETA_CL\n  CL = exp(ECL)\n  V = TVV * exp(ETA_V)", &["ETA_CL:ECL:LogNormal:None", "ETA_V:V:LogNormal:Some(\"TVV\")"]),
        ("  LCL = TVCL + 0.75*log(WT/70)\n  CL = exp(LCL + ETA_CL)\n  V = TVV * exp(ETA_V)", &["ETA_CL:CL:LogNormal:None", "ETA_V:V:LogNormal:Some(\"TVV\")"]),
    ];
    assert_rows(&rows, "TVCL", ThetaTransform::Log);
}

/// Each `(body, frozen ETA entries)` row reports `want` for θ `name`.
fn assert_rows(rows: &[(&str, &[&str])], name: &str, want: ThetaTransform) {
    for (indiv, etas) in rows {
        let etas: Vec<String> = etas.iter().map(|s| s.to_string()).collect();
        assert_eq!(transform_and_etas(indiv, name), (want, etas), "{indiv}");
    }
}

/// θ off its own log scale: natural (`TVCL * exp`, `log(TVCL)`), scaled, negated (the
/// natural value would be `exp(-θ)`), also read raw elsewhere (no single natural value),
/// an intermediate used negatively, raw or assigned twice, and the `exp` of a hand-written
/// logistic, which is not a log scale.
#[test]
fn a_theta_off_its_own_log_scale_stays_identity() {
    for indiv in [
        "  CL = TVCL * exp(ETA_CL)\n  V = TVV * exp(ETA_V)",
        // Dies under: a term that only contains θ counted.
        "  CL = exp(log(TVCL) + ETA_CL)\n  V = TVV * exp(ETA_V)",
        "  CL = exp(2*TVCL) * exp(ETA_CL)\n  V = TVV * exp(ETA_V)",
        // Dies under: the sign ignored.
        "  CL = exp(-TVCL) * exp(ETA_CL)\n  V = TVV * exp(ETA_V)",
        "  CL = TVV / exp(-TVCL) * exp(ETA_CL)\n  V = TVV * exp(ETA_V)",
        "  CL = exp(0.1*WT - TVCL + ETA_CL)\n  V = TVV * exp(ETA_V)",
        "  ECL = TVCL + ETA_CL\n  CL = exp(-ECL)\n  V = TVV * exp(ETA_V)",
        // Dies under: "any appearance" for "every". The second row was `Log` before
        // #3624, from the `exp(THETA + ETA)` pattern alone.
        "  CL = exp(TVCL) * exp(ETA_CL)\n  V = TVV * TVCL * exp(ETA_V)",
        "  CL = exp(TVCL + ETA_CL)\n  V = TVV * TVCL * exp(ETA_V)",
        "  ECL = TVCL + 0.1*WT\n  CL = exp(ECL + ETA_CL) * ECL\n  V = TVV * exp(ETA_V)",
        "  ECL = TVCL + ETA_CL\n  if (WT > 70) {\n    ECL = 0.2\n  }\n  CL = exp(ECL)\n  V = TVV * exp(ETA_V)",
        // Dies under: the hand-written logistic's `exp` read as a log scale.
        "  CL = 1 / (1 + exp(TVCL)) * exp(ETA_CL)\n  V = TVV * exp(ETA_V)",
    ] {
        assert_eq!(transform_and_etas(indiv, "TVCL").0, ThetaTransform::Identity, "{indiv}");
    }
}

/// The logit-scale twin of [`a_log_scale_theta_reports_log`]: θ a positive term of an
/// `inv_logit` / `expit` argument, or a negative one of `x` in the hand-written
/// `1 / (1 + exp(x))`. The first five rows were `Logit` before #3624 too.
/// Dies under: the `Logit` count dropped from `scale_thetas` (every row).
#[test]
fn a_logit_scale_theta_reports_logit() {
    let rows: [(&str, &[&str]); 12] = [
        ("  CL = TVCL * exp(ETA_CL)\n  FR = inv_logit(TH + ETA_V)\n  V = TVV * FR", &["ETA_CL:CL:LogNormal:Some(\"TVCL\")", "ETA_V:FR:Logit:Some(\"TH\")"]),
        ("  CL = TVCL * exp(ETA_CL)\n  FR = inv_logit(ETA_V + TH)\n  V = TVV * FR", &["ETA_CL:CL:LogNormal:Some(\"TVCL\")", "ETA_V:FR:Logit:Some(\"TH\")"]),
        ("  CL = TVCL * exp(ETA_CL)\n  FR = expit(TH + ETA_V)\n  V = TVV * FR", &["ETA_CL:CL:LogNormal:Some(\"TVCL\")", "ETA_V:FR:Logit:Some(\"TH\")"]),
        ("  CL = TVCL * exp(ETA_CL)\n  FR = 1 / (1 + exp(-(TH + ETA_V)))\n  V = TVV * FR", &["ETA_CL:CL:LogNormal:Some(\"TVCL\")", "ETA_V:FR:Logit:Some(\"TH\")"]),
        ("  CL = TVCL * exp(ETA_CL)\n  FR = 1 / (exp(0 - TH - ETA_V) + 1)\n  V = TVV * FR", &["ETA_CL:CL:LogNormal:Some(\"TVCL\")", "ETA_V:FR:Logit:Some(\"TH\")"]),
        ("  CL = TVCL * exp(ETA_CL)\n  FR = inv_logit(TH + 0.1*WT + ETA_V)\n  V = TVV * FR", &["ETA_CL:CL:LogNormal:Some(\"TVCL\")", "ETA_V:FR:Logit:None"]),
        ("  CL = TVCL * exp(ETA_CL)\n  FR = inv_logit(TH + ETA_V + K)\n  V = TVV * FR", &["ETA_CL:CL:LogNormal:Some(\"TVCL\")", "ETA_V:FR:Logit:None"]),
        ("  CL = TVCL * exp(ETA_CL)\n  FR = inv_logit(TH)\n  V = TVV * FR", &["ETA_CL:CL:LogNormal:Some(\"TVCL\")"]),
        ("  CL = TVCL * exp(ETA_CL)\n  TF = inv_logit(TH)\n  FR = TF * exp(ETA_V)\n  V = TVV * FR", &["ETA_CL:CL:LogNormal:Some(\"TVCL\")", "ETA_V:FR:LogNormal:None"]),
        ("  CL = TVCL * exp(ETA_CL)\n  FR = inv_logit(TH + boxcox(ETA_V, L))\n  V = TVV * FR", &["ETA_CL:CL:LogNormal:Some(\"TVCL\")", "ETA_V:FR:Custom:None"]),
        ("  CL = TVCL * exp(ETA_CL)\n  FR = 1 / (1 + exp(-(TH + 0.1*WT + ETA_V)))\n  V = TVV * FR", &["ETA_CL:CL:LogNormal:Some(\"TVCL\")", "ETA_V:FR:Custom:None"]),
        ("  CL = TVCL * exp(ETA_CL)\n  LF = TH + ETA_V\n  FR = inv_logit(LF)\n  V = TVV * FR", &["ETA_CL:CL:LogNormal:Some(\"TVCL\")", "ETA_V:LF:Logit:None"]),
    ];
    assert_rows(&rows, "TH", ThetaTransform::Logit);
}

/// θ off its own logit scale: scaled, negated (positive in the hand-written form, whose
/// argument is negated), or also read raw (was `Logit` before #3624).
#[test]
fn a_theta_off_its_own_logit_scale_stays_identity() {
    for indiv in [
        "  CL = TVCL * exp(ETA_CL)\n  FR = inv_logit(2*TH + ETA_V)\n  V = TVV * FR",
        // Dies under: the sign ignored.
        "  CL = TVCL * exp(ETA_CL)\n  FR = inv_logit(-TH + ETA_V)\n  V = TVV * FR",
        "  CL = TVCL * exp(ETA_CL)\n  FR = 1 / (1 + exp(TH + ETA_V))\n  V = TVV * FR",
        // Dies under: "any appearance" for "every".
        "  CL = TVCL * exp(ETA_CL)\n  F1 = inv_logit(TH + ETA_V)\n  FR = F1 * TH\n  V = TVV * FR",
    ] {
        assert_eq!(transform_and_etas(indiv, "TH").0, ThetaTransform::Identity, "{indiv}");
    }
}
