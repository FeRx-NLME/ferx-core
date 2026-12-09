//! #3533: two θ / η / σ names that differ only in case are refused at parse
//! (`E_PARAMETERS_CASE_TWINS`), since a fit's names read case-insensitively (the FREM
//! warm start) would give the second twin the first one's value.
use super::parse_full_model;

const BASE: &str =
    "[parameters]\n  theta TVCL(0.2, 0.001, 10.0)\n  theta TVV(10.0, 0.1, 500.0)\n  \
                    omega ETA_CL ~ 0.09\n  omega ETA_V ~ 0.04\n  sigma PROP_ERR ~ 0.02\n\
                    {extra}\n\
                    [individual_parameters]\n  CL = TVCL * exp(ETA_CL)\n  V = TVV * exp(ETA_V)\n\n\
                    [structural_model]\n  pk one_cpt_iv(cl=CL, v=V)\n\n\
                    [error_model]\n  DV ~ proportional(PROP_ERR)\n";

fn model(extra: &str) -> String {
    BASE.replace("{extra}", extra)
}

/// Dies under: the `reject_parameter_case_twins` call deleted (each twin model parses),
/// or one kind dropped from its list (that kind's pair parses). The kind named in the
/// message is the discriminator: each message names its own kind and no other.
#[test]
fn a_case_twin_of_each_kind_is_refused_and_named_by_kind() {
    for (extra, kind, a, b) in [
        ("  theta tvcl(0.3, 0.001, 10.0)", "theta", "TVCL", "tvcl"),
        ("  omega eta_cl ~ 0.1", "omega", "ETA_CL", "eta_cl"),
        ("  sigma prop_err ~ 0.01", "sigma", "PROP_ERR", "prop_err"),
    ] {
        let err = parse_full_model(&model(extra)).err().unwrap_or_else(|| panic!("{kind}: parsed"));
        assert!(err.starts_with("E_PARAMETERS_CASE_TWINS: "), "{kind}: {err}");
        assert!(
            err.contains(&format!("{kind} `{a}` and {kind} `{b}`")),
            "{kind}: the message names both spellings and their kind: {err}"
        );
        assert!(
            err.ends_with(
                "A name read case-insensitively (a FREM warm start from a fit) would give \
                 both the first one's value. Rename one."
            ),
            "{kind}: the message gives its reason and remedy: {err}"
        );
        for other in ["theta", "omega", "sigma"].into_iter().filter(|k| *k != kind) {
            assert!(!err.contains(other), "{kind}: the message names `{other}`: {err}");
        }
    }
}

/// Neg: a pair across kinds (`theta TVCL` beside `omega tvcl`) parses: no consumer
/// matches names of different kinds against each other.
#[test]
fn a_case_pair_across_kinds_parses() {
    parse_full_model(&model("  omega tvcl ~ 0.1")).expect("a cross-kind pair parses");
}

/// Neg: the base model, with names distinct beyond case, still parses.
#[test]
fn distinct_parameter_names_parse() {
    parse_full_model(&model("")).expect("the base model parses");
}
