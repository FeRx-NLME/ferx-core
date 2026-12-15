//! #2911: the fit YAML's estimate sections — top-level and under `estimates:` — and
//! `fit.json`'s `estimates` object are one table rendered three times.

use super::*;
use crate::types::{
    EtaParamInfo, EtaParamType, HeldAtBound, HeldReason, MixtureOverrideParam, ParameterKind,
    ResidualCorrelation, SigmaType,
};
use nalgebra::DMatrix;

/// Every shape the estimate sections render: a FIX θ, a θ held on its bound, a θ with no
/// SE entry; a 2×2 **block** Ω (one off-diagonal, full lower-triangle SEs) with a
/// log-normal and an additive η; a proportional and an additive σ (the latter FIX) and a
/// free ρ between them; a 2×2 block κ with a level and a weight; one Ω and one σ
/// `[mixture]` override, one of them held.
pub(super) fn rich_result() -> FitResult {
    let mut r = crate::types::test_helpers::minimal_fit_result();
    r.theta = vec![1.5, 20.0, 0.75, 1e-9];
    r.theta_names = vec!["CL".into(), "V".into(), "KA".into(), "TINY".into()];
    r.theta_fixed = vec![false, true, false, false];
    r.se_theta = Some(vec![0.15, 0.0, 0.0, 0.25]);
    r.held_at_bound = vec![
        HeldAtBound {
            name: "KA".into(),
            kind: ParameterKind::Theta,
            index: 2,
            packed_index: 2,
            reason: HeldReason::ProfiledBound,
            class: None,
        },
        HeldAtBound {
            name: "add_MIX2".into(),
            kind: ParameterKind::Sigma,
            index: 1,
            packed_index: 12,
            reason: HeldReason::CollapsedAtGuard,
            class: Some(2),
        },
    ];
    r.omega = DMatrix::from_row_slice(2, 2, &[0.09, 0.03, 0.03, 0.16]);
    r.omega_init = r.omega.clone();
    r.omega_is_diagonal = Some(false);
    r.se_omega = Some(vec![0.01, 0.005, 0.02]);
    r.eta_param_info = vec![
        EtaParamInfo {
            eta_name: "eta_CL".into(),
            param_type: EtaParamType::LogNormal,
            linked_theta: Some("CL".into()),
            individual_param_name: "CL".into(),
            distribution: None,
        },
        EtaParamInfo {
            eta_name: "eta_V".into(),
            param_type: EtaParamType::Additive,
            linked_theta: Some("V".into()),
            individual_param_name: "V".into(),
            distribution: None,
        },
    ];
    r.sigma = vec![0.12, 0.5];
    r.sigma_names = vec!["prop".into(), "add".into()];
    r.sigma_types = vec![SigmaType::Proportional, SigmaType::Additive];
    r.sigma_fixed = vec![false, true];
    r.se_sigma = Some(vec![0.012, 0.0]);
    r.error_model = crate::types::ErrorModel::Combined;
    r.residual_correlations = vec![ResidualCorrelation { sigma_i: 1, sigma_j: 0, rho: 0.25 }];
    r.residual_correlation_fixed = vec![false];
    r.se_residual_correlations = Some(vec![0.05]);
    r.omega_iov = Some(DMatrix::from_row_slice(2, 2, &[0.04, 0.01, 0.01, 0.0625]));
    r.kappa_names = vec!["KAPPA_CL".into(), "KAPPA_V".into()];
    r.kappa_fixed = vec![false, false];
    r.kappa_is_diagonal = Some(false);
    r.se_kappa = Some(vec![0.004, 0.006]);
    r.kappa_levels = vec!["OCC".into(), "OCC".into()];
    r.kappa_param_types = vec![EtaParamType::LogNormal, EtaParamType::Additive];
    r.kappa_weights = vec![Some("NARM".into()), None];
    r.kappa_weight_typical = vec![Some(4.0), None];
    let param = |name: &str, kind, index, packed_index| {
        let mut p: MixtureOverrideParam = serde_json::from_value(serde_json::json!({
            "name": name, "kind": kind, "index": index, "class": 2,
            "packed_index": packed_index, "fixed": false,
        }))
        .unwrap();
        p.name = name.into();
        p
    };
    r.mixture_override_params =
        vec![param("eta_CL_MIX2", "Omega", 0, 11), param("add_MIX2", "Sigma", 1, 12)];
    r.mixture_overrides = Some(vec![0.3, 0.7]);
    r.se_mixture_overrides = Some(vec![0.06, 0.0]);
    r
}

/// The YAML's estimate sections, read back as `(section, entry, field) → scalar text`:
/// the top-level copies (`nested = false`) or the `estimates:` block (`nested = true`).
/// Only the sections [`estimate_sections`] owns, at the writer's exact indentation.
fn yaml_estimate_fields(
    yaml: &str, nested: bool,
) -> std::collections::BTreeMap<(String, String, String), String> {
    const OWNED: &[&str] =
        &["theta", "omega", "sigma", "block_sigma", "omega_iov", "mixture_overrides"];
    let base = if nested { 2 } else { 0 };
    let mut out = std::collections::BTreeMap::new();
    let mut in_estimates = false;
    let (mut section, mut entry): (Option<String>, Option<String>) = (None, None);
    for line in yaml.lines() {
        let indent = line.len() - line.trim_start().len();
        let t = line.trim();
        if t.is_empty() {
            continue;
        }
        if indent == 0 {
            in_estimates = t == "estimates:";
            section = None;
            entry = None;
            if nested {
                continue;
            }
        }
        if nested && !in_estimates {
            continue;
        }
        if indent == base {
            let key = t.split(':').next().unwrap();
            section = OWNED.contains(&key).then(|| key.to_string());
            entry = None;
        } else if indent == base + 2 && section.is_some() {
            let name = t.trim_end_matches(':');
            // A quoted name (always under `estimates:`, else only `YES`-like ones) is
            // `yaml_quote`d, whose escapes are JSON's.
            entry = Some(if name.starts_with('"') {
                serde_json::from_str::<String>(name).unwrap_or_else(|e| panic!("{name}: {e}"))
            } else {
                name.to_string()
            });
        } else if indent == base + 4 {
            if let (Some(s), Some(e)) = (&section, &entry) {
                let (k, v) = t.split_once(": ").unwrap_or_else(|| panic!("{line}"));
                // A quoted scalar compares by the string it denotes: a `base` name is
                // quoted under `estimates:` and bare at the top level.
                let v = if v.starts_with('"') {
                    serde_json::from_str::<String>(v).unwrap_or_else(|e| panic!("{v}: {e}"))
                } else {
                    v.to_string()
                };
                out.insert((s.clone(), e.clone(), k.to_string()), v);
            }
        }
    }
    out
}

/// The JSON `estimates` object flattened the same way.
fn json_estimate_fields(
    estimates: &serde_json::Value,
) -> std::collections::BTreeMap<(String, String, String), serde_json::Value> {
    let mut out = std::collections::BTreeMap::new();
    for (s, entries) in estimates.as_object().expect("estimates is an object") {
        for (e, fields) in entries.as_object().expect("a section is an object") {
            for (k, v) in fields.as_object().expect("an entry is an object") {
                out.insert((s.clone(), e.clone(), k.clone()), v.clone());
            }
        }
    }
    out
}

/// Assert the YAML file and the JSON `estimates` of `r` carry the same sections, entries
/// and fields, with the JSON value being the YAML's before rounding. Returns the
/// number of fields compared, so a caller can assert the fixture reached them.
fn assert_yaml_and_json_agree(r: &FitResult) -> usize {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("m-fit.yaml");
    write_estimates_yaml(r, path.to_str().unwrap()).unwrap();
    let text = std::fs::read_to_string(&path).unwrap();
    let yaml = yaml_estimate_fields(&text, false);
    // The `estimates:` block is the top-level sections again, field for field: one path
    // reads both files, and the old top-level one keeps working.
    assert_eq!(
        yaml_estimate_fields(&text, true),
        yaml,
        "the YAML's `estimates:` block differs from its top-level sections:\n{text}"
    );
    assert_eq!(text.matches("\nestimates:\n").count(), 1, "{text}");
    // Through the writer and `serde_json`'s text, as a reader of `{model}-fit.json` sees it.
    let json_path = dir.path().join("m-fit.json");
    write_result_json(r, json_path.to_str().unwrap()).unwrap();
    let full: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(&json_path).unwrap()).unwrap();
    let json = json_estimate_fields(&full["estimates"]);

    let yaml_keys: Vec<_> = yaml.keys().collect();
    let json_keys: Vec<_> = json.keys().collect();
    assert_eq!(yaml_keys, json_keys, "YAML and JSON estimate fields differ");

    for (key, text) in &yaml {
        let v = &json[key];
        let ok = match v {
            serde_json::Value::Null => text == "~" || text == "NaN" || text.ends_with("inf"),
            serde_json::Value::Bool(b) => text == &b.to_string(),
            serde_json::Value::String(s) => text == s || text == &yaml_quote(s),
            serde_json::Value::Number(n) => {
                let x = n.as_f64().unwrap();
                assert!(x.is_finite(), "{key:?}");
                // The YAML's decimals, re-rendered from the full-precision JSON value.
                let decimals = text.split_once('.').map_or(0, |(_, d)| d.len());
                format!("{x:.decimals$}") == *text
            }
            other => panic!("{key:?}: unexpected JSON value {other}"),
        };
        assert!(ok, "{key:?}: YAML `{text}` vs JSON {v}");
    }
    yaml.len()
}

/// Every parameter renderer's text for `r`, one titled block each: the fit YAML, the
/// JSON `estimates`, `parameter_table`, `format_summary` and a two-run `format_comparison`.
fn render_all(r: &FitResult) -> String {
    // The release is pinned so the text survives a version bump; the fixture's
    // environment is already fixed (`minimal_fit_result`).
    let mut r = r.clone();
    r.ferx_version = "0.0.0-golden".into();
    let r = &r;
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("m-fit.yaml");
    write_estimates_yaml(r, path.to_str().unwrap()).unwrap();
    let yaml = std::fs::read_to_string(&path).unwrap();
    let json = serde_json::to_string_pretty(&r.to_json_value()["estimates"]).unwrap();
    let comparison = format_comparison(&[("a".to_string(), r), ("b".to_string(), r)]);
    [
        ("write_estimates_yaml", yaml),
        ("estimates json", json),
        ("parameter_table", parameter_table(r)),
        ("format_summary", format_summary(r)),
        ("format_comparison", comparison),
    ]
    .iter()
    .map(|(k, v)| format!("===== {k} =====\n{v}\n"))
    .collect()
}

/// #3241 T1: the text every renderer gives `rich_result()`, pinned byte for byte. Captured
/// on the code before the parameter-row model, so the golden's diff in each later commit
/// is exactly the cells that commit changed. `FERX_BLESS=1` rewrites the golden.
#[test]
fn every_renderer_of_rich_result_matches_the_golden() {
    let path = concat!(env!("CARGO_MANIFEST_DIR"), "/src/io/output_estimates_golden.txt");
    let got = render_all(&rich_result());
    if std::env::var_os("FERX_BLESS").is_some() {
        std::fs::write(path, &got).unwrap();
    }
    let want = std::fs::read_to_string(path).unwrap();
    assert!(got == want, "renderer output moved; diff against {path}:\n{got}");
}

#[test]
fn json_estimates_are_the_yaml_estimate_sections() {
    let r = rich_result();
    let n = assert_yaml_and_json_agree(&r);
    // Every section the fixture exists to reach: a regression dropping one from either
    // side must not pass on the strength of the others.
    let json = r.to_json_value();
    let est = &json["estimates"];
    for s in ["theta", "omega", "sigma", "block_sigma", "omega_iov", "mixture_overrides"] {
        assert!(est[s].is_object(), "`estimates.{s}` missing: {est}");
    }
    assert!(n >= 60, "only {n} fields compared");

    // The layout the issue asks for, spelled out: keyed by name, YAML field names.
    assert_eq!(est["theta"]["CL"]["estimate"], 1.5);
    assert_eq!(est["theta"]["CL"]["se"], 0.15);
    assert_eq!(est["theta"]["V"]["fixed"], true);
    assert_eq!(est["theta"]["V"]["se"], serde_json::Value::Null);
    assert_eq!(est["theta"]["KA"]["held"], "profiled_bound");
    assert_eq!(est["omega"]["eta_CL"]["variance"], 0.09);
    assert_eq!(est["omega"]["eta_V__eta_CL"]["covariance"], 0.03);
    assert_eq!(est["sigma"]["prop"]["estimate"], 0.12);
    assert_eq!(est["omega_iov"]["KAPPA_CL"]["weight"], "NARM");
    assert_eq!(est["mixture_overrides"]["add_MIX2"]["held"], "collapsed_at_guard");
}

#[test]
fn json_estimates_keep_the_precision_the_yaml_rounds_away() {
    // `TINY` = 1e-9 is `0.000000` in the YAML; the JSON is the reason to read it instead.
    let r = rich_result();
    let est = r.to_json_value()["estimates"].clone();
    assert_eq!(est["theta"]["TINY"]["estimate"], 1e-9);
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("m-fit.yaml");
    write_estimates_yaml(&r, path.to_str().unwrap()).unwrap();
    let yaml = yaml_estimate_fields(&std::fs::read_to_string(&path).unwrap(), true);
    let key = |f: &str| ("theta".to_string(), "TINY".to_string(), f.to_string());
    assert_eq!(yaml[&key("estimate")], "0.000000");
    // A non-finite estimate, and the NaN %RSE it gives, are `null` in the JSON — where the
    // YAML writes `NaN` — never a string.
    let mut r = rich_result();
    r.theta[0] = f64::NAN;
    assert_yaml_and_json_agree(&r);
    let est = r.to_json_value()["estimates"].clone();
    assert_eq!(est["theta"]["CL"]["estimate"], serde_json::Value::Null);
    assert_eq!(est["theta"]["CL"]["rse_pct"], serde_json::Value::Null);
}

#[test]
fn json_estimates_agree_with_the_yaml_on_the_minimal_and_empty_fits() {
    assert!(assert_yaml_and_json_agree(&crate::types::test_helpers::minimal_fit_result()) > 0);
    // No θ, no η, no σ: the three base sections are present and empty on both sides, the
    // optional ones absent on both.
    let r = crate::types::test_helpers::empty_fit_result();
    assert_yaml_and_json_agree(&r);
    let est = r.to_json_value()["estimates"].clone();
    let keys: Vec<_> = est.as_object().unwrap().keys().cloned().collect();
    assert_eq!(keys, ["omega", "sigma", "theta"]);
    // In the YAML too, as empty maps (`{}`) — not `null` — under `estimates:`.
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("m-fit.yaml");
    write_estimates_yaml(&r, path.to_str().unwrap()).unwrap();
    let text = std::fs::read_to_string(&path).unwrap();
    let block = &text[text.find("\nestimates:\n").unwrap()..];
    for s in ["theta", "omega"] {
        assert!(block.contains(&format!("\n  {s}: {{}}\n")), "{block}");
    }
    assert!(block.contains("\n  sigma: {}  # error model:"), "{block}");
}

#[test]
fn a_fit_json_with_estimates_still_reads_back() {
    // `estimates` is derived output: `from_json_str` ignores it, as it does `status`.
    let r = rich_result();
    let text = serde_json::to_string(&r.to_json_value()).unwrap();
    let back = FitResult::from_json_str(&text).unwrap();
    assert_eq!(back.theta_names, r.theta_names);
    assert_eq!(back.to_json_value()["estimates"], r.to_json_value()["estimates"]);
}

#[test]
fn an_unrenderable_block_sigma_gives_null_estimates_not_a_partial_table() {
    let mut r = rich_result();
    r.residual_correlations[0].sigma_i = 7;
    assert_eq!(r.to_json_value()["estimates"], serde_json::Value::Null);
}

/// The documented cross-format path must address the same parameter in both files, and
/// YAML 1.1 (R's `yaml::read_yaml`) reads a bare `YES` / `OFF` / `NULL` key as
/// `TRUE` / `FALSE` / null. So a name YAML would misread is quoted wherever it is written,
/// and every name is quoted under `estimates:`; the JSON has the plain strings.
#[test]
fn yaml_quotes_names_yaml_would_misread() {
    let mut r = rich_result();
    r.theta_names[0] = "YES".into(); // was CL
    r.eta_names[0] = "NULL".into(); // was eta_CL: also the Ω override's `base`
    r.eta_param_info[0].eta_name = "NULL".into();
    r.sigma_names[1] = "OFF".into(); // was add: also the σ override's `base`, `OFF__prop`
    assert_yaml_and_json_agree(&r);

    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("m-fit.yaml");
    write_estimates_yaml(&r, path.to_str().unwrap()).unwrap();
    let text = std::fs::read_to_string(&path).unwrap();
    let split = text.find("\nestimates:\n").unwrap();
    let (top, nested) = text.split_at(split);

    // Top level: only the misread names are quoted, so every other byte is as before.
    for name in ["YES", "NULL", "OFF"] {
        assert!(top.contains(&format!("\n  \"{name}\":\n")), "{name}:\n{top}");
        assert!(!top.contains(&format!("\n  {name}:\n")), "{name}:\n{top}");
    }
    assert!(top.contains("\n  KA:\n") && top.contains("\n  OFF__prop:\n"), "{top}");
    assert!(top.contains("    base: \"OFF\"\n"), "{top}");
    assert!(top.contains("    base: \"NULL\"\n"), "{top}");

    // Under `estimates:` every name is quoted, ordinary ones included.
    for name in ["YES", "NULL", "OFF", "KA", "OFF__prop", "add_MIX2"] {
        assert!(nested.contains(&format!("\n    \"{name}\":\n")), "{name}:\n{nested}");
    }
    assert!(nested.contains("      base: \"OFF\"\n"), "{nested}");
    // Fixed vocabulary is not a name and stays bare.
    assert!(nested.contains("      kind: sigma\n"), "{nested}");

    let est = r.to_json_value()["estimates"].clone();
    assert_eq!(est["theta"]["YES"]["estimate"], 1.5);
    assert_eq!(est["omega"]["NULL"]["variance"], 0.09);
    assert_eq!(est["mixture_overrides"]["add_MIX2"]["base"], "OFF");

    // The `[priors] from_fit` reader of the YAML gets the plain names back.
    let read = crate::io::fit_estimates::parse_estimates_yaml(&text).unwrap();
    for name in ["YES", "NULL", "OFF", "KA"] {
        assert!(read.iter().any(|e| e.name == name), "{name}: {read:?}");
    }
    assert!(!read.iter().any(|e| e.name.contains('"')), "{read:?}");
}

#[test]
fn yaml_name_quotes_exactly_the_implicit_scalars_unless_asked() {
    for misread in ["YES", "yes", "Y", "n", "No", "ON", "off", "TRUE", "False", "NULL", "~"] {
        assert_eq!(yaml_name(misread, false), yaml_quote(misread), "{misread}");
    }
    for plain in ["CL", "YESNO", "ON_RATE", "eta_NULL", "PLACEBO[L=2]", "ETA_V__ETA_CL"] {
        assert_eq!(yaml_name(plain, false), plain, "{plain}");
        assert_eq!(yaml_name(plain, true), yaml_quote(plain), "{plain}");
    }
}

/// #3006: a level name is a plain scalar in block context, but in a flow sequence its
/// `[`/`]` are structural, so it must be quoted there — and only there.
#[test]
fn yaml_flow_name_quotes_flow_indicators_that_block_context_allows() {
    for level in ["TEFF[TIME=0.5]", "P[STUDY=1,TIME=2]", "A{B}", "x:y"] {
        assert_eq!(yaml_flow_name(level), yaml_quote(level), "{level}");
    }
    // The block-context form of the same names stays bare (the #2911 contract)…
    assert_eq!(yaml_name("TEFF[TIME=0.5]", false), "TEFF[TIME=0.5]");
    assert_eq!(yaml_name("P[STUDY=1,TIME=2]", false), "P[STUDY=1,TIME=2]");
    // …and a plain identifier stays bare in both.
    for plain in ["CL", "log_chol_ETA_CL", "ETA_V__ETA_CL", "EPS_1"] {
        assert_eq!(yaml_flow_name(plain), plain, "{plain}");
        assert_eq!(yaml_name(plain, false), plain, "{plain}");
    }
    // Every reason block context quotes for carries over to flow context.
    for misread in ["YES", "null", "", "[A]", "-x", "#c", "a: b", "a #b", "t:", " lead"] {
        assert_eq!(yaml_name(misread, false), yaml_quote(misread), "{misread}");
        assert_eq!(yaml_flow_name(misread), yaml_quote(misread), "{misread}");
    }
    assert_eq!(yaml_flow_names(&["INT", "TEFF[TIME=0.5]"]), "[INT, \"TEFF[TIME=0.5]\"]");
    assert_eq!(yaml_flow_names::<&str>(&[]), "[]");
}

// ---- #3241: one parameter-row model ------------------------------------------------

use crate::types::estimates_json::{param_rows, SeState};

/// The fit YAML of `r` as text.
fn yaml_text(r: &FitResult) -> String {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("m-fit.yaml");
    write_estimates_yaml(r, path.to_str().unwrap()).unwrap();
    std::fs::read_to_string(&path).unwrap()
}

/// The top-level YAML fields of entry `entry` in `section`, `field → text`.
fn yaml_entry(
    r: &FitResult, section: &str, entry: &str,
) -> std::collections::BTreeMap<String, String> {
    yaml_estimate_fields(&yaml_text(r), false)
        .into_iter()
        .filter(|((s, e, _), _)| s == section && e == entry)
        .map(|((_, _, k), v)| (k, v))
        .collect()
}

/// The cells after the label of the `label` row of a `parameter_table`.
fn table_row(table: &str, label: &str) -> Vec<String> {
    let line = table
        .lines()
        .find(|l| {
            l.strip_prefix(label).is_some_and(|rest| {
                rest.starts_with(' ')
                    && rest.split_whitespace().next().is_some_and(|c| c.parse::<f64>().is_ok())
            })
        })
        .unwrap_or_else(|| panic!("no `{label}` row in:\n{table}"));
    line[label.len()..].split_whitespace().map(String::from).collect()
}

/// The `format_summary` θ row of `name`, as its whitespace-separated cells.
fn summary_theta_row(r: &FitResult, name: &str) -> Vec<String> {
    let s = format_summary(r);
    let line = s
        .lines()
        .find(|l| l.trim_start().starts_with(&format!("{name} ")))
        .unwrap_or_else(|| panic!("no `{name}` row in:\n{s}"));
    line.split_whitespace().map(String::from).collect()
}

/// The comparison table's cell for θ `name` in its first run.
fn comparison_theta_cell(r: &FitResult, name: &str) -> String {
    let t = format_comparison(&[("a".to_string(), r)]);
    let line = t
        .lines()
        .find(|l| l.starts_with(&format!("| {name} |")))
        .unwrap_or_else(|| panic!("no `{name}` row in:\n{t}"));
    line.split('|').nth(2).unwrap().trim().to_string()
}

/// T2: every parameter row, in `parameter_table` order; `block_sigma`'s ρ is not one.
#[test]
fn param_rows_lists_every_parameter_once_in_table_order() {
    let r = rich_result();
    let got: Vec<(ParameterKind, usize, Option<usize>, Option<usize>)> = param_rows(&r)
        .iter()
        .map(|row| (row.kind, row.i, row.j, row.over.map(|p| p.class)))
        .collect();
    use ParameterKind::*;
    let want = vec![
        (Theta, 0, None, None),
        (Theta, 1, None, None),
        (Theta, 2, None, None),
        (Theta, 3, None, None),
        (Omega, 0, None, None),
        (Omega, 1, None, None),
        (Omega, 1, Some(0), None),
        (Sigma, 0, None, None),
        (Sigma, 1, None, None),
        (Omega, 0, None, Some(2)),
        (Sigma, 1, None, Some(2)),
        (Kappa, 0, None, None),
        (Kappa, 1, None, None),
        (Kappa, 1, Some(0), None),
    ];
    assert_eq!(got, want);
    // One SE state per row, in its precedence: FIX `V`, held `KA`, free `CL`.
    let rows = param_rows(&r);
    assert_eq!(rows[1].se, SeState::Fixed);
    assert_eq!(rows[2].se, SeState::Held(HeldReason::ProfiledBound));
    assert_eq!(rows[0].se, SeState::Free(0.15));
}

/// The 20-coefficient `PLAC[k]` level block `theta_blocks:` compacts, after `rich_result`'s θ.
fn with_compacted_block(mut r: FitResult) -> FitResult {
    for k in 1..=20 {
        r.theta.push(0.1 * k as f64);
        r.theta_names.push(format!("PLAC[{k}]"));
        r.theta_fixed.push(false);
        r.se_theta.as_mut().unwrap().push(0.01);
    }
    r
}

/// T3 (M3): a NaN or infinite SE is no SE. Every renderer prints its "none" spelling —
/// never `NaN`/`inf` — and no %RSE.
#[test]
fn a_non_finite_se_renders_as_no_se_everywhere() {
    let mut r = with_compacted_block(rich_result());
    r.se_theta.as_mut().unwrap()[0] = f64::NAN; // CL
    r.se_omega.as_mut().unwrap()[0] = f64::NAN; // eta_CL
    r.se_sigma.as_mut().unwrap()[0] = f64::INFINITY; // prop
    r.se_theta.as_mut().unwrap()[4] = f64::NAN; // PLAC[1]

    let t = parameter_table(&r);
    assert_eq!(table_row(&t, "CL"), ["1.500000", "---", "---", "THETA"]);
    assert_eq!(table_row(&t, "eta_CL"), ["0.090000", "---", "---", "OMEGA", "var"]);
    assert_eq!(table_row(&t, "prop"), ["0.120000", "---", "---", "SIGMA", "SD"]);

    for (section, entry) in [("theta", "CL"), ("omega", "eta_CL"), ("sigma", "prop")] {
        let e = yaml_entry(&r, section, entry);
        assert_eq!(e["se"], "~", "{section}.{entry}: {e:?}");
    }
    assert_eq!(yaml_entry(&r, "theta", "CL")["rse_pct"], "~");
    let yaml = yaml_text(&r);
    assert!(yaml.contains("- { label: \"1\", estimate: 0.100000, se: ~, rse_pct: ~ }"), "{yaml}");
    assert!(!yaml.contains("NaN") && !yaml.contains(" inf"), "{yaml}");

    let est = r.to_json_value()["estimates"].clone();
    assert_eq!(est["theta"]["CL"]["se"], serde_json::Value::Null);
    assert_eq!(est["omega"]["eta_CL"]["se"], serde_json::Value::Null);
    assert_eq!(est["sigma"]["prop"]["se"], serde_json::Value::Null);
    assert_yaml_and_json_agree(&r);

    assert_eq!(comparison_theta_cell(&r, "CL"), "1.5000");
    assert_eq!(summary_theta_row(&r, "CL")[1..], ["1.500000", "N/A", "N/A"]);
}

/// T4 (M5): a free θ at zero with a finite SE has its SE but no %RSE: `~` in the YAML,
/// `---` in the console and the table, no `(…%)` in the comparison.
#[test]
fn an_estimate_at_zero_has_its_se_and_no_rse() {
    let mut r = rich_result();
    r.theta[3] = 0.0; // TINY, SE 0.25
    let e = yaml_entry(&r, "theta", "TINY");
    assert_eq!((e["se"].as_str(), e["rse_pct"].as_str()), ("0.250000", "~"));
    assert_eq!(summary_theta_row(&r, "TINY")[1..], ["0.000000", "0.250000", "---"]);
    assert_eq!(table_row(&parameter_table(&r), "TINY"), ["0.000000", "0.250000", "---", "THETA"]);
    assert_eq!(comparison_theta_cell(&r, "TINY"), "0.0000");
    assert!(!format_summary(&r).contains("NaN"), "{}", format_summary(&r));

    // A compacted level-block coefficient at zero, in the YAML's `theta_blocks:` list.
    let mut r = with_compacted_block(rich_result());
    r.theta[4] = 0.0; // PLAC[1], SE 0.01
    let yaml = yaml_text(&r);
    assert!(
        yaml.contains("- { label: \"1\", estimate: 0.000000, se: 0.010000, rse_pct: ~ }"),
        "{yaml}"
    );
}

/// The off-diagonal pairs `r`'s YAML, JSON and `parameter_table` list, each as `A__B`.
fn listed_offdiagonals(r: &FitResult) -> [Vec<String>; 3] {
    let yaml: Vec<String> = yaml_estimate_fields(&yaml_text(r), false)
        .into_keys()
        .filter(|(s, e, _)| (s == "omega" || s == "omega_iov") && e.contains("__"))
        .map(|(_, e, _)| e)
        .collect::<std::collections::BTreeSet<_>>()
        .into_iter()
        .collect();
    let est = r.to_json_value()["estimates"].clone();
    let mut json: Vec<String> = ["omega", "omega_iov"]
        .iter()
        .filter_map(|s| est[s].as_object())
        .flat_map(|o| o.keys().filter(|k| k.contains("__")).cloned().collect::<Vec<_>>())
        .collect();
    json.sort();
    let mut table: Vec<String> = parameter_table(r)
        .lines()
        .filter(|l| l.contains(" × "))
        .map(|l| {
            let (a, rest) = l.split_once(" × ").unwrap();
            format!("{a}__{}", rest.split_whitespace().next().unwrap())
        })
        .collect();
    table.sort();
    [yaml, json, table]
}

/// T5 (M1, M2): the fit YAML, the JSON and `parameter_table` list the same off-diagonals —
/// the estimated ones — including a block covariance at 0 or below `1e-15`; a mixed
/// layout's cross-block structural zero is in none of them.
#[test]
fn every_renderer_lists_the_same_estimated_offdiagonals() {
    // T1's fixture has no off-diagonal the old `|cov| > 1e-15` rule would drop, so a
    // mutation restoring it reddens this test and not the golden.
    let rich = rich_result();
    assert!(
        rich.omega[(1, 0)].abs() > 1e-15 && rich.omega_iov.as_ref().unwrap()[(1, 0)].abs() > 1e-15
    );

    let pair = |o: &str, k: &str| vec![o.to_string(), k.to_string()];
    let both = pair("KAPPA_V__KAPPA_CL", "eta_V__eta_CL");
    // A block covariance estimated at 0 with a positive SE.
    let mut zero_se = rich_result();
    zero_se.omega[(1, 0)] = 0.0;
    zero_se.omega[(0, 1)] = 0.0;
    zero_se.omega_init = zero_se.omega.clone();
    // …estimated at 0 from a non-zero initial value, SE 0.
    let mut zero_init = rich_result();
    zero_init.omega[(1, 0)] = 0.0;
    zero_init.omega[(0, 1)] = 0.0;
    zero_init.se_omega.as_mut().unwrap()[1] = 0.0;
    // …Ω and κ covariances at 1e-16.
    let mut tiny = rich_result();
    tiny.omega[(1, 0)] = 1e-16;
    tiny.omega[(0, 1)] = 1e-16;
    let iov = tiny.omega_iov.as_mut().unwrap();
    iov[(1, 0)] = 1e-16;
    iov[(0, 1)] = 1e-16;
    for (case, r) in [("zero, SE", zero_se), ("zero, init", zero_init), ("1e-16", tiny)] {
        let [yaml, json, table] = listed_offdiagonals(&r);
        assert_eq!(yaml, both, "{case}: YAML");
        assert_eq!(json, both, "{case}: JSON");
        assert_eq!(table, both, "{case}: table");
    }

    // Negative: `block_omega (eta_CL, eta_V)` + `omega eta_KA`; the cross-block (2,0) and
    // (2,1) are 0 in estimate, initial value and SE.
    let mut mixed = rich_result();
    mixed.eta_names.push("eta_KA".into());
    mixed.omega_fixed.push(false);
    mixed.omega_init_as_sd.push(false);
    mixed.omega = DMatrix::from_row_slice(3, 3, &[0.09, 0.03, 0.0, 0.03, 0.16, 0.0, 0.0, 0.0, 0.3]);
    mixed.omega_init = mixed.omega.clone();
    mixed.se_omega = Some(vec![0.01, 0.005, 0.0, 0.02, 0.0, 0.05]);
    let [yaml, json, table] = listed_offdiagonals(&mixed);
    assert_eq!(yaml, both, "mixed: YAML");
    assert_eq!(json, both, "mixed: JSON");
    assert_eq!(table, both, "mixed: table");
}

/// T6 (M4): a covariance inside a fixed block is fixed — `fixed: true`, `se: ~` — not an
/// estimate with SE `0.000000`; with one end free it keeps its SE and no `fixed` key.
#[test]
fn a_fixed_blocks_covariance_is_fixed_in_the_yaml() {
    let mut r = rich_result();
    r.omega_fixed = vec![true, true];
    r.se_omega = Some(vec![0.0, 0.0, 0.0]);
    let e = yaml_entry(&r, "omega", "eta_V__eta_CL");
    assert_eq!(e.get("fixed").map(String::as_str), Some("true"), "{e:?}");
    assert_eq!(e["se"], "~", "{e:?}");
    let est = r.to_json_value()["estimates"].clone();
    assert_eq!(est["omega"]["eta_V__eta_CL"]["se"], serde_json::Value::Null);
    assert_eq!(est["omega"]["eta_V__eta_CL"]["fixed"], true);
    assert_yaml_and_json_agree(&r);

    let mut one_end = rich_result();
    one_end.omega_fixed = vec![true, false];
    let e = yaml_entry(&one_end, "omega", "eta_V__eta_CL");
    assert_eq!(e["se"], "0.005000", "{e:?}");
    assert!(!e.contains_key("fixed"), "{e:?}");
}

/// T7 (M6): an override both FIX and held reads FIX, as a base parameter does: `---` and
/// `[FIX]`, `fixed: true` and no `held:`.
#[test]
fn a_fixed_override_reads_fixed_even_when_held() {
    let mut r = rich_result();
    r.mixture_override_params[1].fixed = true; // add_MIX2, also in `held_at_bound`
    assert_eq!(
        table_row(&parameter_table(&r), "add_MIX2 [FIX]"),
        ["0.700000", "---", "---", "SIGMA", "SD", "(class", "2)"]
    );
    let e = yaml_entry(&r, "mixture_overrides", "add_MIX2");
    assert_eq!(e.get("fixed").map(String::as_str), Some("true"), "{e:?}");
    assert!(!e.contains_key("held"), "{e:?}");
    assert_eq!(e["se"], "~");
}

/// T7b: an override's hold is its class's only — its free base σ keeps its SE.
#[test]
fn a_held_override_leaves_its_base_parameter_free() {
    let mut r = rich_result();
    r.sigma_fixed = vec![false, false];
    r.se_sigma = Some(vec![0.012, 0.03]);
    assert_eq!(
        table_row(&parameter_table(&r), "add"),
        ["0.500000", "0.030000", "6.0", "SIGMA", "SD"]
    );
    let e = yaml_entry(&r, "sigma", "add");
    assert_eq!(e["se"], "0.030000", "{e:?}");
    assert!(!e.contains_key("held"), "{e:?}");
    // …while the override itself is held.
    assert_eq!(yaml_entry(&r, "mixture_overrides", "add_MIX2")["held"], "collapsed_at_guard");
}

/// T8 (M7): the comparison table shows a %RSE only where the θ has one: not for a FIX or
/// held θ, whose SE slot is a placeholder `0`.
#[test]
fn the_comparison_shows_rse_only_for_an_estimated_theta() {
    let r = rich_result();
    assert_eq!(comparison_theta_cell(&r, "V"), "20.0000");
    assert_eq!(comparison_theta_cell(&r, "KA"), "0.7500");
    assert_eq!(comparison_theta_cell(&r, "CL"), "1.5000 (10.0%)");
}

/// #3241 T10: the natural-scale name of every packed coordinate of `rich_result()` —
/// θ, the block Ω's lower triangle, σ, the block κ's, the two overrides, the ρ — in
/// packed order, spelled as ferx-r's `cov_matrix` dimnames.
#[test]
fn natural_coordinate_names_spell_every_packed_coordinate() {
    let r = rich_result();
    let names = natural_coordinate_names(&r).expect("the layout is recorded");
    let want = [
        "CL",
        "V",
        "KA",
        "TINY", // θ
        "eta_CL",
        "eta_V ~ eta_CL",
        "eta_V", // block Ω, column-major lower triangle
        "prop",
        "add", // σ
        "KAPPA_CL",
        "KAPPA_V ~ KAPPA_CL",
        "KAPPA_V", // block κ
        "eta_CL (class 2)",
        "add (class 2)", // overrides
        "add ~ prop",    // block_sigma ρ
    ];
    assert_eq!(names, want);
    // One name per row of the covariance matrix such a fit carries: 4 θ + 3 Ω + 2 σ +
    // 3 κ + 2 overrides + 1 ρ, the count `packed_layout` reads a recorded layout to.
    assert_eq!(names.len(), 15);
    // The packed (Cholesky-scale) namer agrees on the count: no `param_N` padding at 15.
    assert!(!packed_param_names(&r, 15).iter().any(|n| n.starts_with("param_")));

    // Every fallback: no declared name anywhere.
    let mut anon = rich_result();
    for v in
        [&mut anon.theta_names, &mut anon.eta_names, &mut anon.sigma_names, &mut anon.kappa_names]
    {
        v.iter_mut().for_each(|n| n.clear());
    }
    let names = natural_coordinate_names(&anon).unwrap();
    let want = [
        "THETA1",
        "THETA2",
        "THETA3",
        "THETA4",
        "OMEGA(1,1)",
        "OMEGA(2,1)",
        "OMEGA(2,2)",
        "SIGMA(1)",
        "SIGMA(2)",
        "KAPPA1",
        "KAPPA(2,1)",
        "KAPPA2",
        "OMEGA(1,1) (class 2)",
        "SIGMA(2) (class 2)",
        "SIGMA(2) ~ SIGMA(1)",
    ];
    assert_eq!(names, want);
}

/// T10b: a layout the result does not record is not guessed from a size: `None`, as
/// `natural_scale_covariance` refuses to transform on a guess. A 1-dimensional Ω or κ has
/// one layout, so it needs no record.
#[test]
fn natural_coordinate_names_refuse_an_unrecorded_layout() {
    let mut r = rich_result();
    r.omega_is_diagonal = None;
    assert_eq!(natural_coordinate_names(&r), None);
    let mut r = rich_result();
    r.kappa_is_diagonal = None;
    assert_eq!(natural_coordinate_names(&r), None);
    // Override values without one descriptor each cannot be named.
    let mut r = rich_result();
    r.mixture_override_params.pop();
    assert_eq!(natural_coordinate_names(&r), None);

    let mut one = crate::types::test_helpers::minimal_fit_result();
    one.omega = nalgebra::DMatrix::from_element(1, 1, 0.1);
    one.eta_names.truncate(1);
    one.omega_is_diagonal = None;
    assert_eq!(natural_coordinate_names(&one).unwrap(), ["CL", "V", "KA", "eta_CL", "prop"]);
}
