//! #3236: under log-transform-both-sides a σ that is an SD on the log scale
//! (`log(DV) ~ additive(S)`, the PROP of `log(DV) ~ combined(PROP, ADD)`)
//! prints the exact log-normal `CV% = √(exp(σ²) − 1)·100`, not `σ·100` or
//! nothing. The ADD of `log_combined` is in natural `DV` units and gets no CV%.
//! Parser → `fit()` → summary, so the flags must reach `FitResult` from the
//! model's error spec.
//!
//! Twins differing only in the `[error_model]` line. Eval-only (`outer_maxiter =
//! 0`), so σ stays at its initial value. No NONMEM anchor: NONMEM prints no CV%
//! for a σ; the oracle is the closed form above.

use std::path::Path;

use ferx_core::io::output::{format_sigma_row, format_summary, SigmaRow, SigmaRowsOptions};
use ferx_core::parser::model_parser::parse_full_model;
use ferx_core::types::{FitOptions, FitResult};
use ferx_core::{fit, read_nonmem_csv};

fn eval_only(error_model: &str, sigmas: &str) -> FitResult {
    let src = format!(
        "
[parameters]
  theta TVCL(0.2, 0.001, 10.0)
  theta TVV(10.0, 0.1, 500.0)
  theta TVKA(1.5, 0.01, 50.0)
  omega ETA_CL ~ 0.09
  omega ETA_V  ~ 0.04
{sigmas}
[individual_parameters]
  CL = TVCL * exp(ETA_CL)
  V  = TVV  * exp(ETA_V)
  KA = TVKA

[structural_model]
  pk one_cpt_oral(cl=CL, v=V, ka=KA)

[error_model]
  {error_model}

[fit_options]
  method = foce
"
    );
    let parsed = parse_full_model(&src).expect("model must parse");
    let population = read_nonmem_csv(Path::new("data/warfarin.csv"), None, None)
        .expect("warfarin data must load");
    let opts = FitOptions { outer_maxiter: 0, run_covariance_step: false, ..parsed.fit_options };
    let r = fit(&parsed.model, &population, &parsed.model.default_params, &opts)
        .expect("eval-only fit must succeed");
    assert!(r.ofv.is_finite() && r.ofv.abs() < 1e6, "OFV = {}", r.ofv);
    r
}

fn sigma_row(r: &FitResult, name: &str) -> String {
    let text = format_summary(r);
    text.lines()
        .find(|l| l.trim_start().split_whitespace().next() == Some(name))
        .unwrap_or_else(|| panic!("no {name} row in:\n{text}"))
        .to_string()
}

#[test]
fn log_scale_sigma_prints_the_exact_log_normal_cv() {
    // σ = √0.25 = 0.5: √(e^0.25 − 1) = 0.5329 (σ·100 would say 50.0).
    let ltbs = eval_only("log(DV) ~ additive(S)", "  sigma S ~ 0.25\n");
    assert_eq!(ltbs.sigma_log_scale, vec![true]);
    let row = sigma_row(&ltbs, "S");
    assert!(row.contains("= 0.500000  (CV% = 53.3)  SE ="), "{row}");

    // The `(sd)` twin: the same σ declared as an SD prints the same console row;
    // only the R-layout `[initial specified as SD]` note tells them apart.
    let sd = eval_only("log(DV) ~ additive(S)", "  sigma S ~ 0.5 (sd)\n");
    assert_eq!((sd.sigma.clone(), sd.sigma_log_scale.clone()), (vec![0.5], vec![true]));
    assert_eq!(
        (ltbs.sigma_init_as_sd.clone(), sd.sigma_init_as_sd.clone()),
        (vec![false], vec![true])
    );
    assert_eq!(sigma_row(&sd, "S"), sigma_row(&ltbs, "S"));
    let r_row = |r: &FitResult| {
        let row = SigmaRow {
            name: "S",
            value: r.sigma[0],
            sigma_type: r.sigma_types.first().copied(),
            log_scale: r.sigma_log_scale[0],
            magnitude: r.sigma_magnitude[0],
            fixed: false,
            se: None,
            init_as_sd: r.sigma_init_as_sd[0],
        };
        let opts = SigmaRowsOptions {
            type_tag: true,
            variance: true,
            additive_sd: true,
            init_as_sd: true,
            name_width: 16,
        };
        format_sigma_row(&row, opts)
    };
    let body = "  S                [additive]     = 0.500000  \
                (SD = 0.5000, var = 0.250000, CV% = 53.3)  SE = N/A";
    assert_eq!(r_row(&ltbs), format!("{body}\n"));
    assert_eq!(r_row(&sd), format!("{body}  [initial specified as SD]\n"));

    // The natural-scale twin: an additive σ in DV units, no CV%.
    let natural = eval_only("DV ~ additive(S)", "  sigma S ~ 0.25\n");
    assert_eq!(natural.sigma_log_scale, vec![false]);
    let row = sigma_row(&natural, "S");
    assert!(row.contains("= 0.500000  SE =") && !row.contains("CV%"), "{row}");

    // log_combined: PROP √0.09 = 0.3 → √(e^0.09 − 1) = 0.3069 (was 30.0); ADD none.
    let combined =
        eval_only("log(DV) ~ combined(PROP, ADD)", "  sigma PROP ~ 0.09\n  sigma ADD ~ 0.01\n");
    assert_eq!(combined.sigma_log_scale, vec![true, false]);
    let prop = sigma_row(&combined, "PROP");
    assert!(prop.contains("= 0.300000  (CV% = 30.7)  SE ="), "{prop}");
    let add = sigma_row(&combined, "ADD");
    assert!(add.contains("= 0.100000  SE =") && !add.contains("CV%"), "{add}");
}

/// #3251: a σ scaled per observation — `weight =`, a magnitude expression, a
/// `power(...)` exponent — has SD `σ·m_i`, so
/// σ alone gives the CV only where `m_i = 1`, which the data may never reach. It
/// prints no CV%, in the console row, the wrapper's row and the YAML. Each twin
/// differs from a bare-σ line that does print one, and `combined` straddles the
/// gate: its unscaled PROP keeps `σ·100` while the scaled ADD would get none anyway.
///
/// Mutations: drop the `magnitude` arm of `sigma_cv_pct` (every row regains its
/// CV%); drop the exponent leg of `scales_slot` (`power`'s flag reads `false`; the
/// `CMT=N:` leg is pinned in `cmt_line_magnitude_follows_the_rows_endpoint`); flag
/// every slot of an active magnitude (`combined`'s PROP loses its CV%).
#[test]
fn a_sigma_scaled_per_observation_prints_no_cv() {
    const LATE: &str = "(if (TIME > 24.0) 2.0 else 1.0)";
    let cases = [
        ("log(DV) ~ additive(S) weight = 1.0 + TIME / 100.0".to_string(), ""),
        (format!("log(DV) ~ additive(S * {LATE})"), ""),
        (format!("DV ~ proportional(S * {LATE})"), ""),
        ("DV ~ power(S, RUV_POW)".to_string(), "  theta RUV_POW(1.0, 0.1, 3.0)\n"),
    ];
    for (line, extra) in &cases {
        let r = eval_only(line, &format!("  sigma S ~ 0.09\n{extra}"));
        assert_eq!(r.sigma_magnitude, vec![true], "{line}");
        let row = sigma_row(&r, "S");
        assert!(row.contains("= 0.300000  SE =") && !row.contains("CV%"), "{line}: {row}");
        let wrapper = SigmaRow {
            name: "S",
            value: r.sigma[0],
            sigma_type: r.sigma_types.first().copied(),
            log_scale: r.sigma_log_scale[0],
            magnitude: r.sigma_magnitude[0],
            fixed: false,
            se: None,
            init_as_sd: false,
        };
        let wrapper = format_sigma_row(&wrapper, SigmaRowsOptions::default());
        assert!(!wrapper.contains("CV%"), "{line}: {wrapper}");
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("fit.yaml");
        ferx_core::io::output::write_estimates_yaml(&r, path.to_str().unwrap()).unwrap();
        let yaml = std::fs::read_to_string(&path).unwrap();
        let sigma = yaml.split("\nsigma:").nth(1).and_then(|t| t.split("\n\n").next());
        let sigma = sigma.unwrap_or_else(|| panic!("{line}: no sigma section in\n{yaml}"));
        assert!(sigma.contains("estimate: 0.3") && !sigma.contains("cv_pct"), "{line}:\n{sigma}");
    }
    // The bare twins print the CV% the scaled lines withhold.
    for line in ["log(DV) ~ additive(S)", "DV ~ proportional(S)"] {
        let r = eval_only(line, "  sigma S ~ 0.09\n");
        assert_eq!(r.sigma_magnitude, vec![false], "{line}");
        assert!(sigma_row(&r, "S").contains("(CV% = "), "{line}");
    }
    let combined =
        eval_only(&format!("DV ~ combined(P, A * {LATE})"), "  sigma P ~ 0.09\n  sigma A ~ 0.01\n");
    assert_eq!(combined.sigma_magnitude, vec![false, true]);
    assert!(sigma_row(&combined, "P").contains("= 0.300000  (CV% = 30.0)  SE ="));
}
