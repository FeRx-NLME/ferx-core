//! #3236: an additive ETA's OMEGA row shows `CV% = SD/θ·100` only for a θ
//! declared non-negative. Parser → `fit()` → printout, so the declared bounds
//! must reach `FitResult::theta_lower` and the row text.
//!
//! A twin pair differing only in the θ's lower bound: `TVCL(0.2, 0.01, 10)` is a
//! positive quantity and keeps its CV%; `TVKA(1.5, -50, 50)` may go negative, so
//! it is a location and prints the SD alone, though its value is positive (the
//! case the cheaper "θ > 0" rule gets wrong). Eval-only (`outer_maxiter = 0`),
//! so θ stays at its initial value.
//!
//! No NONMEM anchor: display text, which NONMEM has no spelling of. The oracle
//! is the closed form `CV% = √ω / θ · 100`.

use std::path::Path;

use ferx_core::io::output::{format_omega_rows_from, OmegaRowsInput, OmegaRowsOptions};
use ferx_core::parser::model_parser::parse_full_model;
use ferx_core::types::FitOptions;
use ferx_core::{fit, read_nonmem_csv};

const SRC: &str = r"
[parameters]
  theta TVCL(0.2, 0.01, 10.0)
  theta TVV(10.0, 0.1, 500.0)
  theta TVKA(1.5, -50.0, 50.0)

  omega ETA_CL ~ 0.0004
  omega ETA_V  ~ 0.04
  omega ETA_KA ~ 0.09

  sigma PROP_ERR ~ 0.02 (sd)

[individual_parameters]
  CL = TVCL + ETA_CL
  V  = TVV * exp(ETA_V)
  KA = TVKA + ETA_KA

[structural_model]
  pk one_cpt_oral(cl=CL, v=V, ka=KA)

[error_model]
  DV ~ proportional(PROP_ERR)

[fit_options]
  method = foce
";

#[test]
fn additive_cv_only_for_a_theta_declared_non_negative() {
    let parsed = parse_full_model(SRC).expect("model must parse");
    let population = read_nonmem_csv(Path::new("data/warfarin.csv"), None, None)
        .expect("warfarin data must load");
    let opts = FitOptions { outer_maxiter: 0, run_covariance_step: false, ..parsed.fit_options };
    let r = fit(&parsed.model, &population, &parsed.model.default_params, &opts)
        .expect("eval-only fit must succeed");
    // A real evaluation, not the 1e20-scale penalty of a repelled subject.
    assert!(r.ofv.is_finite() && r.ofv.abs() < 1e6, "OFV = {}", r.ofv);
    assert_eq!(r.theta_lower, parsed.model.default_params.theta_lower);
    assert_eq!(r.theta_lower, vec![0.01, 0.1, -50.0]);

    let opts = OmegaRowsOptions { typical_value_spread: true, ..Default::default() };
    let text = format_omega_rows_from(&OmegaRowsInput::from_result(&r), opts);
    let row = |eta: &str| {
        text.lines()
            .find(|l| l.trim_start().starts_with(eta))
            .unwrap_or_else(|| panic!("no {eta} row in:\n{text}"))
            .to_string()
    };
    // SD = √0.0004 = 0.02 at TVCL = 0.2: CV% = 10.0.
    let cl = row("ETA_CL");
    assert!(cl.contains("(SD = 0.0200, CV% = 10.0 at TVCL = 0.2000)"), "{cl}");
    // SD = √0.09 = 0.3 at TVKA = 1.5 would be CV% = 20.0 under "θ > 0".
    let ka = row("ETA_KA");
    assert!(ka.contains("(SD = 0.3000)"), "{ka}");
    assert!(!ka.contains("CV%"), "{ka}");
}
