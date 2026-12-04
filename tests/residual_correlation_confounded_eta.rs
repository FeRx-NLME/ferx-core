//! #2928: `correlation cs(RHO) by ID` next to an additive subject intercept is refused by
//! `fit()`, on the data of the issue's measurement (`tests/data/dw_sequential_algebraic/
//! rich.csv`: 24 subjects, 12 rows each). Before the refusal the line fitted with the same
//! objective as the model without it (focei, macOS arm64: −132.318001 both ways, ρ̂ =
//! 0.3027 from 0.3) while σ and ω² both moved, the signature of two parameters the data
//! cannot separate. `ar1 … by ID`, whose correlation decays with the lag, still fits.
//! No NONMEM column: NONMEM has no compound-symmetry residual line.

use ferx_core::api::read_population_for;
use ferx_core::parser::model_parser::parse_full_model;
use ferx_core::{fit, FitOptions};

const RICH: &str = "tests/data/dw_sequential_algebraic/rich.csv";

fn fit_line(kind: &str) -> Result<f64, ferx_core::EngineError> {
    let src = format!(
        "model seq\n[parameters]\n  theta TVE0(10.0, 0.1, 100.0)\n  theta TVSL(0.5, -10.0, 10.0)\n  \
         theta RHO(0.3, 0.0, 0.95)\n  omega ETA_E0 ~ 1.0\n  sigma ADD_ERR ~ 0.5 (sd)\n\
         [individual_parameters]\n  E0 = TVE0 + ETA_E0\n  SL = TVSL\n\
         [structural_model]\n  y = E0 + SL * TIME\n\
         [error_model]\n  DV ~ additive(ADD_ERR)\n  correlation {kind}(RHO) by ID\n\
         [fit_options]\n  method = focei\n  covariance = false\n"
    );
    let parsed = parse_full_model(&src).unwrap_or_else(|e| panic!("{e}\n{src}"));
    let (pop, _) = read_population_for(
        &parsed.model,
        &parsed.covariate_decls,
        RICH,
        None,
        None,
        None,
        &parsed.column_map,
    )
    .expect("data loads");
    let opts = FitOptions { outer_maxiter: 0, ..parsed.fit_options.clone() };
    fit(&parsed.model, &pop, &parsed.model.default_params, &opts).map(|r| r.ofv)
}

/// The issue's repro is refused, naming the random effect; the `ar1` twin evaluates.
/// Dies under: `residual_correlation_confounded_eta` dropped from the fatal checks, or the
/// parser leaving `additive_etas` empty for `E0 = TVE0 + ETA_E0`, `y = E0 + SL * TIME`.
#[test]
fn cs_by_id_next_to_an_additive_intercept_is_refused() {
    let err = fit_line("cs").expect_err("cs by ID must be refused");
    assert_eq!(err.code(), Some("E_RESIDUAL_CORRELATION_CONFOUNDED_ETA"), "{err}");
    assert!(err.to_string().contains("the variance of ETA_E0"), "{err}");
    let ofv = fit_line("ar1").unwrap_or_else(|e| panic!("ar1 by ID must fit: {e}"));
    assert!(ofv.is_finite(), "{ofv}");
}
