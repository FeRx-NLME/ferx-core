// SPDX-License-Identifier: LGPL-3.0-or-later
//! Tier-2: `ferx_core::bic` against Pharmpy's `calculate_bic` (#1177), the BIC
//! conventions `iivsearch` and `modelsearch` rank on. Lives here rather than in
//! ferx-core because it anchors to Pharmpy (#3483).
//!
//! The oracle is the `calculate_bic` documentation example on Pharmpy's `pheno`
//! fit: 59 subjects, 155 observations, three θ (all reaching an η-bearing
//! parameter: `TVCL = THETA(1)*WGT`, `TVV = THETA(2)*WGT*(1+THETA(3))`), two
//! diagonal Ω, one σ, OFV 586.27605628188053 from its `.ext`. The four values
//! are that example's outputs.

use ferx_core::{bic, fit, prepare_run, BicInputs, BicType, FitResult};

/// `FitResult` has no constructor, so the carrier is one `outer_maxiter = 0`
/// evaluation of the warfarin example with the pheno fit's tally written over
/// it; `bic()` reads nothing else.
fn pheno_like() -> FitResult {
    let prepared = prepare_run("../../examples/warfarin.ferx", Some("../../data/warfarin.csv"))
        .expect("warfarin model + data load");
    let mut options = prepared.parsed.fit_options.clone().quiet();
    options.outer_maxiter = 0;
    options.run_covariance_step = false;
    options.threads = Some(1);
    options.checkpoint = false;
    let mut r = fit(&prepared.parsed.model, &prepared.population, &prepared.init_params, &options)
        .expect("warfarin evaluation");
    r.ofv = 586.27605628188053;
    r.ofv_data = r.ofv;
    r.ofv_prior = 0.0;
    r.bic = Some(0.0); // `bic()` only needs a likelihood to exist
    r.n_subjects = 59;
    r.n_obs = 155;
    r.n_parameters = 6;
    r.bic_inputs = BicInputs {
        n_obs: 155,
        theta_random: 3,
        theta_fixed: 0,
        omega: 2,
        kappa: 0,
        sigma: 1,
        sigma_random: false,
    };
    r
}

#[test]
fn bic_variants_match_pharmpy_calculate_bic_on_pheno() {
    let r = pheno_like();
    let pharmpy = [
        (BicType::Mixed, 611.7071686216575),
        (BicType::Fixed, 616.5366069867251),
        (BicType::Random, 610.741280948644),
        (BicType::Iiv, 594.4311311730211),
    ];
    // All four sit a constant 3.3e-9 above `OFV + penalty` on the `.ext` OFV —
    // Pharmpy reads its OFV from a differently-rounded source — so the
    // penalties are anchored through the *differences* between variants,
    // which cancel that offset, and the absolute values to 1e-8.
    for (kind, want) in pharmpy {
        let got = bic(&r, kind);
        assert!((got - want).abs() < 1e-8, "{kind:?}: {got} vs {want}");
    }
    let offset = bic(&r, BicType::Fixed) - 616.5366069867251;
    for (kind, want) in pharmpy {
        let got = bic(&r, kind) - offset;
        assert!((got - want).abs() < 1e-12, "{kind:?}: {got} vs {want}");
    }
}
