//! Validation of a `correlation cs|ar1|car1(RHO) by COL` line (#1081): the phase-1
//! scope (`E_RESIDUAL_CORRELATION_SCOPE`), the data-dependent range of ρ
//! (`E_RESIDUAL_CORRELATION_RANGE`), tied times under `ar1` / `car1`
//! (`E_RESIDUAL_CORRELATION_TIES`) and a line that couples nothing
//! (`W_RESIDUAL_CORRELATION_INERT`). Every sentence of every message is asserted, and
//! every gate from both sides in one test.

use super::{check_model_data, check_model_data_warnings, check_model_options};
use crate::diagnostics::Diagnostic;
use crate::parser::model_parser::parse_full_model;
use crate::types::{CompiledModel, FitOptions, Population, Subject};
use std::collections::HashMap;

/// A one-compartment IV model with a combined error and a `correlation` line.
/// `rho` is the whole θ declaration tail, e.g. `(0.3, -0.4, 0.95)` or `(0.5) FIX`.
fn src(kind: &str, rho: &str, extra_params: &str, extra_fit: &str) -> String {
    format!(
        "[parameters]\n  theta TVCL(1.0, 0.01, 10.0)\n  theta TVV(10.0, 0.1, 100.0)\n  \
         theta RHO{rho}\n  omega ETA_CL ~ 0.09\n{extra_params}  sigma PROP_ERR ~ 0.2 (sd)\n  \
         sigma ADD_ERR ~ 1.0 (sd)\n[individual_parameters]\n  CL = TVCL * exp(ETA_CL)\n  \
         V  = TVV\n[structural_model]\n  pk one_cpt_iv(cl=CL, v=V)\n[error_model]\n  \
         DV ~ combined(PROP_ERR, ADD_ERR)\n  correlation {kind}(RHO) by ARM\n[fit_options]\n  \
         method = focei\n{extra_fit}"
    )
}

fn model(kind: &str, rho: &str) -> CompiledModel {
    parse_full_model(&src(kind, rho, "", "")).expect("parse").model
}

/// One subject per `arms` entry; each row is `(ARM, TIME)`.
fn population(subjects: &[&[(f64, f64)]]) -> Population {
    let subjects = subjects
        .iter()
        .enumerate()
        .map(|(i, rows)| Subject {
            id: format!("S{}", i + 1),
            obs_times: rows.iter().map(|r| r.1).collect(),
            observations: vec![1.0; rows.len()],
            obs_cmts: vec![1; rows.len()],
            cens: vec![0; rows.len()],
            covariates: HashMap::from([("ARM".to_string(), rows[0].0)]),
            obs_covariates: rows
                .iter()
                .map(|r| HashMap::from([("ARM".to_string(), r.0)]))
                .collect(),
            ..Default::default()
        })
        .collect();
    Population {
        subjects,
        covariate_names: vec!["ARM".into()],
        dv_column: "DV".into(),
        input_columns: vec![],
        exclusions: None,
        warnings: vec![],
    }
}

fn with_code<'a>(diags: &'a [Diagnostic], code: &str) -> Vec<&'a Diagnostic> {
    diags.iter().filter(|d| d.code == code).collect()
}

fn one<'a>(diags: &'a [Diagnostic], code: &str) -> &'a str {
    let hits = with_code(diags, code);
    assert_eq!(hits.len(), 1, "{code}: {diags:#?}");
    &hits[0].message
}

// ── scope ───────────────────────────────────────────────────────────────────

fn scope_for(model_src: &str, opts: &FitOptions) -> Vec<Diagnostic> {
    let parsed = parse_full_model(model_src).expect("parse");
    check_model_options(&parsed.model, opts)
}

fn focei() -> FitOptions {
    FitOptions { method: crate::types::EstimationMethod::FoceI, ..FitOptions::default() }
}

fn foce() -> FitOptions {
    FitOptions { method: crate::types::EstimationMethod::Foce, ..FitOptions::default() }
}

/// The method gate, both sides: `foce`, `focei` and `saem` pass, `imp` (and a chain that
/// reaches it) is refused, naming the method and the supported set.
#[test]
fn scope_names_an_unsupported_method_and_the_supported_set() {
    let s = src("cs", "(0.3, -0.4, 0.95)", "", "");
    use crate::types::EstimationMethod::{Foce, FoceI, Imp, Saem};
    for m in [Foce, FoceI, Saem] {
        let opts = FitOptions { method: m, ..FitOptions::default() };
        assert!(with_code(&scope_for(&s, &opts), "E_RESIDUAL_CORRELATION_SCOPE").is_empty());
    }
    let imp = FitOptions { method: Imp, ..FitOptions::default() };
    let d = scope_for(&s, &imp);
    let msg = one(&d, "E_RESIDUAL_CORRELATION_SCOPE");
    assert!(
        msg.contains("`correlation cs(RHO) by ARM` is not supported with method = imp."),
        "{msg}"
    );
    assert!(msg.contains("fitted by method = focei, laplace, foce and saem only."), "{msg}");
    // The block_sigma refusal must not speak for a `correlation` line.
    assert!(d.iter().all(|x| !x.code.starts_with("E_BLOCK_SIGMA")), "{d:#?}");
    // A chain that ends in a supported method but passes through imp is refused too.
    let chain = FitOptions { methods: vec![Imp, FoceI], ..FitOptions::default() };
    assert!(one(&scope_for(&s, &chain), "E_RESIDUAL_CORRELATION_SCOPE").contains("imp"));
}

/// SAEM's M-step score has `ρ`'s derivative: the dense data term's, against differences.
#[test]
fn saem_mstep_score_moves_rho() {
    use crate::estimation::fixed_eta_gradient::obs_nll_subject_grad;
    let m = model("ar1", "(0.3, -0.4, 0.95)");
    let mut s = population(&[&[(1.0, 1.0), (1.0, 2.0), (1.0, 4.0), (2.0, 6.0), (2.0, 8.0)]])
        .subjects
        .remove(0);
    s.doses = vec![crate::types::DoseEvent::new(0.0, 100.0, 1, 0.0, false, 0.0)];
    s.observations = vec![9.0, 7.5, 7.0, 4.5, 4.6];
    s.obs_rgroup = vec![1, 1, 1, 2, 2];
    let p = &m.default_params;
    let (theta, sigma, eta) = (&p.theta, &p.sigma.values, [0.1]);
    let (n_theta, n_sigma) = (theta.len(), sigma.len());
    let mut scratch = crate::pk::EventPkParams::default();
    let logs = vec![false; n_theta];
    let (lower, upper) = (vec![-1e9; n_theta + n_sigma], vec![1e9; n_theta + n_sigma]);
    let mut score = |theta: &[f64]| {
        obs_nll_subject_grad(
            &m,
            &s,
            theta,
            sigma,
            &eta,
            &logs,
            &lower,
            &upper,
            n_theta,
            n_sigma,
            &mut scratch,
        )
    };
    let rho = m.residual_serial.as_ref().expect("a correlation line").rho_theta;
    let (value, grad) = score(theta);
    let h = 1e-6;
    let at = |d: f64| {
        let mut t = theta.clone();
        t[rho] += d;
        t
    };
    let fd = (score(&at(h)).0 - score(&at(-h)).0) / (2.0 * h);
    assert!(value.is_finite() && fd.is_finite() && fd.abs() > 1e-3, "{value} {fd}");
    assert!((grad[rho] - fd).abs() < 1e-5 * (1.0 + fd.abs()), "{} vs {fd}", grad[rho]);
}

/// The quadrature and Laplace take the dense `R`.
#[test]
fn scope_accepts_quadrature() {
    let s = src("ar1", "(0.3, -0.4, 0.95)", "", "");
    let laplace = FitOptions { method: crate::types::EstimationMethod::Laplace, ..focei() };
    for o in [FitOptions { n_agq: 3, ..focei() }, laplace] {
        assert!(with_code(&scope_for(&s, &o), "E_RESIDUAL_CORRELATION_SCOPE").is_empty());
    }
}

/// κ is in scope since #1082 PR5: the IOV objective takes the dense `R`, so the scope
/// check names nothing for it. Whether `cs` is confounded with a κ is a data check
/// (`E_RESIDUAL_CORRELATION_CONFOUNDED_KAPPA`, `nested_correlation_tests.rs`), not a scope.
#[test]
fn scope_accepts_kappa() {
    for kind in ["cs", "ar1", "car1"] {
        let s = src(kind, "(0.3, 0.0, 0.95)", "  kappa K_CL ~ 0.04\n", "  iov_column = OCC\n")
            .replace("CL = TVCL * exp(ETA_CL)", "CL = TVCL * exp(ETA_CL + K_CL)");
        assert!(
            with_code(&scope_for(&s, &focei()), "E_RESIDUAL_CORRELATION_SCOPE").is_empty(),
            "{kind}"
        );
    }
}

/// M3 censoring and an SDE model are refused under FOCE under method = foce only.
#[test]
fn scope_refuses_m3_and_sde() {
    let m3 = src("cs", "(0.3, -0.4, 0.95)", "", "  bloq_method = m3\n");
    let d = scope_for(&m3, &focei());
    assert!(with_code(&d, "E_RESIDUAL_CORRELATION_SCOPE").is_empty());
    assert!(one(&scope_for(&m3, &foce()), "E_RESIDUAL_CORRELATION_SCOPE")
        .contains("is not supported with bloq_method = m3 under method = foce"));
    // `block_sigma` refuses M3 too (`E_BLOCK_SIGMA_M3_UNSUPPORTED`); that refusal is
    // about a different object and must not be reported for a `correlation` line.
    assert!(d.iter().all(|x| !x.code.starts_with("E_BLOCK_SIGMA")), "{d:#?}");
    let sde = src("cs", "(0.3, -0.4, 0.95)", "", "")
        .replace("pk one_cpt_iv(cl=CL, v=V)", "ode(obs_cmt=central, states=[central])")
        .replace(
            "[error_model]",
            "[odes]\n  d/dt(central) = -(CL / V) * central\n[diffusion]\n  central ~ 0.01\n[error_model]",
        );
    assert!(with_code(&scope_for(&sde, &focei()), "E_RESIDUAL_CORRELATION_SCOPE").is_empty());
    assert!(one(&scope_for(&sde, &foce()), "E_RESIDUAL_CORRELATION_SCOPE")
        .contains("an SDE ([diffusion]) model under method = foce"));
}

// ── range ───────────────────────────────────────────────────────────────────

/// Compound symmetry over the largest block: three rows ⇒ ρ > −1/2. A lower bound
/// at −0.6 is refused with the block, its size and the interval; one at −0.4 is
/// accepted — the same data, one number apart.
#[test]
fn cs_range_names_the_largest_block_and_its_interval() {
    let pop = population(&[
        &[(1.0, 0.0), (1.0, 1.0), (2.0, 2.0)],
        &[(7.0, 0.0), (7.0, 1.0), (7.0, 2.0), (3.0, 4.0)],
    ]);
    let refused = check_model_data(&model("cs", "(0.3, -0.6, 0.95)"), &pop);
    let msg = one(&refused, "E_RESIDUAL_CORRELATION_RANGE");
    assert!(
        msg.contains("`correlation cs(RHO) by ARM`: the lower bound of theta RHO is -0.6"),
        "{msg}"
    );
    assert!(msg.contains("but subject S2 has 3 rows in the block ARM=7"), "{msg}");
    assert!(
        msg.contains(
            "compound symmetry over 3 rows is a valid covariance only for ρ in (−1/(3−1), 1) = \
             (-0.5000, 1)"
        ),
        "{msg}"
    );
    assert!(msg.contains("Keep ρ above -0.5000."), "{msg}");
    // The floor itself is not admissible: at ρ = −1/2 the 3-row block's `C` is singular.
    let at_floor = check_model_data(&model("cs", "(0.3, -0.5, 0.95)"), &pop);
    assert!(one(&at_floor, "E_RESIDUAL_CORRELATION_RANGE").contains("is -0.5, but"));
    let accepted = check_model_data(&model("cs", "(0.3, -0.4, 0.95)"), &pop);
    assert!(with_code(&accepted, "E_RESIDUAL_CORRELATION_RANGE").is_empty(), "{accepted:#?}");
    // The CS floor is a CS rule: `ar1` at −0.6 is a valid correlation.
    let ar1 = check_model_data(&model("ar1", "(0.3, -0.6, 0.95)"), &pop);
    assert!(with_code(&ar1, "E_RESIDUAL_CORRELATION_RANGE").is_empty(), "{ar1:#?}");
}

/// A `FIX`ed ρ is checked at its value, and says so.
#[test]
fn cs_range_checks_a_fixed_value() {
    let pop = population(&[&[(1.0, 0.0), (1.0, 1.0), (1.0, 2.0)]]);
    let msg =
        one(&check_model_data(&model("cs", "(-0.6) FIX"), &pop), "E_RESIDUAL_CORRELATION_RANGE")
            .to_string();
    assert!(msg.contains("theta RHO is fixed at -0.6, but subject S1"), "{msg}");
    let msg =
        one(&check_model_data(&model("ar1", "(1.0) FIX"), &pop), "E_RESIDUAL_CORRELATION_RANGE")
            .to_string();
    assert!(
        msg.contains(
            "`correlation ar1(RHO) by ARM`: theta RHO is fixed at 1; a correlation must lie \
             strictly between −1 and 1."
        ),
        "{msg}"
    );
}

/// The rail binds a free ρ only: an upper bound of 0.999 is refused free and
/// accepted `FIX`ed at the same number; a lower bound of −0.999 under `ar1` the same.
#[test]
fn the_rail_binds_a_free_rho_and_fix_lifts_it() {
    let pop = population(&[&[(1.0, 0.0), (1.0, 1.0)]]);
    let msg = one(
        &check_model_data(&model("cs", "(0.3, -0.4, 0.999)"), &pop),
        "E_RESIDUAL_CORRELATION_RANGE",
    )
    .to_string();
    assert!(
        msg.contains("`correlation cs(RHO) by ARM`: the upper bound of theta RHO is 0.999."),
        "{msg}"
    );
    assert!(
        msg.contains(
            "A free correlation is kept within ±0.995, because as |ρ| approaches 1 the rows of a \
             block become collinear and R numerically singular."
        ),
        "{msg}"
    );
    assert!(
        msg.contains("Bound theta RHO within ±0.995, or FIX it to hold a value closer to ±1."),
        "{msg}"
    );
    let fixed = check_model_data(&model("cs", "(0.999) FIX"), &pop);
    assert!(with_code(&fixed, "E_RESIDUAL_CORRELATION_RANGE").is_empty(), "{fixed:#?}");
    let lower = check_model_data(&model("ar1", "(0.3, -0.999, 0.9)"), &pop);
    assert!(one(&lower, "E_RESIDUAL_CORRELATION_RANGE")
        .contains("the lower bound of theta RHO is -0.999."));
    // An unbounded θ keeps the default upper bound, which the rail refuses.
    let unbounded = check_model_data(&model("ar1", "(0.3)"), &pop);
    assert!(one(&unbounded, "E_RESIDUAL_CORRELATION_RANGE").contains("the upper bound"));
}

// ── ties ────────────────────────────────────────────────────────────────────

/// `ar1` and two rows of one block at one time: refused with the subject, the time
/// and the block. Both sides: the same tie split across two blocks, and the same tie
/// under `cs`, are accepted.
#[test]
fn ar1_refuses_tied_times_within_a_block() {
    let tied = population(&[&[(1.0, 0.0), (1.0, 2.0), (1.0, 2.0)]]);
    let msg = one(
        &check_model_data(&model("ar1", "(0.3, -0.4, 0.95)"), &tied),
        "E_RESIDUAL_CORRELATION_TIES",
    )
    .to_string();
    assert!(
        msg.contains(
            "`correlation ar1(RHO) by ARM`: subject S1 has two rows at TIME 2 in the block ARM=1."
        ),
        "{msg}"
    );
    assert!(
        msg.contains(
            "`ar1` orders a block's rows by TIME, so tied rows have no order and no lag between \
             them."
        ),
        "{msg}"
    );
    assert!(msg.contains("Give them distinct times, or use `cs`."), "{msg}");
    let split = population(&[&[(1.0, 0.0), (1.0, 2.0), (2.0, 2.0)]]);
    let ok = check_model_data(&model("ar1", "(0.3, -0.4, 0.95)"), &split);
    assert!(with_code(&ok, "E_RESIDUAL_CORRELATION_TIES").is_empty(), "{ok:#?}");
    let cs = check_model_data(&model("cs", "(0.3, -0.4, 0.95)"), &tied);
    assert!(with_code(&cs, "E_RESIDUAL_CORRELATION_TIES").is_empty(), "{cs:#?}");
}

/// `car1` and a tie: `ρ^0 = 1` makes the two rows perfectly correlated, which is the
/// `car1` reason, not `ar1`'s "no order". Both sides: the tie split across two blocks
/// is accepted.
#[test]
fn car1_refuses_tied_times_within_a_block() {
    let tied = population(&[&[(1.0, 0.0), (1.0, 2.0), (1.0, 2.0)]]);
    let msg = one(
        &check_model_data(&model("car1", "(0.3, 0.0, 0.95)"), &tied),
        "E_RESIDUAL_CORRELATION_TIES",
    )
    .to_string();
    assert!(
        msg.contains(
            "`correlation car1(RHO) by ARM`: subject S1 has two rows at TIME 2 in the block ARM=1."
        ),
        "{msg}"
    );
    assert!(
        msg.contains(
            "`car1` correlates two rows by ρ^|Δt|, so tied rows correlate perfectly (ρ^0 = 1) \
             and R is singular."
        ),
        "{msg}"
    );
    assert!(!msg.contains("`ar1` orders"), "{msg}");
    assert!(msg.contains("Give them distinct times, or use `cs`."), "{msg}");
    let split = population(&[&[(1.0, 0.0), (1.0, 2.0), (2.0, 2.0)]]);
    let ok = check_model_data(&model("car1", "(0.3, 0.0, 0.95)"), &split);
    assert!(with_code(&ok, "E_RESIDUAL_CORRELATION_TIES").is_empty(), "{ok:#?}");
}

/// #1974 review r1 #3: a block spanning a stacked reset occasion. The datareader
/// shifts a TIME-restarting EVID=3/4 segment onto a monotonic `obs_times` and keeps
/// the written TIME as the readout clock, so occasion 2 here (written 1, 3, 13) sits
/// 100 after occasion 1 (written 0, 2, 12). The written TIMEs are distinct, so no
/// tie hides the case. Refused under `ar1` and `car1`, with each sentence asserted;
/// accepted under `cs` (no time read) and when ARM splits the occasions.
#[test]
fn time_keyed_structures_refuse_a_block_across_a_time_reset() {
    let written = [0.0, 2.0, 12.0, 1.0, 3.0, 13.0];
    let shifted = [0.0, 2.0, 12.0, 113.0, 115.0, 125.0];
    let pop_with = |arms: [f64; 6]| {
        let mut pop = population(&[&arms.iter().map(|&a| (a, 0.0)).collect::<Vec<_>>()]);
        pop.subjects[0].obs_times = shifted.to_vec();
        pop.subjects[0].obs_raw_times = written.to_vec();
        pop
    };
    let spanning = pop_with([1.0; 6]);
    for (kind, rho) in [("ar1", "(0.3, -0.4, 0.95)"), ("car1", "(0.3, 0.0, 0.95)")] {
        let msg =
            one(&check_model_data(&model(kind, rho), &spanning), "E_RESIDUAL_CORRELATION_RESET")
                .to_string();
        assert!(
            msg.contains(&format!(
                "`correlation {kind}(RHO) by ARM`: subject S1 has rows at TIME 0 and TIME 1 in \
                 the block ARM=1 on either side of a TIME reset (an EVID=3/4 record that \
                 restarts TIME)."
            )),
            "{msg}"
        );
        assert!(
            msg.contains(&format!(
                "`{kind}` reads the time between two rows of a block, and across a reset it is \
                 undefined."
            )),
            "{msg}"
        );
        assert!(
            msg.contains(
                "Add the occasion column to `by` so that each occasion is its own block, or use \
                 `cs`."
            ),
            "{msg}"
        );
        let split = pop_with([1.0, 1.0, 1.0, 2.0, 2.0, 2.0]);
        let ok = check_model_data(&model(kind, rho), &split);
        assert!(with_code(&ok, "E_RESIDUAL_CORRELATION_RESET").is_empty(), "{kind}: {ok:#?}");
    }
    let cs = check_model_data(&model("cs", "(0.3, -0.4, 0.95)"), &spanning);
    assert!(with_code(&cs, "E_RESIDUAL_CORRELATION_RESET").is_empty(), "{cs:#?}");
}

/// `car1` needs ρ ≥ 0: a free lower bound of −0.2 and a `FIX` at −0.2 are refused
/// with the reason and the `ar1` alternative; a lower bound of 0 and a `FIX` at 0.5
/// are accepted, and `ar1` at the same −0.2 is accepted (the rule is `car1`'s).
#[test]
fn car1_range_refuses_a_negative_rho() {
    let pop = population(&[&[(1.0, 0.0), (1.0, 1.5), (1.0, 4.0)]]);
    let msg = one(
        &check_model_data(&model("car1", "(0.3, -0.2, 0.95)"), &pop),
        "E_RESIDUAL_CORRELATION_RANGE",
    )
    .to_string();
    assert!(
        msg.contains(
            "`correlation car1(RHO) by ARM`: the lower bound of theta RHO is -0.2, but `car1` \
             correlates two rows by ρ^Δt, and ρ^Δt needs ρ ≥ 0 for a non-integer time gap Δt."
        ),
        "{msg}"
    );
    assert!(msg.contains("Keep ρ at 0 or above."), "{msg}");
    assert!(
        msg.contains("For a negative correlation between consecutive rows, use `ar1`."),
        "{msg}"
    );
    let fixed =
        one(&check_model_data(&model("car1", "(-0.2) FIX"), &pop), "E_RESIDUAL_CORRELATION_RANGE")
            .to_string();
    assert!(fixed.contains("theta RHO is fixed at -0.2, but `car1` correlates"), "{fixed}");
    for ok in [
        check_model_data(&model("car1", "(0.3, 0.0, 0.95)"), &pop),
        check_model_data(&model("car1", "(0.5) FIX"), &pop),
        check_model_data(&model("ar1", "(0.3, -0.2, 0.95)"), &pop),
    ] {
        assert!(with_code(&ok, "E_RESIDUAL_CORRELATION_RANGE").is_empty(), "{ok:#?}");
    }
    // The ±0.995 rail still binds a free `car1` ρ.
    let rail = check_model_data(&model("car1", "(0.3, 0.0, 0.999)"), &pop);
    assert!(one(&rail, "E_RESIDUAL_CORRELATION_RANGE")
        .contains("the upper bound of theta RHO is 0.999."));
}

// ── inert ───────────────────────────────────────────────────────────────────

/// Every block a singleton: ρ is not in the likelihood. One shared block anywhere
/// in the population and the warning goes.
#[test]
fn a_line_that_couples_nothing_is_reported() {
    let m = model("cs", "(0.3, -0.4, 0.95)");
    let singles = population(&[&[(1.0, 0.0), (2.0, 1.0)], &[(1.0, 0.0)]]);
    let d = check_model_data_warnings(&m, &singles, &m.default_params);
    let msg = one(&d, "W_RESIDUAL_CORRELATION_INERT");
    assert!(
        msg.contains(
            "`correlation cs(RHO) by ARM`: no block holds more than one observation (one row per \
             group), so no two rows are correlated and ρ does not enter the likelihood"
        ),
        "{msg}"
    );
    assert!(msg.contains("it cannot be estimated and stays at its initial value."), "{msg}");
    assert!(
        msg.contains("Check that the `by` column(s) group the rows you meant to correlate."),
        "{msg}"
    );
    let paired = population(&[&[(1.0, 0.0), (2.0, 1.0)], &[(1.0, 0.0), (1.0, 1.0)]]);
    let d = check_model_data_warnings(&m, &paired, &m.default_params);
    assert!(with_code(&d, "W_RESIDUAL_CORRELATION_INERT").is_empty(), "{d:#?}");
}

/// FREM and a mixture are refused under FOCE under method = foce only.
#[test]
fn scope_refuses_frem_and_mixture_under_foce() {
    let base = src("cs", "(0.3, -0.4, 0.95)", "", "");
    assert!(with_code(&scope_for(&base, &focei()), "E_RESIDUAL_CORRELATION_SCOPE").is_empty());
    let frem = src(
        "cs",
        "(0.3, -0.4, 0.95)",
        "",
        "  frem_predictions = TVV/ETA_CL:100\n  frem_sigma = ADD_ERR\n",
    );
    assert!(with_code(&scope_for(&frem, &focei()), "E_RESIDUAL_CORRELATION_SCOPE").is_empty());
    assert!(one(&scope_for(&frem, &foce()), "E_RESIDUAL_CORRELATION_SCOPE")
        .contains("is not supported with FREM covariate pseudo-observations under method = foce"));
    let mixture = base
        .replace(
            "  omega ETA_CL ~ 0.09\n",
            "  omega ETA_CL ~ 0.09\n  theta MIXL(0.0, -10.0, 10.0)\n",
        )
        .replace(
            "[individual_parameters]",
            "[mixture]\n  nsub = 2\n  logit(1) = MIXL\n  omega(2) ETA_CL ~ 0.4\n[individual_parameters]",
        );
    assert!(with_code(&scope_for(&mixture, &focei()), "E_RESIDUAL_CORRELATION_SCOPE").is_empty());
    assert!(one(&scope_for(&mixture, &foce()), "E_RESIDUAL_CORRELATION_SCOPE")
        .contains("is not supported with a mixture model under method = foce"));
}

/// FOCE's refusal of a non-Gaussian endpoint (`[binary_model]` needs the `survival` feature, which the
/// TTE/CTMM CI leg builds).
#[cfg(feature = "survival")]
#[test]
fn scope_refuses_a_non_gaussian_endpoint() {
    let base = src("cs", "(0.3, -0.4, 0.95)", "", "");
    let binary = base
        .replace("[fit_options]", "[binary_model]\n  cmt   = 3\n  logit = TVCL - 1\n[fit_options]");
    assert!(with_code(&scope_for(&binary, &focei()), "E_RESIDUAL_CORRELATION_SCOPE").is_empty());
    assert!(one(&scope_for(&binary, &foce()), "E_RESIDUAL_CORRELATION_SCOPE")
        .contains("binary, categorical or Markov endpoint under method = foce"));
}

/// #1081 review r1 #3: ρ's range is checked at the parameter set the fit starts
/// from, not the model's declaration. Widening the bound in the caller's
/// `init_params` (ferx-r, `--inits-from-nca`) past the CS floor is refused by `fit()`,
/// while the same model at its declared bounds passes the same check.
#[test]
fn rho_range_is_checked_at_the_fits_init_params() {
    let pop = population(&[&[(1.0, 0.0), (1.0, 1.0), (1.0, 2.0)]]);
    let m = model("cs", "(0.3, -0.4, 0.95)");
    let rule = crate::types::IovOccasionRule::Column;
    assert!(with_code(
        &super::check_model_data_rule_at(&m, &pop, &rule, &m.default_params),
        "E_RESIDUAL_CORRELATION_RANGE"
    )
    .is_empty());
    let mut init = m.default_params.clone();
    init.theta_lower[2] = -0.6;
    let at_init = super::check_model_data_rule_at(&m, &pop, &rule, &init);
    assert!(
        one(&at_init, "E_RESIDUAL_CORRELATION_RANGE").contains("lower bound of theta RHO is -0.6")
    );
    let err = crate::api::fit(&m, &pop, &init, &focei()).expect_err("refused").to_string();
    assert!(err.contains("lower bound of theta RHO is -0.6"), "{err}");
}

/// #1081 review r1 #7: `fitted_population` assigns the blocks even when no other
/// preparation step applies — here the `by` column is a baseline covariate, so the
/// subject carries no per-row snapshots and nothing else would copy the population.
/// The fixture's precondition (no snapshots) is asserted, since every other test's
/// fixture has them and so reaches the copy through the pruning step.
#[test]
fn fitted_population_assigns_blocks_for_a_baseline_by_column() {
    let m = model("cs", "(0.3, -0.4, 0.95)");
    let mut pop = population(&[&[(4.0, 0.0), (4.0, 1.0), (4.0, 2.0)]]);
    pop.subjects[0].obs_covariates.clear();
    assert!(pop.subjects[0].obs_covariates.is_empty() && pop.subjects[0].obs_rgroup.is_empty());
    let mut warnings = Vec::new();
    let out = crate::api::fitted_population(
        &m,
        &crate::types::IovOccasionRule::Column,
        false,
        std::borrow::Cow::Borrowed(&pop),
        &mut warnings,
    );
    assert_eq!(out.subjects[0].obs_rgroup, vec![1, 1, 1]);
    // the caller's population is untouched
    assert!(pop.subjects[0].obs_rgroup.is_empty());
}

/// #1081 review r2 R2-1: the public `compute_npde_npd` on a population read in
/// without residual blocks — what ferx-r hands it — assigns them itself. Every npde
/// and npd is finite, and equal to the result on the same population with its blocks
/// assigned beforehand (the `fit()` post-fit path), so the entry step changes nothing
/// but the missing blocks.
#[test]
fn compute_npde_npd_assigns_blocks_on_a_caller_population() {
    let m = model("cs", "(0.5, -0.4, 0.95)");
    let mut pop = population(&[
        &[(1.0, 0.5), (2.0, 1.0), (1.0, 2.0), (2.0, 4.0)],
        &[(1.0, 0.5), (1.0, 1.0), (2.0, 2.0), (2.0, 4.0)],
    ]);
    for s in &mut pop.subjects {
        s.doses = vec![crate::types::DoseEvent::new(0.0, 100.0, 1, 0.0, false, 0.0)];
        s.observations = vec![9.0, 8.5, 7.1, 5.2];
    }
    assert!(pop.subjects.iter().all(|s| s.obs_rgroup.is_empty()), "precondition");
    let run = |p: &Population| {
        crate::stats::npde::compute_npde_npd(&m, p, &m.default_params, 200, Some(7), None, None)
            .expect("runs")
    };
    let given = run(&pop);
    let values: Vec<f64> =
        given.iter().flat_map(|s| s.npde.iter().chain(s.npd.iter()).copied()).collect();
    assert_eq!(values.len(), 16);
    assert!(values.iter().all(|v| v.is_finite()), "{values:?}");
    let mut prepared = pop.clone();
    crate::stats::residual_error::assign_residual_groups(&m, &mut prepared);
    let want: Vec<u64> = run(&prepared)
        .iter()
        .flat_map(|s| s.npde.iter().chain(s.npd.iter()).map(|v| v.to_bits()))
        .collect();
    assert_eq!(values.iter().map(|v| v.to_bits()).collect::<Vec<_>>(), want);
}

// ── cs over whole subjects next to an additive eta (#2928) ─────────────────────

const CONFOUNDED_ETA: &str = "E_RESIDUAL_CORRELATION_CONFOUNDED_ETA";
const PARTLY_CONFOUNDED_ETA: &str = "W_RESIDUAL_CORRELATION_PARTLY_CONFOUNDED_ETA";
const LIKELY_CONFOUNDED_ETA: &str = "W_RESIDUAL_CORRELATION_CONFOUNDED_ETA";

/// The compartment-free intercept-and-slope model of #2928 with `E0 = {e0}`, the error
/// `DV ~ {error}` and `correlation {kind}(RHO) by ARM`.
fn intercept_model(e0: &str, error: &str, kind: &str) -> CompiledModel {
    let src = intercept_src(e0, error, kind);
    parse_full_model(&src).unwrap_or_else(|e| panic!("{e}\n{src}")).model
}

/// The source [`intercept_model`] parses.
fn intercept_src(e0: &str, error: &str, kind: &str) -> String {
    format!(
        "[parameters]\n  theta TVE0(10.0, 0.1, 100.0)\n  theta TVSL(0.5, -10.0, 10.0)\n  \
         theta RHO(0.3, 0.0, 0.95)\n  omega ETA_E0 ~ 1.0\n  sigma ADD_ERR ~ 0.5 (sd)\n\
         [individual_parameters]\n  E0 = {e0}\n  SL = TVSL\n[structural_model]\n  \
         y = E0 + SL * TIME\n[error_model]\n  DV ~ {error}\n  correlation {kind}(RHO) by ARM\n\
         [fit_options]\n  method = focei\n"
    )
}

/// Errors and warnings of the #2928 gate on `pop`.
fn eta_gate(m: &CompiledModel, pop: &Population) -> (Vec<Diagnostic>, Vec<Diagnostic>) {
    eta_gate_at(m, pop, &m.default_params)
}

/// [`eta_gate`] at `params`, whose FIX flags the gate reads. The first list is the
/// whole-subject finding in either tier: the refusal, or its warning outside the plain case.
fn eta_gate_at(
    m: &CompiledModel, pop: &Population, params: &crate::types::ModelParameters,
) -> (Vec<Diagnostic>, Vec<Diagnostic>) {
    let rule = crate::types::IovOccasionRule::Column;
    let errs = super::check_model_data_rule_at(m, pop, &rule, params);
    let warns = check_model_data_warnings(m, pop, params);
    let pick = |d: &[Diagnostic], code: &str| {
        d.iter().filter(|d| d.code == code).cloned().collect::<Vec<_>>()
    };
    let mut found = pick(&errs, CONFOUNDED_ETA);
    found.extend(pick(&warns, LIKELY_CONFOUNDED_ETA));
    (found, pick(&warns, PARTLY_CONFOUNDED_ETA))
}

/// #2928, option two of the review: the probe's finding is refused only in the plain case
/// (`additive`, no magnitude, no log transform, no `iiv_on_ruv`, every θ free); flipping any one of those conditions turns the refusal into
/// `W_RESIDUAL_CORRELATION_CONFOUNDED_ETA`, which names the finding and does not stop the fit.
/// Dies under: any one condition of `plainly_additive` dropped (its row refuses, the kappa
/// kink and prior ones included), the η step
/// capped at one SD (the wide-ω floor is flagged), or the two tiers trading places (the plain row warns).
#[test]
fn the_eta_finding_is_refused_only_in_the_plain_case() {
    let whole: &[&[(f64, f64)]] =
        &[&[(1.0, 0.0), (1.0, 1.0), (1.0, 2.0)], &[(2.0, 0.0), (2.0, 1.0), (2.0, 2.0)]];
    let pop = population(whole);
    let tier = |m: &CompiledModel, p: &crate::types::ModelParameters| {
        let (found, _) = eta_gate_at(m, &pop, p);
        assert_eq!(found.len(), 1, "flagged once: {found:#?}");
        found[0].code.clone()
    };
    let with = |error: &str, extra: &str| {
        let src = intercept_src("TVE0 + ETA_E0", error, "cs")
            .replace("  sigma ADD_ERR", &format!("{extra}  sigma ADD_ERR"));
        parse_full_model(&src).unwrap_or_else(|e| panic!("{e}\n{src}")).model
    };
    let plain = with("additive(ADD_ERR)", "");
    assert_eq!(tier(&plain, &plain.default_params), CONFOUNDED_ETA, "the plain case");
    let held_theta = {
        let mut p = plain.default_params.clone();
        p.theta_fixed[0] = true;
        p
    };
    let ruv = with("additive(ADD_ERR)\n  iiv_on_ruv = ETA_RUV", "  omega ETA_RUV ~ 0 FIX\n");
    let combined = {
        let m = with("combined(PROP, ADD_ERR)", "  sigma PROP ~ 0.1 (sd)\n");
        let mut p = m.default_params.clone();
        p.sigma.values[0] = 0.0;
        p.sigma_fixed[0] = true;
        (m, p)
    };
    let weighted = with("additive(ADD_ERR) weight = 1", "");
    let logged = {
        let src = intercept_src("TVE0 * exp(ETA_E0)", "log_additive(ADD_ERR)", "cs")
            .replace("SL = TVSL", "SL = 0 * TVSL");
        let m = parse_full_model(&src).unwrap_or_else(|e| panic!("{e}\n{src}")).model;
        let p = m.default_params.clone();
        (m, p)
    };
    // A kappa the probe holds at 0, over two occasions per subject (so gate B's occasion
    // partition does not match the blocks).
    let kappa = {
        let src = intercept_src("TVE0 + ETA_E0 + ETA_E0 * K_B * TIME", "additive(ADD_ERR)", "cs")
            .replace("  sigma ADD_ERR", "  kappa K_B ~ 0.1\n  sigma ADD_ERR")
            .replace("[fit_options]\n", "[fit_options]\n  iov_column = OCC\n");
        parse_full_model(&src).unwrap_or_else(|e| panic!("{e}\n{src}")).model
    };
    let mut occ_pop = population(whole);
    for s in &mut occ_pop.subjects {
        s.occasions = vec![1, 1, 2];
    }
    let (found, _) = eta_gate_at(&kappa, &occ_pop, &kappa.default_params);
    assert_eq!(found.len(), 1, "a kappa: {found:#?}");
    assert_eq!(found[0].code, LIKELY_CONFOUNDED_ETA, "a kappa warns");
    // A floor on the prediction (review round 15). Under ω = 100 the probe's steps scale
    // with the SD, reach the floor and see the shift differ between rows: not flagged. At
    // −100 under ω = 1 no probe reaches it, so the finding is made, and the kink warns.
    let floor = |omega: &str, at: &str| {
        let src = intercept_src("TVE0 + ETA_E0", "additive(ADD_ERR)", "cs")
            .replace("omega ETA_E0 ~ 1.0", &format!("omega ETA_E0 ~ {omega}"))
            .replace(
                "y = E0 + SL * TIME",
                &format!("y = if (E0 + SL * TIME > {at}) E0 + SL * TIME else {at}"),
            );
        parse_full_model(&src).unwrap_or_else(|e| panic!("{e}\n{src}")).model
    };
    let wide = floor("100", "0");
    assert!(eta_gate(&wide, &pop).0.is_empty(), "a floor within the η's range");
    let floored = floor("1.0", "-100");
    let priored = {
        let src = intercept_src("TVE0 + ETA_E0", "additive(ADD_ERR)", "cs")
            .replace("omega ETA_E0 ~ 1.0", "omega ETA_E0 ~ 1.0 prior(1.0, rse = 40%)");
        parse_full_model(&src).unwrap_or_else(|e| panic!("{e}\n{src}")).model
    };
    let warned: [(&str, &CompiledModel, crate::types::ModelParameters); 7] = [
        ("a floor beyond the probe", &floored, floored.default_params.clone()),
        ("a prior on ω", &priored, priored.default_params.clone()),
        ("a held θ", &plain, held_theta),
        ("iiv_on_ruv held at 0", &ruv, ruv.default_params.clone()),
        ("two σ, one held at 0", &combined.0, combined.1),
        ("weight = 1", &weighted, weighted.default_params.clone()),
        ("log_additive", &logged.0, logged.1),
    ];
    for (label, m, p) in warned {
        assert_eq!(tier(m, &p), LIKELY_CONFOUNDED_ETA, "{label}");
    }
    let (found, _) = eta_gate_at(&weighted, &pop, &weighted.default_params);
    let msg = &found[0].message;
    for sentence in [
        "`correlation cs(RHO) by ARM` correlates every row of a subject with every other",
        "so ρ and the variance of ETA_E0 are not identified together",
        "The model is not refused, because it is not the plain case where the check is \
         certain (`additive(σ)` with no magnitude, `weight =`, log transform, `iiv_on_ruv`, \
         kappa, kink or prior, every θ estimated, and no held ω in a correlated Ω); expect \
         wide standard errors on ρ and that variance.",
        "Use `ar1` or `car1` (when subjects have rows at more than one lag), group the line \
         by a column that splits subjects, or drop the random effect.",
    ] {
        assert!(msg.contains(sentence), "missing {sentence:?} in {msg}");
    }
}

/// #2928: `cs` blocks that are whole subjects (`ARM` constant in each), next to an η that
/// shifts every row of a subject alike under an additive error, are refused; each
/// condition of the gate, flipped alone, lets the model through: `ar1` decays with the lag,
/// a log-normal η and a proportional error give a covariance that varies with the
/// prediction, a `weight =` one that varies with the row, and `iiv_on_ruv` scales `cs`'s
/// share subject by subject while leaving ω² alone. Every sentence of the message is asserted.
/// Dies under: `subject_partition_match`'s `Cs` or `iiv_on_ruv` test dropped,
/// `etas_shifting_every_row_alike` skipping the variance (the proportional and weighted rows),
/// or the shift comparison (the log-normal and log-transformed rows); the refusal raised for
/// a partial match.
#[test]
fn cs_over_whole_subjects_next_to_an_additive_eta_is_refused() {
    let whole: &[&[(f64, f64)]] =
        &[&[(1.0, 0.0), (1.0, 1.0), (1.0, 2.0)], &[(2.0, 0.0), (2.0, 1.0), (2.0, 2.0)]];
    let pop = population(whole);
    let m = intercept_model("TVE0 + ETA_E0", "additive(ADD_ERR)", "cs");
    let (errs, warns) = eta_gate(&m, &pop);
    assert_eq!(errs.len(), 1, "{errs:#?}");
    assert!(warns.is_empty(), "the refusal replaces the warning: {warns:#?}");
    assert_eq!(errs[0].block.as_deref(), Some("error_model"));
    let msg = &errs[0].message;
    for sentence in [
        "`correlation cs(RHO) by ARM` correlates every row of a subject with every other \
         (in every subject the blocks are the whole subject)",
        "random effect ETA_E0 shifts the prediction of all of a subject's rows by the same \
         amount",
        "so ρ and the variance of ETA_E0 are not identified together",
        "Use `ar1` or `car1`, whose correlation decays with the lag (when subjects have rows \
         at more than one lag), group the line by a column that splits subjects, or drop the \
         random effect.",
    ] {
        assert!(msg.contains(sentence), "missing {sentence:?} in {msg}");
    }
    for (label, m) in [
        ("ar1", intercept_model("TVE0 + ETA_E0", "additive(ADD_ERR)", "ar1")),
        ("log-normal", intercept_model("TVE0 * exp(ETA_E0)", "additive(ADD_ERR)", "cs")),
        ("proportional", intercept_model("TVE0 + ETA_E0", "proportional(ADD_ERR)", "cs")),
        ("log-transformed", intercept_model("TVE0 + ETA_E0", "log_additive(ADD_ERR)", "cs")),
        ("weighted", intercept_model("TVE0 + ETA_E0", "additive(ADD_ERR) weight = 1 + TIME", "cs")),
        ("iiv_on_ruv", {
            let src =
                intercept_src("TVE0 + ETA_E0", "additive(ADD_ERR)\n  iiv_on_ruv = ETA_RUV", "cs")
                    .replace("  sigma ADD_ERR", "  omega ETA_RUV ~ 0.1\n  sigma ADD_ERR");
            parse_full_model(&src).unwrap_or_else(|e| panic!("{e}\n{src}")).model
        }),
    ] {
        let (errs, warns) = eta_gate(&m, &pop);
        assert!(errs.is_empty() && warns.is_empty(), "{label}: {errs:#?} {warns:#?}");
    }
}

/// #2928: blocks that are the whole subject in some subjects but split the others warn
/// with the count, and do not refuse: the split subjects separate ρ from ω². A
/// one-observation subject is in neither count.
/// Dies under: `subject_partition_match`'s `matched == 0` return dropped (the all-split
/// row), or the refusal and the warning trading places.
#[test]
fn cs_over_some_whole_subjects_warns_with_the_count() {
    let m = intercept_model("TVE0 + ETA_E0", "additive(ADD_ERR)", "cs");
    let partial: &[&[(f64, f64)]] = &[
        &[(1.0, 0.0), (1.0, 1.0), (1.0, 2.0)],
        &[(2.0, 0.0), (2.0, 1.0), (3.0, 2.0), (3.0, 3.0)],
        &[(4.0, 0.0), (5.0, 1.0), (5.0, 2.0)],
        &[(6.0, 0.0)],
    ];
    let (errs, warns) = eta_gate(&m, &population(partial));
    assert!(errs.is_empty(), "{errs:#?}");
    assert_eq!(warns.len(), 1, "{warns:#?}");
    let msg = &warns[0].message;
    for sentence in [
        "`correlation cs(RHO) by ARM`: in 1 of 3 subjects the block is the whole subject",
        "random effect ETA_E0 shifts the prediction",
        "so ρ and the variance of ETA_E0 are separated only by the other 2; expect wide \
         standard errors on both.",
        "If the blocks should split every subject, check the `by` column.",
    ] {
        assert!(msg.contains(sentence), "missing {sentence:?} in {msg}");
    }
    let split: &[&[(f64, f64)]] = &[&[(1.0, 0.0), (1.0, 1.0), (2.0, 2.0), (2.0, 3.0)]];
    let (errs, warns) = eta_gate(&m, &population(split));
    assert!(errs.is_empty() && warns.is_empty(), "every subject split: {errs:#?} {warns:#?}");
}

/// #2928 review: with ρ, σ or the eta's ω held (a `FIX` in the file or a caller's flags),
/// the diagonal `σ² + ω²` and the off-diagonal `ρσ² + ω²` identify the other two, so
/// neither the refusal nor the partial warning is raised. The unheld baseline refuses, so
/// each row straddles the gate.
/// Dies under: any one of the three FIX tests in `subject_partition_match` dropped.
#[test]
fn a_held_rho_sigma_or_omega_lifts_the_eta_gate() {
    let m = intercept_model("TVE0 + ETA_E0", "additive(ADD_ERR)", "cs");
    let whole: &[&[(f64, f64)]] =
        &[&[(1.0, 0.0), (1.0, 1.0), (1.0, 2.0)], &[(2.0, 0.0), (2.0, 1.0), (2.0, 2.0)]];
    let partial: &[&[(f64, f64)]] =
        &[&[(1.0, 0.0), (1.0, 1.0), (1.0, 2.0)], &[(2.0, 0.0), (2.0, 1.0), (3.0, 2.0)]];
    let (whole, partial) = (population(whole), population(partial));
    assert_eq!(eta_gate(&m, &whole).0.len(), 1, "the unheld baseline refuses");
    assert_eq!(eta_gate(&m, &partial).1.len(), 1, "and warns on a partial match");
    let rho = m.theta_names.iter().position(|n| n == "RHO").expect("RHO");
    let held: [(&str, Box<dyn Fn(&mut crate::types::ModelParameters)>); 3] = [
        ("RHO", Box::new(move |p| p.theta_fixed[rho] = true)),
        ("ADD_ERR", Box::new(|p| p.sigma_fixed[0] = true)),
        ("ETA_E0", Box::new(|p| p.omega_fixed[0] = true)),
    ];
    for (label, hold) in held {
        let mut p = m.default_params.clone();
        hold(&mut p);
        for (pop, what) in [(&whole, "whole"), (&partial, "partial")] {
            let (errs, warns) = eta_gate_at(&m, pop, &p);
            assert!(
                errs.is_empty() && warns.is_empty(),
                "{label} held, {what}: {errs:#?} {warns:#?}"
            );
        }
    }
}

/// #2928: the gate reads the model's own predictions and residual variances, so it is
/// refused however the additive eta and a constant variance are written, and let through
/// wherever the shift or the variance can differ between rows at some θ, even when it does
/// not at the initial values.
/// Dies under, in `etas_shifting_every_row_alike`: the variance test dropped (every
/// error row with 0 that is not about the eta), the shift test dropped (every mean row with
/// 0), the sign compared across subjects (the ±1 row), an allowance scaled by the
/// prediction's size (the two large-intercept rows), the nonzero test per θ point instead
/// of over all of them (the `ZERO *` row), one slope per
/// baseline instead of per θ point (the `exp`, `|η|`, `η²` and cubic
/// rows), one variance per baseline instead of per θ point (the flat proportional row), the
/// nonzero test dropped (the `0 *` row), or `theta_points` returning the initial θ only (the rows that agree at
/// the initial values: `ZERO`, `TVSL = 0` and the θ chosen by TIME); in
/// `subject_partition_match`, `inert_ruv_eta` ignoring the variance (the held-0.1 row) or the
/// FIX flag (the free-zero row).
#[test]
fn the_eta_gate_reads_the_models_own_predictions() {
    let whole: &[&[(f64, f64)]] =
        &[&[(1.0, 0.0), (1.0, 1.0), (1.0, 2.0)], &[(2.0, 0.0), (2.0, 1.0), (2.0, 2.0)]];
    let pop = population(whole);
    // `intercept_src` with `extra` declared after the θs and `line` replacing one of them.
    let parse = |e0: &str, error: &str, extra: &str, replace: (&str, &str)| {
        let src = intercept_src(e0, error, "cs")
            .replace(replace.0, replace.1)
            .replace("  sigma ADD_ERR", &format!("{extra}  sigma ADD_ERR"));
        parse_full_model(&src).unwrap_or_else(|e| panic!("{e}\n{src}")).model
    };
    let mean =
        |e0: &str| parse(e0, "additive(ADD_ERR)", "  theta ZERO(0.0, -1.0, 1.0)\n", ("", ""));
    let error = |e: &str| intercept_model("TVE0 + ETA_E0", e, "cs");
    let ruv = |omega: &str| {
        parse(
            "TVE0 + ETA_E0",
            "additive(ADD_ERR)\n  iiv_on_ruv = ETA_RUV",
            &format!("  omega ETA_RUV ~ {omega}\n"),
            ("", ""),
        )
    };
    let scale = |decl: &str| {
        parse(
            "TVE0 + ETA_E0",
            "additive(ADD_ERR * SCALE)",
            &format!("  theta SCALE({decl})\n"),
            ("", ""),
        )
    };
    let tvsl_zero = {
        let m = error("additive(ADD_ERR) weight = 1 + TVSL * TIME");
        let mut p = m.default_params.clone();
        let k = m.theta_names.iter().position(|n| n == "TVSL").expect("TVSL");
        p.theta[k] = 0.0;
        (m, p)
    };
    let flat = ("theta TVSL(0.5, -10.0, 10.0)", "theta TVSL(0.0, FIX)");
    let cases: Vec<(&str, CompiledModel, Option<crate::types::ModelParameters>, usize)> = vec![
        // How the eta enters the mean.
        ("a θ multiple", mean("TVE0 + TVSL * ETA_E0"), None, 1),
        ("through log(exp(η))", mean("TVE0 + log(exp(ETA_E0))"), None, 1),
        ("a θ multiple starting at 0", mean("TVE0 + (1 + ZERO) * ETA_E0"), None, 1),
        ("η times a slope θ starting at 0", mean("TVE0 + ETA_E0 * (1 + ZERO * TIME)"), None, 0),
        ("scaled by a covariate", mean("TVE0 + ARM * ETA_E0"), None, 0),
        ("a covariate sign, ±1 (review round 13)", mean("TVE0 + (3 - 2 * ARM) * ETA_E0"), None, 1),
        (
            "a 10% loading on a large intercept (review round 13)",
            parse(
                "TVE0 + ETA_E0 * (1 + 0.1 * TIME)",
                "additive(ADD_ERR)",
                "",
                ("theta TVE0(10.0, 0.1, 100.0)", "theta TVE0(1e8, 9e7, 1.1e8)"),
            ),
            None,
            0,
        ),
        ("exp(η)", mean("TVE0 * exp(ETA_E0)"), None, 0),
        ("|η|", mean("TVE0 + sqrt(ETA_E0 * ETA_E0)"), None, 0),
        ("η²", mean("TVE0 + ETA_E0 * ETA_E0"), None, 0),
        ("0 * η", mean("TVE0 + 0 * ETA_E0"), None, 0),
        (
            "a free θ multiple starting at 0 (review round 14)",
            mean("TVE0 + ZERO * ETA_E0"),
            None,
            1,
        ),
        (
            "a 0.2% loading on a 1e12 intercept (review round 14)",
            mean("1e12 + TVE0 + ETA_E0 * (1 + 0.002 * TIME)"),
            None,
            0,
        ),
        (
            "a cubic with the same 0→1 and −0.5→0.5 secants (review round 10)",
            mean("TVE0 + ETA_E0 - 0.75 * ETA_E0 * ETA_E0 + ETA_E0 * ETA_E0 * ETA_E0"),
            None,
            0,
        ),
        (
            "proportional error on a flat mean (review round 10)",
            parse("TVE0 + ETA_E0", "proportional(ADD_ERR)", "", flat),
            None,
            0,
        ),
        (
            "additive error on a flat mean",
            parse("TVE0 + ETA_E0", "additive(ADD_ERR)", "", flat),
            None,
            1,
        ),
        (
            "log-normal under log_additive, flat mean",
            parse("TVE0 * exp(ETA_E0)", "log_additive(ADD_ERR)", "", flat),
            None,
            1,
        ),
        (
            "additive under log_additive, flat mean",
            parse("TVE0 + ETA_E0", "log_additive(ADD_ERR)", "", flat),
            None,
            0,
        ),
        // How the residual variance is written.
        ("weight = 1", error("additive(ADD_ERR) weight = 1"), None, 1),
        ("a constant multiple", error("additive(ADD_ERR * 2)"), None, 1),
        ("iiv_on_ruv held at 0", ruv("0 FIX"), None, 1),
        ("a held θ multiple", scale("2.0, FIX"), None, 1),
        ("a free θ multiple", scale("2.0, 0.1, 10.0"), None, 1),
        (
            "a θ chosen by TIME, equal at these θ",
            error("additive(ADD_ERR) weight = if (TIME > 1) TVE0 else 10"),
            None,
            0,
        ),
        ("weight = 1 + TIME", error("additive(ADD_ERR) weight = 1 + TIME"), None, 0),
        ("weight = 1 + TVSL * TIME at TVSL = 0", tvsl_zero.0, Some(tvsl_zero.1), 0),
        ("a multiple of IPRED", error("additive(ADD_ERR * (1 + IPRED))"), None, 0),
        ("iiv_on_ruv held at 0.1", ruv("0.1 FIX"), None, 0),
        ("iiv_on_ruv free from 0", ruv("0"), None, 0),
    ];
    for (label, m, p, want) in cases {
        let p = p.unwrap_or_else(|| m.default_params.clone());
        let (errs, _) = eta_gate_at(&m, &pop, &p);
        assert_eq!(errs.len(), want, "{label}: {errs:#?}");
    }
}

/// #2928 review round 9: the gate reads the caller's parameters, the values and FIX flags
/// `fit()` validates against, not the file's. An eta scaled by `SCALE` on one side of a TIME
/// branch and by 2 on the other is additive exactly when `SCALE` is held at 2, and
/// `weight = 1 + ZERO * TIME` is one number exactly when `ZERO` is held at 0; held at
/// another value, or free (from those same starting values), neither is.
/// Dies under: `theta_points` moving a FIXed θ (the two held-at rows refuse nothing), or
/// reading the file's FIX flags or values instead of `params` (the caller rows).
#[test]
fn the_eta_gate_reads_the_callers_held_thetas() {
    let whole: &[&[(f64, f64)]] =
        &[&[(1.0, 0.0), (1.0, 1.0), (1.0, 2.0)], &[(2.0, 0.0), (2.0, 1.0), (2.0, 2.0)]];
    let pop = population(whole);
    let with = |e0: &str, error: &str, theta: &str| {
        let src = intercept_src(e0, error, "cs")
            .replace("  sigma ADD_ERR", &format!("  theta {theta}\n  sigma ADD_ERR"));
        parse_full_model(&src).unwrap_or_else(|e| panic!("{e}\n{src}")).model
    };
    let branches = "if (TIME > 1) TVE0 + SCALE * ETA_E0 else TVE0 + 2 * ETA_E0";
    let cases = [
        (
            "branches, SCALE free",
            with(branches, "additive(ADD_ERR)", "SCALE(2.0, 0.1, 10.0)"),
            "SCALE",
            None,
            0,
        ),
        (
            "branches, caller holds SCALE at 2",
            with(branches, "additive(ADD_ERR)", "SCALE(2.0, 0.1, 10.0)"),
            "SCALE",
            Some(2.0),
            1,
        ),
        (
            "branches, caller holds SCALE at 3",
            with(branches, "additive(ADD_ERR)", "SCALE(2.0, 0.1, 10.0)"),
            "SCALE",
            Some(3.0),
            0,
        ),
        (
            "branches, SCALE FIX at 2 in the file",
            with(branches, "additive(ADD_ERR)", "SCALE(2.0, FIX)"),
            "SCALE",
            None,
            1,
        ),
        (
            "weight, ZERO free from 0",
            with(
                "TVE0 + ETA_E0",
                "additive(ADD_ERR) weight = 1 + ZERO * TIME",
                "ZERO(0.0, -1.0, 1.0)",
            ),
            "ZERO",
            None,
            0,
        ),
        (
            "weight, caller holds ZERO at 0",
            with(
                "TVE0 + ETA_E0",
                "additive(ADD_ERR) weight = 1 + ZERO * TIME",
                "ZERO(0.5, -1.0, 1.0)",
            ),
            "ZERO",
            Some(0.0),
            1,
        ),
        (
            "weight, ZERO FIX at 0 in the file",
            with("TVE0 + ETA_E0", "additive(ADD_ERR) weight = 1 + ZERO * TIME", "ZERO(0.0, FIX)"),
            "ZERO",
            None,
            1,
        ),
    ];
    for (label, m, name, held, want) in cases {
        let mut p = m.default_params.clone();
        if let Some(v) = held {
            let k = m.theta_names.iter().position(|n| n == name).expect(name);
            p.theta[k] = v;
            p.theta_fixed[k] = true;
        }
        let (errs, _) = eta_gate_at(&m, &pop, &p);
        assert_eq!(errs.len(), want, "{label}: {errs:#?}");
    }
}

/// #2928 review round 11: which σ is held, and an eta that cancels another at the baselines.
/// `combined(PROP, ADD_ERR)` with `PROP` (σ slot 0) held at 0 is an additive error whose
/// `ADD_ERR` is estimated, so it is refused; with `ADD_ERR` held too, or `PROP` held at a
/// nonzero value, it is not. `ETA_E0 − ETA_B` with `ETA_B`'s ω held cancels along a shared
/// baseline direction; under a proportional error on a flat mean, stepping `ETA_E0` alone
/// moves the variance, so it is not refused, while the additive twin is.
/// `ETA_E0 · (1 + ETA_B − ETA_C)` has a slope in `ETA_E0` of 1 wherever `ETA_B = ETA_C`, as
/// on a shared baseline, and of `1 + ETA_B − ETA_C` elsewhere, so it is not refused.
/// Free from 0, `PROP` moves the variance row by row once estimated, so that twin is not
/// refused.
/// Dies under: the σ test reading `sigma_fixed[0]` (the first row), `sigma_at_point` keeping
/// a free σ at its initial value (the free-from-0 row), ignoring the FIX flags (the all-held
/// row), or one baseline shared by every eta (the proportional and the
/// `ETA_B − ETA_C` rows).
#[test]
fn the_eta_gate_reads_the_estimated_sigma_and_each_eta_alone() {
    let whole: &[&[(f64, f64)]] =
        &[&[(1.0, 0.0), (1.0, 1.0), (1.0, 2.0)], &[(2.0, 0.0), (2.0, 1.0), (2.0, 2.0)]];
    let pop = population(whole);
    let build = |e0: &str, error: &str, extra: &str, flat: bool| {
        let mut src = intercept_src(e0, error, "cs")
            .replace("  sigma ADD_ERR", &format!("{extra}  sigma ADD_ERR"));
        if flat {
            src = src.replace("theta TVSL(0.5, -10.0, 10.0)", "theta TVSL(0.0, FIX)");
        }
        parse_full_model(&src).unwrap_or_else(|e| panic!("{e}\n{src}")).model
    };
    let combined =
        build("TVE0 + ETA_E0", "combined(PROP, ADD_ERR)", "  sigma PROP ~ 0.1 (sd)\n", false);
    let prop_at = |v: f64, add_held: bool| {
        let mut p = combined.default_params.clone();
        p.sigma.values[0] = v;
        p.sigma_fixed[0] = true;
        p.sigma_fixed[1] = add_held;
        p
    };
    let prop_free_zero = {
        let mut p = combined.default_params.clone();
        p.sigma.values[0] = 0.0;
        p
    };
    let cancelling = |error: &str| {
        let m = build("TVE0 + ETA_E0 - ETA_B", error, "  omega ETA_B ~ 1.0\n", true);
        let mut p = m.default_params.clone();
        let b = m.eta_names.iter().position(|n| n == "ETA_B").expect("ETA_B");
        p.omega_fixed[b] = true;
        (m, p)
    };
    let product = build(
        "TVE0 + ETA_E0 * (1 + ETA_B - ETA_C)",
        "additive(ADD_ERR)",
        "  omega ETA_B ~ 1.0\n  omega ETA_C ~ 1.0\n",
        false,
    );
    let (prop_m, prop_p) = cancelling("proportional(ADD_ERR)");
    let (add_m, add_p) = cancelling("additive(ADD_ERR)");
    let cases = [
        ("PROP held at 0, ADD_ERR free", &combined, prop_at(0.0, false), 1),
        ("PROP free from 0 (review round 12)", &combined, prop_free_zero, 0),
        ("PROP and ADD_ERR held", &combined, prop_at(0.0, true), 0),
        ("PROP held at 0.1", &combined, prop_at(0.1, false), 0),
        ("ETA_E0 - ETA_B, proportional, flat", &prop_m, prop_p, 0),
        ("ETA_E0 - ETA_B, additive, flat", &add_m, add_p, 1),
        ("ETA_E0 * (1 + ETA_B - ETA_C)", &product, product.default_params.clone(), 0),
    ];
    for (label, m, p, want) in cases {
        let (errs, _) = eta_gate_at(m, &pop, &p);
        assert_eq!(errs.len(), want, "{label}: {errs:#?}");
    }
}

/// #2928 review round 13: the probe runs the predictor, so it waits for the data to pass
/// every other check; a model whose data fail one gets that error, not the eta finding (a
/// dose into a compartment the model lacks could otherwise panic the predictor first).
/// Dies under: the `model_data_errors` guard in `subject_partition_match` dropped.
#[test]
fn the_eta_probe_waits_for_valid_data() {
    let whole: &[&[(f64, f64)]] =
        &[&[(1.0, 0.0), (1.0, 1.0), (1.0, 2.0)], &[(2.0, 0.0), (2.0, 1.0), (2.0, 2.0)]];
    let m = intercept_model("TVE0 + ETA_E0", "additive(ADD_ERR)", "cs");
    let clean = population(whole);
    assert_eq!(eta_gate(&m, &clean).0.len(), 1, "the clean data are refused");
    let mut bad = population(whole);
    bad.subjects[1].observations[2] = f64::NAN;
    let rule = crate::types::IovOccasionRule::Column;
    let errs = super::check_model_data_rule_at(&m, &bad, &rule, &m.default_params);
    assert!(errs.iter().any(|d| d.code == "E_NONFINITE_DV"), "{errs:#?}");
    let (found, partial) = eta_gate(&m, &bad);
    assert!(found.is_empty() && partial.is_empty(), "{found:#?} {partial:#?}");
}

/// #2928 review round 16: an ω held inside a correlated Ω ties the covariance to the free
/// variance through the Cholesky coordinates, which can identify it, so that model warns;
/// with every ω free it is refused. A free ω starting at 0 still gets a probe step (the
/// 0.1 SD minimum) and is refused. Two named effects get advice to drop all of them.
/// Dies under: the held-ω-in-a-block condition dropped (the held row refuses), the 0.1
/// minimum dropped (the zero row is not flagged), or the advice naming one effect.
#[test]
fn held_omega_blocks_zero_starts_and_two_effects() {
    let whole: &[&[(f64, f64)]] =
        &[&[(1.0, 0.0), (1.0, 1.0), (1.0, 2.0)], &[(2.0, 0.0), (2.0, 1.0), (2.0, 2.0)]];
    let pop = population(whole);
    let parse = |src: String| parse_full_model(&src).unwrap_or_else(|e| panic!("{e}\n{src}")).model;
    let block = parse(
        intercept_src("TVE0 + ETA_E0", "additive(ADD_ERR)", "cs")
            .replace("  omega ETA_E0 ~ 1.0\n", "  block_omega (ETA_E0, ETA_SL) = [1.0, 0.5, 1.0]\n")
            .replace("SL = TVSL", "SL = TVSL + ETA_SL"),
    );
    let sl = block.eta_names.iter().position(|n| n == "ETA_SL").expect("ETA_SL");
    let (free, _) = eta_gate_at(&block, &pop, &block.default_params);
    assert_eq!(free.len(), 1, "{free:#?}");
    assert_eq!(free[0].code, CONFOUNDED_ETA, "every ω free: refused");
    let mut held = block.default_params.clone();
    held.omega_fixed[sl] = true;
    let (found, _) = eta_gate_at(&block, &pop, &held);
    assert_eq!(found.len(), 1, "{found:#?}");
    assert_eq!(found[0].code, LIKELY_CONFOUNDED_ETA, "the slope's ω held in the block: warns");

    // Exactly 0 at the caller's start (the parser floors a declared 0 above it).
    let zero = intercept_model("TVE0 + ETA_E0", "additive(ADD_ERR)", "cs");
    let mut at_zero = zero.default_params.clone();
    at_zero.omega.matrix[(0, 0)] = 0.0;
    let (found, _) = eta_gate_at(&zero, &pop, &at_zero);
    assert_eq!(found.len(), 1, "a free ω from 0: {found:#?}");
    assert_eq!(found[0].code, CONFOUNDED_ETA);

    let two = parse(
        intercept_src("TVE0 + ETA_E0 + (3 - 2 * ARM) * ETA_B", "additive(ADD_ERR)", "cs")
            .replace("  sigma ADD_ERR", "  omega ETA_B ~ 1.0\n  sigma ADD_ERR"),
    );
    let (found, _) = eta_gate(&two, &pop);
    assert_eq!(found.len(), 1, "{found:#?}");
    let msg = &found[0].message;
    assert!(
        msg.contains("or drop all of ETA_E0, ETA_B (dropping one leaves the others confounded)."),
        "{msg}"
    );
    assert!(!msg.contains("drop the random effect"), "{msg}");
}

/// #2928 review round 14: neither the σ test nor the probe runs the predictor before the
/// dose checks pass. An infusion into CMT 2 of `one_cpt_iv` panics the event-driven walk;
/// validation must report `E_DOSE_CMT_OUT_OF_RANGE` instead, from both the error list and
/// the warning walk.
/// Dies under: `residual_scale_is_estimated` called ahead of the `model_data_errors` guard,
/// or the guard dropped (both panic).
#[test]
fn an_unroutable_dose_is_reported_before_the_eta_probe_runs() {
    let whole: &[&[(f64, f64)]] =
        &[&[(1.0, 1.0), (1.0, 2.0), (1.0, 3.0)], &[(2.0, 1.0), (2.0, 2.0), (2.0, 3.0)]];
    let mut pop = population(whole);
    pop.subjects[0].doses = vec![crate::types::DoseEvent::new(0.0, 100.0, 2, 10.0, false, 0.0)];
    let m = model("cs", "(0.3, 0.0, 0.95)");
    let rule = crate::types::IovOccasionRule::Column;
    let errs = super::check_model_data_rule_at(&m, &pop, &rule, &m.default_params);
    assert!(errs.iter().any(|d| d.code == "E_DOSE_CMT_OUT_OF_RANGE"), "{errs:#?}");
    let warns = check_model_data_warnings(&m, &pop, &m.default_params);
    assert!(warns.iter().all(|d| !d.code.contains("CONFOUNDED_ETA")), "{warns:#?}");
}

/// #2928 review round 14: a one-row subject is in neither count, even when its row is in
/// no block (`ARM` is NaN), so it does not turn the refusal into the partial warning.
/// Dies under: `partition_match` counting a one-row subject.
#[test]
fn a_one_row_subject_with_no_block_counts_on_neither_side() {
    let rows: &[&[(f64, f64)]] = &[&[(1.0, 0.0), (1.0, 1.0), (1.0, 2.0)], &[(2.0, 0.0)]];
    let mut pop = population(rows);
    pop.subjects[1].obs_covariates[0].insert("ARM".into(), f64::NAN);
    let m = intercept_model("TVE0 + ETA_E0", "additive(ADD_ERR)", "cs");
    let rule = crate::types::IovOccasionRule::Column;
    let all = super::check_model_data_rule_at(&m, &pop, &rule, &m.default_params);
    assert!(all.iter().all(|d| !d.is_error() || d.code == CONFOUNDED_ETA), "{all:#?}");
    let (errs, warns) = eta_gate(&m, &pop);
    assert_eq!(errs.len(), 1, "{errs:#?}");
    assert_eq!(errs[0].code, CONFOUNDED_ETA);
    assert!(warns.is_empty(), "{warns:#?}");
}

/// #2928 review round 6: a binary endpoint reads `ETA_E0` without ρ or σ, so it can identify
/// ω on its own; the eta gate stays quiet (`E_RESIDUAL_CORRELATION_SCOPE` refuses the model,
/// for its own reason). `[binary_model]` needs the `survival` feature.
/// Dies under: `subject_partition_match`'s `has_non_gaussian` test dropped.
#[cfg(feature = "survival")]
#[test]
fn a_non_gaussian_endpoint_lifts_the_eta_gate() {
    let whole: &[&[(f64, f64)]] =
        &[&[(1.0, 0.0), (1.0, 1.0), (1.0, 2.0)], &[(2.0, 0.0), (2.0, 1.0), (2.0, 2.0)]];
    let pop = population(whole);
    let src = intercept_src("TVE0 + ETA_E0", "additive(ADD_ERR)", "cs");
    let base = parse_full_model(&src).unwrap_or_else(|e| panic!("{e}\n{src}")).model;
    assert_eq!(eta_gate(&base, &pop).0.len(), 1, "the continuous-only twin refuses");
    let src = src
        .replace("[fit_options]", "[binary_model]\n  cmt   = 2\n  logit = E0 - 10\n[fit_options]");
    let m = parse_full_model(&src).unwrap_or_else(|e| panic!("{e}\n{src}")).model;
    assert!(m.has_non_gaussian(), "the twin carries a binary endpoint");
    // A binary record per subject, so the endpoint has data and no other error stands in
    // for the guard under test (review round 14).
    let mut pop = pop;
    for s in &mut pop.subjects {
        s.obs_records.push(crate::types::ObsRecord::DiscreteState {
            time: 3.0,
            raw_time: 3.0,
            state: 1,
            cmt: 2,
        });
    }
    let rule = crate::types::IovOccasionRule::Column;
    let data = super::check_model_data_rule_at(&m, &pop, &rule, &m.default_params);
    assert!(data.iter().all(|d| !d.is_error() || d.code == CONFOUNDED_ETA), "{data:#?}");
    let (errs, warns) = eta_gate(&m, &pop);
    assert!(errs.is_empty() && warns.is_empty(), "{errs:#?} {warns:#?}");
}
