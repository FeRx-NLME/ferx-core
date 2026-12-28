//! Simulating a fit's subjects at supplied random effects (#3424).
//!
//! T0 freezes today's seeded `simulate_with_options` stream — DV and IPRED, bit for
//! bit — on an IOV model and a time-varying-covariate model, before any simulate
//! code changes. A run without supplied η must stay byte-identical: the η draw, the κ
//! draw and the residual draw keep their order.
//!
//! The frozen values are FNV-1a hashes of each row's `(DV, IPRED)` bits. They depend
//! on the OS math library (`exp`), so each reference platform has its own constant,
//! measured there (Linux via `tools/linux-test.sh`, the reference; macOS natively).
//!
//! T0 runs no fit, the model's own initial values; the `simulate_at_etas_diag` tests below
//! (T1–T6, T9, R1–R9) say what each catches. Tier 2: no fit runs to convergence.

use ferx_core::diagnostics::EngineError;
use ferx_core::estimation::uncertainty_samples::fitted_params_from_result;
use ferx_core::parser::model_parser::parse_full_model;
use ferx_core::types::{CompiledModel, FitResult, Population, Subject};
use ferx_core::{
    fit, read_nonmem_csv, simulate_at_etas_diag, simulate_with_options, FitOptions,
    SimulateOptions, SimulationOutput, SimulationResult, SuppliedEtas,
};
use std::collections::HashMap;
use std::path::Path;

/// The `tvcov_convergence.rs` model: WT steps twice per subject in `tvcov_oral_wt.csv`.
const TV: &str = r#"
[parameters]
  theta TVCL(0.3, 0.01, 10.0)
  theta TVV(15.0, 1.0, 200.0)
  theta TVKA(1.8, 0.05, 20.0)
  theta THETA_WT(0.4, 0.01, 2.0)
  omega ETA_CL ~ 0.05
  omega ETA_V  ~ 0.05
  sigma PROP_ERR ~ 0.01 (sd)
[individual_parameters]
  CL = TVCL * (WT/70)^THETA_WT * exp(ETA_CL)
  V  = TVV  * exp(ETA_V)
  KA = TVKA
[structural_model]
  pk one_cpt_oral(cl=CL, v=V, ka=KA)
[covariates]
  WT continuous
[error_model]
  DV ~ proportional(PROP_ERR)
"#;

fn iov_case() -> (CompiledModel, Population) {
    let src = std::fs::read_to_string("examples/warfarin_iov.ferx").unwrap();
    let model = parse_full_model(&src).unwrap().model;
    let pop =
        read_nonmem_csv(std::path::Path::new("data/warfarin_iov.csv"), None, Some("OCC")).unwrap();
    (model, pop)
}

fn tv_case() -> (CompiledModel, Population) {
    let model = parse_full_model(TV).unwrap().model;
    let pop = read_nonmem_csv(std::path::Path::new("data/tvcov_oral_wt.csv"), None, None).unwrap();
    (model, pop)
}

/// FNV-1a over the row count and each row's `(DV, IPRED)` bits, in row order.
fn stream_hash(rows: &[SimulationResult]) -> u64 {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    let mut eat = |x: u64| {
        for b in x.to_le_bytes() {
            h ^= u64::from(b);
            h = h.wrapping_mul(0x0000_0100_0000_01b3);
        }
    };
    eat(rows.len() as u64);
    for r in rows {
        let dv = r.outcome.continuous_value();
        assert!(dv.is_finite() && r.ipred.is_finite(), "non-finite row {r:?}");
        eat(dv.to_bits());
        eat(r.ipred.to_bits());
    }
    h
}

fn seeded_hash(model: &CompiledModel, pop: &Population) -> (usize, u64) {
    let opts = SimulateOptions { seed: Some(3424), ..Default::default() };
    let rows = simulate_with_options(model, pop, &model.default_params, 2, &opts).unwrap();
    (rows.len(), stream_hash(&rows))
}

/// T0. Catches any change to the draw order of a run without supplied η (draw κ before
/// η, skip the η normals, move the residual draw): the hash moves.
#[test]
fn t0_seeded_stream_without_supplied_etas_is_frozen() {
    let (iov_model, iov_pop) = iov_case();
    let (tv_model, tv_pop) = tv_case();
    let iov = seeded_hash(&iov_model, &iov_pop);
    let tv = seeded_hash(&tv_model, &tv_pop);
    eprintln!("T0 iov = ({}, {:#018x}), tv = ({}, {:#018x})", iov.0, iov.1, tv.0, tv.1);
    // Measured on Linux x86_64 (`ferx_model::math` and `ferx_model::dist` give the same bits
    // everywhere). The bits moved twice, by the exponential from a table and by the closed forms as
    // steps of their modes; either alone moves them. No draw did: all 584 rows are within 1e-15
    // of the old ones, relative, where a draw out of order moves a row by its own size.
    let (want_iov, want_tv) = ((440, 0x52a0_e162_0de5_e22bu64), (144, 0x801d_83f1_c90e_4461u64));
    assert_eq!(iov, want_iov, "warfarin_iov seeded stream moved");
    assert_eq!(tv, want_tv, "tvcov_oral_wt seeded stream moved");
}

// ── #3424: simulate_at_etas_diag ──────────────────────────────────────────────────────
//
// The oracle is the fit's own sdtab IPRED (`fit.subjects[i].ipred`), the NONMEM-anchored
// quantity, as `tests/adaptive_supplied_etas.rs` ties the adaptive path to it. Fits run
// two outer iterations: the oracle needs η̂ and κ̂ to be the fit's, not optimal.

fn quick() -> FitOptions {
    FitOptions {
        outer_maxiter: 2,
        run_covariance_step: false,
        verbose: false,
        ..Default::default()
    }
}

/// `TV` as an `[odes]` twin.
fn tv_ode() -> String {
    TV.replace(
        "  pk one_cpt_oral(cl=CL, v=V, ka=KA)\n",
        "  ode(obs_cmt=central, states=[depot, central])\n[odes]\n  d/dt(depot) = -KA * depot\n  \
         d/dt(central) = KA * depot - (CL / V) * central\n[scaling]\n  obs_scale = V\n",
    )
}

/// `data/warfarin_iov.csv` (`ID,TIME,DV,EVID,AMT,CMT,RATE,MDV,OCC`) with each data row
/// passed through `edit`, which may change its fields or drop it (`false`), and `extra`
/// rows added in time order within their subject (after the rows already at that time).
/// Written to a temporary file of its own, removed when the returned handle drops.
fn iov_csv(edit: impl Fn(&mut Vec<String>) -> bool, extra: &[&str]) -> tempfile::NamedTempFile {
    let src = std::fs::read_to_string("data/warfarin_iov.csv").unwrap();
    let mut lines = src.lines();
    let header = lines.next().unwrap().to_string();
    let split = |l: &str| -> Vec<String> { l.split(',').map(str::to_string).collect() };
    let mut rows: Vec<Vec<String>> = lines
        .filter(|l| !l.trim().is_empty())
        .map(split)
        .filter_map(|mut f| edit(&mut f).then_some(f))
        .collect();
    rows.extend(extra.iter().map(|l| split(l)));
    let key = |f: &Vec<String>| (f[0].parse::<u32>().unwrap(), f[1].parse::<f64>().unwrap());
    rows.sort_by(|a, b| key(a).partial_cmp(&key(b)).unwrap());
    let body: Vec<String> = rows.iter().map(|f| f.join(",")).collect();
    let file = tempfile::Builder::new().suffix(".csv").tempfile().unwrap();
    std::fs::write(file.path(), format!("{header}\n{}\n", body.join("\n"))).unwrap();
    file
}

fn read_iov(path: impl AsRef<Path>) -> Population {
    read_nonmem_csv(path.as_ref(), None, Some("OCC")).unwrap()
}

fn fitted(model: &CompiledModel, pop: &Population) -> FitResult {
    fit(model, pop, &model.default_params, &quick()).expect("quick fit")
}

fn opts_for(fit: &FitResult, seed: u64) -> SimulateOptions {
    SimulateOptions {
        seed: Some(seed),
        iov_occasion: fit.iov_occasion.clone(),
        ..Default::default()
    }
}

/// Simulate the fit's subjects at their EBEs (`SuppliedEtas::from_fit`).
fn at_ebes(
    model: &CompiledModel, design: &Population, fit: &FitResult, n_sim: usize, seed: u64,
) -> Result<SimulationOutput, EngineError> {
    let params = fitted_params_from_result(fit, model).unwrap();
    let etas = SuppliedEtas::from_fit(fit, model).unwrap();
    simulate_at_etas_diag(model, design, &params, &etas, n_sim, &opts_for(fit, seed))
}

fn reversed(pop: &Population) -> Population {
    let mut r = pop.clone();
    r.subjects.reverse();
    r
}

/// Replicate 1's IPRED of subject `id`, in row order.
fn ipred_of(rows: &[SimulationResult], id: &str) -> Vec<f64> {
    rows.iter().filter(|r| r.id == id && r.sim == 1).map(|r| r.ipred).collect()
}

fn assert_bits_eq(tag: &str, got: &[f64], want: &[f64]) {
    assert_eq!(got.len(), want.len(), "{tag}: row count");
    for (j, (g, w)) in got.iter().zip(want).enumerate() {
        assert!(g.is_finite() && w.is_finite(), "{tag} row {j}: non-finite {g} vs {w}");
        assert_eq!(g.to_bits(), w.to_bits(), "{tag} row {j}: ipred {g} vs sdtab IPRED {w}");
    }
}

/// Every fitted subject's simulated IPRED is its sdtab IPRED, bit for bit.
fn assert_every_subject_matches(fit: &FitResult, out: &SimulationOutput) {
    for s in &fit.subjects {
        assert_bits_eq(&format!("subject {}", s.id), &ipred_of(&out.results, &s.id), &s.ipred);
    }
}

/// No two subjects share an η̂, so a mix-up of subjects cannot pass.
fn assert_distinct_etas(fit: &FitResult) {
    let first: Vec<u64> = fit.subjects.iter().map(|s| s.eta[0].to_bits()).collect();
    for i in 0..first.len() {
        for j in i + 1..first.len() {
            assert_ne!(first[i], first[j], "subjects {i} and {j} share η̂");
        }
    }
}

fn index_of(fit: &FitResult, id: &str) -> usize {
    fit.subjects.iter().position(|s| s.id == id).unwrap()
}

/// T1 (+ step 1's labels). warfarin_iov, the population reversed: every subject's IPRED is
/// its sdtab IPRED, bit for bit. Dies when η̂ is looked up by position instead of ID, when
/// κ̂ is ignored (drawn: up to 101% off, measured), or when η is drawn.
#[test]
fn t1_iov_subjects_at_their_ebes_reproduce_the_sdtab() {
    let (model, pop) = iov_case();
    let fit = fitted(&model, &pop);
    assert_distinct_etas(&fit);
    assert_eq!(fit.ebe_kappa_occasions, vec![vec![1u32, 2]; pop.subjects.len()]);
    let out = at_ebes(&model, &reversed(&pop), &fit, 1, 1).unwrap();
    assert_eq!(out.results.len(), 220);
    assert_every_subject_matches(&fit, &out);
}

/// T2. The simulated design keeps only occasion 2 of subject 1, so its first (and only)
/// occasion group is label 2: κ̂ keyed by position would hand it the κ̂ of occasion 1. Its
/// rows are no longer the sdtab's (the occasion-1 dose is gone), so the oracle is the
/// predictor the sdtab agrees with (T1), at η̂ and κ̂ of label 2. Every other subject is
/// the sdtab's.
#[test]
fn t2_kappa_is_keyed_by_label_not_position() {
    let (model, pop) = iov_case();
    let fit = fitted(&model, &pop);
    let i = index_of(&fit, "1");
    let kappas = &fit.ebe_kappas[i];
    assert_ne!(kappas[0][0].to_bits(), kappas[1][0].to_bits(), "κ̂ of occasions 1 and 2 differ");
    let design = read_iov(iov_csv(|f| !(f[0] == "1" && f[8] == "1"), &[]));
    let out = at_ebes(&model, &design, &fit, 1, 1).unwrap();
    let s1 = design.subjects.iter().find(|s| s.id == "1").unwrap();
    let theta = fitted_params_from_result(&fit, &model).unwrap().theta;
    let kappa_2 = vec![kappas[1].as_slice().to_vec()];
    let want =
        ferx_core::pk::predict_iov(&model, s1, &theta, fit.subjects[i].eta.as_slice(), &kappa_2);
    assert_eq!(want.len(), 11, "occasion 2's observations");
    assert_bits_eq("subject 1, occasion 2 only", &ipred_of(&out.results, "1"), &want);
    for s in fit.subjects.iter().filter(|s| s.id != "1") {
        assert_bits_eq(&format!("subject {}", s.id), &ipred_of(&out.results, &s.id), &s.ipred);
    }
}

/// T3. Subject 1 gets an extra dose at t = 60 under its own occasion, label 7, ahead of
/// its observations at 72 h and later (label 1): a dose-only occasion, which
/// `iov_occasion_groups` puts last, after the observed labels 1 and 2. Its κ̂ is informed
/// (the interval that ends at the dose runs under it). Dies when the labels are built from
/// observation occasions only (ferx-r's rule): κ̂ of label 7 is then lost and drawn.
#[test]
fn t3_a_dose_only_occasion_is_labelled_last() {
    let pop = read_iov(iov_csv(|_| true, &["1,60,.,1,100.0,1,0,1,7"]));
    let (model, _) = iov_case();
    let fit = fitted(&model, &pop);
    let i = index_of(&fit, "1");
    assert_eq!(fit.ebe_kappa_occasions[i], vec![1, 2, 7]);
    assert!(fit.ebe_kappas[i][2][0].is_finite() && fit.ebe_kappas[i][2][0] != 0.0, "informed");
    let out = at_ebes(&model, &reversed(&pop), &fit, 1, 1).unwrap();
    assert_every_subject_matches(&fit, &out);
}

/// T4. A time-varying covariate (WT steps twice per subject), analytic and its `[odes]`
/// twin: the IPRED is the sdtab's, 72/72 each. Dies when η is drawn, or when the WT
/// snapshot is dropped.
#[test]
fn t4_time_varying_covariate_analytic_and_ode() {
    for (engine, src) in [("analytic", TV.to_string()), ("ode", tv_ode())] {
        let model = parse_full_model(&src).unwrap().model;
        let (_, pop) = tv_case();
        let fit = fitted(&model, &pop);
        assert_distinct_etas(&fit);
        let out = at_ebes(&model, &reversed(&pop), &fit, 1, 1).unwrap();
        assert_eq!(out.results.len(), 72, "{engine}");
        assert_every_subject_matches(&fit, &out);
    }
}

/// T5. Subject 1 gains a new occasion (label 9) after its fitted ones: labels 1 and 2 are
/// simulated at κ̂, bit for bit; label 9 draws its κ, so it is nonzero and differs between
/// seeds. Dies when a new label gets κ = 0 instead of a draw.
#[test]
fn t5_a_new_occasion_draws_its_kappa() {
    let (model, pop) = iov_case();
    let fit = fitted(&model, &pop);
    let extra = [
        "1,240,.,1,100.0,1,0,1,9",
        "1,241,.,0,.,1,0,0,9",
        "1,244,.,0,.,1,0,0,9",
        "1,264,.,0,.,1,0,0,9",
    ];
    let design = read_iov(iov_csv(|_| true, &extra));
    let kappa_hat = &fit.ebe_kappas[index_of(&fit, "1")];
    let mut new_kappa = Vec::new();
    for seed in [1, 2] {
        let out = at_ebes(&model, &design, &fit, 1, seed).unwrap();
        let row = out.parameters.rows.iter().find(|r| r.id == "1").unwrap();
        assert_eq!(row.kappas.len(), 3, "groups 1, 2, 9");
        for k in 0..2 {
            assert_eq!(row.kappas[k][0].to_bits(), kappa_hat[k][0].to_bits(), "label {}", k + 1);
        }
        assert!(row.kappas[2][0].is_finite() && row.kappas[2][0] != 0.0, "label 9 is drawn");
        new_kappa.push(row.kappas[2][0].to_bits());
    }
    assert_ne!(new_kappa[0], new_kappa[1], "label 9's κ is a draw, so it moves with the seed");
}

/// warfarin_iov fitted under `iov_occasion = dose`, its data read with the `OCC` column
/// as a plain column: the per-dose labels the fit derives are 0-based, `[0, 1]`.
fn per_dose_fit() -> (CompiledModel, Population, FitResult) {
    let src = std::fs::read_to_string("examples/warfarin_iov.ferx").unwrap();
    let src = src.replace("iov_column = OCC", "iov_occasion = dose");
    let parsed = parse_full_model(&src).unwrap();
    let pop = read_nonmem_csv(Path::new("data/warfarin_iov.csv"), None, None).unwrap();
    let opts = FitOptions {
        outer_maxiter: 2,
        run_covariance_step: false,
        verbose: false,
        ..parsed.fit_options.clone()
    };
    let model = parsed.model;
    let fit = fit(&model, &pop, &model.default_params, &opts).expect("quick fit");
    assert_eq!(
        fit.ebe_kappa_occasions,
        vec![vec![0u32, 1]; pop.subjects.len()],
        "per-dose labels are 0-based"
    );
    (model, pop, fit)
}

/// T6. `iov_occasion = dose`: the labels are derived, so κ̂ must be matched on the derived
/// population. Dies when the supplied random effects are resolved before
/// `with_derived_occasions`.
#[test]
fn t6_derived_occasions_match_their_kappa() {
    let (model, pop, fit) = per_dose_fit();
    let out = at_ebes(&model, &reversed(&pop), &fit, 1, 1).unwrap();
    assert_every_subject_matches(&fit, &out);
}

/// The worst `|r − σ·z|` over every row, relative to `max(σ, |r|)`, where
/// `r = (DV − IPRED)/IPRED` (proportional error) and `z` is the seed's normal stream from
/// its first draw: how far the run's residuals are from "no draw but the residual".
fn residual_stream_gap(out: &SimulationOutput, seed: u64) -> f64 {
    use rand::{RngExt, SeedableRng};
    let mut rng = rand::rngs::StdRng::seed_from_u64(seed);
    let normal = ferx_model::dist::StandardNormal;
    let z: Vec<f64> = out.results.iter().map(|_| rng.sample(normal)).collect();
    let ratio: Vec<f64> =
        out.results.iter().map(|r| (r.outcome.continuous_value() - r.ipred) / r.ipred).collect();
    let sigma = ratio[0] / z[0];
    assert!(sigma.is_finite() && sigma > 0.0, "σ = {sigma}");
    let mut worst = 0.0_f64;
    for (k, (r, zk)) in ratio.iter().zip(&z).enumerate() {
        let gap = (r - sigma * zk).abs() / sigma.max(r.abs());
        assert!(gap.is_finite(), "row {k}: {r} vs σ·z {}", sigma * zk);
        worst = worst.max(gap); // nan-ok: finite asserted above
    }
    worst
}

/// Bound on [`residual_stream_gap`] for a run that draws nothing but the residual. Measured
/// worst (macOS arm64): 1.2e-14 on T9 (TV), 7.5e-16 on T9b (IOV); the bound leaves ~80x
/// headroom. A run one normal out of step lands near 1.
const RESIDUAL_BOUND: f64 = 1e-12;

/// T9. The RNG contract: a supplied subject draws no η normals, so a seeded run repeats
/// itself, its replicates share IPRED, and its residuals are the seed's normal stream from
/// the first draw. Dies when the η normals are still drawn (and discarded): the residuals
/// then start two normals per subject late.
#[test]
fn t9_supplied_eta_draws_no_eta_normals() {
    let model = parse_full_model(TV).unwrap().model;
    let (_, pop) = tv_case();
    let fit = fitted(&model, &pop);
    let a = at_ebes(&model, &pop, &fit, 3, 7).unwrap();
    let b = at_ebes(&model, &pop, &fit, 3, 7).unwrap();
    assert_eq!(stream_hash(&a.results), stream_hash(&b.results), "a seeded run repeats");
    let rep = |sim: usize| -> Vec<&SimulationResult> {
        a.results.iter().filter(|r| r.sim == sim).collect()
    };
    for sim in [2, 3] {
        for (x, y) in rep(1).iter().zip(rep(sim)) {
            assert_eq!(x.ipred.to_bits(), y.ipred.to_bits(), "replicates share IPRED");
            assert_ne!(x.outcome.continuous_value(), y.outcome.continuous_value(), "DV redrawn");
        }
    }
    let gap = residual_stream_gap(&a, 7);
    eprintln!("T9 tv residual gap = {gap:e}");
    assert!(gap <= RESIDUAL_BOUND, "residuals are not the seed's stream: {gap:e}");
}

/// T9b, the κ half of the RNG contract (review r1 #2): on warfarin_iov every occasion has a
/// supplied κ̂, so no κ normal is drawn either and the residuals are the seed's stream from
/// the first draw. Dies when `draw_given` draws (and discards) a normal per supplied group.
#[test]
fn t9b_supplied_kappa_draws_no_kappa_normals() {
    let (model, pop) = iov_case();
    let fit = fitted(&model, &pop);
    let out = at_ebes(&model, &pop, &fit, 2, 11).unwrap();
    let gap = residual_stream_gap(&out, 11);
    eprintln!("T9b iov residual gap = {gap:e}");
    assert!(gap <= RESIDUAL_BOUND, "residuals are not the seed's stream: {gap:e}");
}

/// R10 (review r1 #1). κ̂ from a fit under `iov_occasion = dose`, simulated without the
/// fit's rule: the run would key κ̂ by the column's labels (1, 2) instead of the per-dose
/// ones (0, 1) — measured 220/220 rows off the sdtab, worst relative error 1.146, with no
/// warning. Refused, naming both rules; passing the fit's rule is accepted (T6).
#[test]
fn r10_a_kappa_hat_needs_the_fits_occasion_rule() {
    let (model, _, fit) = per_dose_fit();
    let params = fitted_params_from_result(&fit, &model).unwrap();
    let etas = SuppliedEtas::from_fit(&fit, &model).unwrap();
    // The `OCC` column read as occasion labels, so a run without the rule keeps them.
    let pop = read_iov(Path::new("data/warfarin_iov.csv"));
    let o = SimulateOptions { seed: Some(1), ..Default::default() };
    let msg = refusal(simulate_at_etas_diag(&model, &pop, &params, &etas, 1, &o));
    assert!(
        msg.contains("`iov_occasion = dose`") && msg.contains("`iov_occasion = column`"),
        "{msg}"
    );
    assert!(msg.contains("`FitResult::iov_occasion`"), "{msg}");
    let out = simulate_at_etas_diag(&model, &pop, &params, &etas, 1, &opts_for(&fit, 1)).unwrap();
    assert_every_subject_matches(&fit, &out);
}

// ── Refusals (E_SUPPLIED_ETAS), each with its nearest accepted input ──────────────────

fn refusal(r: Result<SimulationOutput, EngineError>) -> String {
    let e = r.expect_err("refused");
    assert_eq!(e.code(), Some("E_SUPPLIED_ETAS"), "{e}");
    e.to_string()
}

/// η rows of zeros for every subject of `pop`, named `names`.
fn zero_etas(pop: &Population, names: &[&str]) -> SuppliedEtas {
    SuppliedEtas::from_table(
        pop.subjects.iter().map(|s| s.id.clone()).collect(),
        names.iter().map(|s| s.to_string()).collect(),
        vec![vec![0.0; names.len()]; pop.subjects.len()],
    )
    .unwrap()
}

const MIXTURE: &str = r#"
[parameters]
  theta TVCL1(0.2, 0.001, 10.0)
  theta TVCL2(0.4, 0.001, 10.0)
  theta TVV(10.0, 0.1, 500.0)
  theta MIXL(0.0, -10.0, 10.0)
  omega ETA_CL ~ 0.09
  sigma PROP_ERR ~ 0.2 (sd)
[mixture]
  nsub = 2
  logit(1) = MIXL
[individual_parameters]
  CL = if (MIXNUM == 1) TVCL1 * exp(ETA_CL) else TVCL2 * exp(ETA_CL)
  V  = TVV
[structural_model]
  pk one_cpt_iv(cl=CL, v=V)
[error_model]
  DV ~ proportional(PROP_ERR)
"#;

/// The mixture model without its `[mixture]` block: CL from class 1.
const NO_MIXTURE: &str = r#"
[parameters]
  theta TVCL1(0.2, 0.001, 10.0)
  theta TVV(10.0, 0.1, 500.0)
  omega ETA_CL ~ 0.09
  sigma PROP_ERR ~ 0.2 (sd)
[individual_parameters]
  CL = TVCL1 * exp(ETA_CL)
  V  = TVV
[structural_model]
  pk one_cpt_iv(cl=CL, v=V)
[error_model]
  DV ~ proportional(PROP_ERR)
"#;

/// R1. A `[mixture]` model: the η̂ belong to each subject's own class, and the simulation
/// draws the class. Not the adaptive run's wording. Nearest accepted: no classes.
#[test]
fn r1_mixture_model_is_refused() {
    let (_, pop) = tv_case();
    let o = SimulateOptions::default();
    let etas = zero_etas(&pop, &["ETA_CL"]);
    let model = parse_full_model(MIXTURE).unwrap().model;
    let msg = refusal(simulate_at_etas_diag(&model, &pop, &model.default_params, &etas, 1, &o));
    assert!(
        msg.contains("[mixture]") && msg.contains("simulate_at_etas_diag` draws each"),
        "{msg}"
    );
    assert!(!msg.contains("adaptive run"), "{msg}");
    let plain = parse_full_model(NO_MIXTURE).unwrap().model;
    simulate_at_etas_diag(&plain, &pop, &plain.default_params, &etas, 1, &o)
        .expect("a model without classes simulates");
}

/// R2 (and "no κ model: no κ text"). η names that are not the model's: both lists named.
#[test]
fn r2_eta_names_must_be_the_models() {
    let (model, pop) = tv_case();
    let o = SimulateOptions::default();
    let p = &model.default_params;
    let swapped = zero_etas(&pop, &["ETA_V", "ETA_CL"]);
    let msg = refusal(simulate_at_etas_diag(&model, &pop, p, &swapped, 1, &o));
    assert!(msg.contains("[ETA_V, ETA_CL]") && msg.contains("[ETA_CL, ETA_V]"), "{msg}");
    assert!(!msg.contains('κ'), "{msg}");
    simulate_at_etas_diag(&model, &pop, p, &zero_etas(&pop, &["ETA_CL", "ETA_V"]), 1, &o).unwrap();
}

/// R3. A population subject without an η row: its count and ID; no draw policy named.
#[test]
fn r3_a_subject_without_eta_is_refused() {
    let (model, pop) = tv_case();
    let o = SimulateOptions::default();
    let p = &model.default_params;
    let mut fewer = pop.clone();
    let dropped = fewer.subjects.remove(0);
    let etas = zero_etas(&fewer, &["ETA_CL", "ETA_V"]);
    let msg = refusal(simulate_at_etas_diag(&model, &pop, p, &etas, 1, &o));
    assert!(msg.contains("1 subject(s) in the population have no supplied η"), "{msg}");
    assert!(msg.contains(&format!("'{}'", dropped.id)), "{msg}");
    assert!(msg.contains("Supply their η, or drop them from the population"), "{msg}");
    assert!(!msg.contains("UnmatchedSubjects"), "{msg}");
    simulate_at_etas_diag(&model, &fewer, p, &etas, 1, &o).expect("dropped from the population");
}

/// R4. `match_method` reassigns drawn η: an alternative to supplied η.
#[test]
fn r4_match_method_is_refused() {
    let (model, pop) = tv_case();
    let etas = zero_etas(&pop, &["ETA_CL", "ETA_V"]);
    let p = &model.default_params;
    let o = SimulateOptions {
        match_method: Some(ferx_core::MatchMethod::Optimal),
        ..Default::default()
    };
    let msg = refusal(simulate_at_etas_diag(&model, &pop, p, &etas, 1, &o));
    assert!(msg.contains("match_method") && msg.contains("drawn η"), "{msg}");
    simulate_at_etas_diag(&model, &pop, p, &etas, 1, &SimulateOptions::default()).unwrap();
}

/// R5. κ names that are not the model's: both lists, and nothing about η.
#[test]
fn r5_kappa_names_must_be_the_models() {
    let (model, pop) = iov_case();
    let o = SimulateOptions::default();
    let p = &model.default_params;
    let ids: Vec<String> = pop.subjects.iter().map(|s| s.id.clone()).collect();
    let with = |name: &str| {
        zero_etas(&pop, &["ETA_CL", "ETA_V", "ETA_KA"])
            .with_kappas(
                ids.clone(),
                vec![1; ids.len()],
                vec![name.into()],
                vec![vec![0.0]; ids.len()],
            )
            .unwrap()
    };
    let msg = refusal(simulate_at_etas_diag(&model, &pop, p, &with("KAPPA_V"), 1, &o));
    assert!(msg.contains("[KAPPA_V]") && msg.contains("[KAPPA_CL]"), "{msg}");
    assert!(!msg.contains("ETA_"), "{msg}");
    simulate_at_etas_diag(&model, &pop, p, &with("KAPPA_CL"), 1, &o).unwrap();
}

/// R6. A fit's κ̂ without labels (a `.fitrx` written before #3424): refused, never drawn.
#[test]
fn r6_unlabelled_kappa_hat_is_refused() {
    let (model, pop) = iov_case();
    let mut fit = fitted(&model, &pop);
    at_ebes(&model, &pop, &fit, 1, 1).expect("labelled κ̂ simulate");
    fit.ebe_kappa_occasions.clear();
    let msg = refusal(at_ebes(&model, &pop, &fit, 1, 1));
    assert!(msg.contains("carries no occasion labels") && msg.contains("with_kappas"), "{msg}");
}

/// R7. Supplied κ on a model with nested levels: not yet; η alone simulates.
#[test]
fn r7_kappa_on_nested_levels_is_refused() {
    let model = parse_full_model(
        "[parameters]\n  theta TVB(10.0)\n  omega ETA ~ 0.09\n  level STUDY by STUDY in ID\n  \
         level ARM by ARM in STUDY\n  kappa K ~ 4.0 at STUDY\n  sigma ADD ~ 0.25\n\
         [individual_parameters]\n  B = TVB * exp(ETA) + K\n[structural_model]\n  y = B\n\
         [error_model]\n  DV ~ additive(ADD)\n",
    )
    .unwrap()
    .model;
    let study = || -> HashMap<String, f64> {
        [("STUDY".to_string(), 1.0), ("ARM".to_string(), 1.0)].into_iter().collect()
    };
    let subject = |id: &str| Subject {
        id: id.into(),
        obs_times: vec![1.0, 2.0],
        observations: vec![f64::NAN; 2],
        obs_cmts: vec![1; 2],
        cens: vec![0; 2],
        covariates: study(),
        obs_covariates: vec![study(); 2],
        ..Default::default()
    };
    let pop = Population {
        subjects: vec![subject("1"), subject("2")],
        covariate_names: vec!["STUDY".into(), "ARM".into()],
        dv_column: "DV".into(),
        input_columns: Vec::new(),
        exclusions: None,
        warnings: Vec::new(),
    };
    let o = SimulateOptions::default();
    let p = &model.default_params;
    let etas = zero_etas(&pop, &["ETA"]);
    let with = etas
        .clone()
        .with_kappas(vec!["1".into(), "2".into()], vec![1, 1], vec!["K".into()], vec![vec![0.0]; 2])
        .unwrap();
    let msg = refusal(simulate_at_etas_diag(&model, &pop, p, &with, 1, &o));
    assert!(msg.contains("nested levels"), "{msg}");
    simulate_at_etas_diag(&model, &pop, p, &etas, 1, &o).expect("η alone draws every κ");
}

/// R9. An IOV fit's subject without κ̂ (its inner solve failed): refused by name, never
/// drawn; dropping it from the population is accepted.
#[test]
fn r9_a_subject_without_kappa_hat_is_refused() {
    let (model, pop) = iov_case();
    let mut fit = fitted(&model, &pop);
    let id = fit.subjects[3].id.clone();
    fit.ebe_kappas[3].clear();
    fit.ebe_kappa_occasions[3].clear();
    let msg = refusal(at_ebes(&model, &pop, &fit, 1, 1));
    assert!(msg.contains("have no supplied κ") && msg.contains(&format!("'{id}'")), "{msg}");
    assert!(msg.contains("Refit") && msg.contains("drop them from the population"), "{msg}");
    let mut without = pop.clone();
    without.subjects.retain(|s| s.id != id);
    at_ebes(&model, &without, &fit, 1, 1).expect("the subject dropped");
}
