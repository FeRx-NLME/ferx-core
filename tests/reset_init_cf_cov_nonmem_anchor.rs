//! NONMEM anchor for the closed-form `[initial_conditions]` re-seed at a reset (#3304): the
//! re-seeded amount and its decay read the **reset row's** `$PK` inputs.
//!
//! `nonmem_anchor/reset_init_cf_cov.ctl`: ADVAN1, 30 subjects, `A_0(1) = TVBASE·(WT/70)·V` and
//! `CL ~ WT`, IV 100 at 0, 24, an `EVID=4` reset with a dose at 48 and a dose at 72. `WT` is
//! subject-specific before the reset and 1.6× that on the reset row and after, so the period-2
//! baseline's amount (through `WT`) and its decay (through `CL`) both read the step. A FOCEI fit
//! (`METHOD=1 INTER`) by NONMEM 7.6.0 on data it simulated itself (seed 3304, the same model at
//! `TVCL 2, TVV 20, TVBASE 3`); numbers in `nonmem_anchor/results/reset_init_cf_cov.*`. ferx is
//! evaluated once at NONMEM's optimum (`maxiter = 0`) on a closed-form and an `[odes]` twin, which
//! share no solver.
//!
//! Before #3304 the closed form re-seeded from the subject's `t = 0` snapshot (`WT` before the
//! step): `|ΔOFV|` 215.0 against NONMEM (worst relative `IPRED` gap 0.25), while the `[odes]` twin already agreed (#1133).
//!
//! Tier 2: one objective evaluation per twin, no convergence loop.

use std::collections::BTreeMap;
use std::path::PathBuf;

use ferx_core::{fit, prepare_run};

fn anchor(name: &str) -> String {
    let mut p = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    p.push("nonmem_anchor");
    p.push(name);
    p.to_string_lossy().into_owned()
}

fn whitespace_rows(name: &str) -> Vec<Vec<String>> {
    let path = anchor(&format!("results/{name}"));
    std::fs::read_to_string(&path)
        .unwrap_or_else(|e| panic!("{path}: {e}"))
        .lines()
        .map(|l| l.split_whitespace().map(str::to_string).collect())
        .collect()
}

/// `OBJ` on the `.ext`'s `-1000000000` row: `#OBJV` at NONMEM's optimum.
fn nm_ofv() -> f64 {
    let rows = whitespace_rows("reset_init_cf_cov.ext");
    let header = rows.iter().find(|r| r.first().map(String::as_str) == Some("ITERATION")).unwrap();
    let obj = header.iter().position(|h| h == "OBJ").expect("OBJ column");
    let last = rows.iter().find(|r| r.first().map(String::as_str) == Some("-1000000000")).unwrap();
    last[obj].parse().expect("OBJ value")
}

/// NONMEM's `IPRED` at the observation rows (`EVID = 0`) per subject, in file order.
fn nm_ipred() -> BTreeMap<String, Vec<f64>> {
    let rows = whitespace_rows("reset_init_cf_cov.tab");
    let header = rows.iter().find(|r| r.first().map(String::as_str) == Some("ID")).unwrap();
    let at = |label: &str| header.iter().position(|h| h == label).expect(label);
    let (id, evid, ipred) = (at("ID"), at("EVID"), at("IPRED"));
    let mut out: BTreeMap<String, Vec<f64>> = BTreeMap::new();
    for r in rows.iter().filter(|r| r.len() == header.len() && r[0] != "ID") {
        let num = |c: usize| -> f64 { r[c].parse().expect("a .tab number") };
        if num(evid) == 0.0 {
            out.entry(format!("{}", num(id) as i64)).or_default().push(num(ipred));
        }
    }
    out
}

fn assert_matches_nonmem(engine: &str) {
    let run = prepare_run(
        &anchor(&format!("reset_init_cf_cov_{engine}.ferx")),
        Some(&anchor("reset_init_cf_cov.csv")),
    )
    .unwrap_or_else(|e| panic!("{engine}: the anchor model and dataset load: {e}"));
    let r = fit(&run.parsed.model, &run.population, &run.init_params, &run.parsed.fit_options)
        .unwrap_or_else(|e| panic!("{engine}: the evaluation runs: {e}"));
    // The analytic inner gradient must serve every subject: an FD fallback would leave the
    // adjoint's re-seed (`provider::add_closed_form_init_g`) unexercised.
    assert!(
        !r.warnings.iter().any(|w| w.contains("finite-difference inner gradients")),
        "{engine}: a subject fell back to FD inner gradients: {:?}",
        r.warnings
    );
    let want_ofv = nm_ofv();
    let want_ipred = nm_ipred();
    assert_eq!(want_ipred.len(), 30, "thirty subjects in the .tab");
    assert!(r.ofv.is_finite(), "{engine}: OFV {}", r.ofv);
    let d_ofv = (r.ofv - want_ofv).abs();
    let mut worst = 0.0f64;
    let mut n = 0usize;
    for s in &r.subjects {
        let want = &want_ipred[&s.id];
        assert_eq!(s.ipred.len(), want.len(), "{engine}: subject {} observations", s.id);
        for (g, w) in s.ipred.iter().zip(want) {
            assert!(g.is_finite(), "{engine}: subject {} IPRED {g}", s.id);
            worst = worst.max((g - w).abs() / w.abs().max(1e-3)); // nan-ok: g asserted finite above; w is a parsed .tab value
            n += 1;
        }
    }
    assert_eq!(n, 30 * 13);
    eprintln!(
        "{engine}: ferx {:.10} NONMEM {want_ofv:.10} |dOFV| {d_ofv:.3e} worst rel |dIPRED| \
         {worst:.3e} over {n} observations",
        r.ofv
    );
    assert!(d_ofv < OFV_TOL, "{engine}: ferx OFV {} vs NONMEM {want_ofv} (|d| {d_ofv:.3e})", r.ofv);
    assert!(worst < IPRED_TOL, "{engine}: worst relative IPRED gap {worst:.3e}");
}

/// `|ΔOFV|` against NONMEM. Measured on macOS arm64: 3.5e-10 (closed form), 3.4e-10
/// (`[odes]`); the bound is the `param_time_written_nonmem_anchor` family's.
const OFV_TOL: f64 = 2e-7;
/// `|ΔIPRED| / max(|IPRED|, 1e-3)` against NONMEM's full-precision `.tab`. Measured 6.8e-9
/// on both twins (macOS arm64).
const IPRED_TOL: f64 = 1e-6;

#[test]
fn a_reset_row_reseeds_the_closed_form_init_from_its_own_covariates() {
    assert_matches_nonmem("analytic");
    assert_matches_nonmem("ode");
}
