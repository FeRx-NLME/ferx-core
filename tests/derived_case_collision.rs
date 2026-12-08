//! #3474: names of one source that differ only in case (data columns `WT` and `wt`,
//! individual parameters `CL` and `cl`, `[derived]` columns `Y` and `y`) each read
//! their own spelling in a `[derived]` expression, on every row of every subject.
//! Before, the winner was a `HashMap`'s iteration order, reseeded per map, so the
//! column changed between subjects, rows and processes.
//!
//! Tier 2: `maxiter = 0`. The oracle is the data value itself (70 vs 80); NONMEM has
//! no case-folded name map, so there is no NONMEM anchor. 16 subjects give 16
//! independent map seeds (more for the per-row maps), so the old last-match lookup
//! passes a column with probability at most 2⁻¹⁵. The deterministic witness is the
//! unit test `derived_lookup_exact_spelling_wins_on_every_iteration_order`; this
//! file checks the wiring through `fit_from_files` → `fit_inner` →
//! `compute_extra_output_columns`, and the refusal of a read no key spells.

use ferx_core::{fit_from_files, parse_full_model_file, FitResult};
use tempfile::TempDir;

const HEAD: &str =
    "[parameters]\n  theta TVCL(0.2, 0.001, 10.0)\n  theta TVV(10.0, 0.1, 500.0)\n  \
                    theta TVKA(1.5, 0.01, 50.0)\n  omega ETA_CL ~ 0.09\n  \
                    sigma PROP_ERR ~ 0.02 (sd)\n";
const IP: &str = "[individual_parameters]\n  CL = TVCL * exp(ETA_CL)\n  V  = TVV\n  KA = TVKA\n";
const SM: &str = "[structural_model]\n  pk one_cpt_oral(cl=CL, v=V, ka=KA)\n\
                  [error_model]\n  DV ~ proportional(PROP_ERR)\n\
                  [fit_options]\n  method = foce\n  maxiter = 0\n  covariance = false\n";

/// 16 subjects, one dose and two observations each, with columns `h1 = 70`, `h2 = 80`.
fn data(h1: &str, h2: &str) -> String {
    let mut s = format!("ID,TIME,DV,EVID,AMT,CMT,MDV,{h1},{h2}\n");
    for id in 1..=16 {
        s.push_str(&format!("{id},0,.,1,100,1,1,70,80\n"));
        s.push_str(&format!("{id},1,5.0,0,.,1,0,70,80\n"));
        s.push_str(&format!("{id},4,8.0,0,.,1,0,70,80\n"));
    }
    s
}

fn fit(model: &str, data: &str) -> Result<FitResult, String> {
    let dir = TempDir::new().unwrap();
    let (m, d) = (dir.path().join("m.ferx"), dir.path().join("d.csv"));
    std::fs::write(&m, model).unwrap();
    std::fs::write(&d, data).unwrap();
    let opts = parse_full_model_file(&m)?.fit_options;
    fit_from_files(m.to_str().unwrap(), Some(d.to_str().unwrap()), None, Some(opts))
        .map_err(|e| e.to_string())
}

/// Every value of `[derived]` column `name`, over all rows of all subjects.
fn column(fit: &FitResult, name: &str) -> Vec<f64> {
    assert_eq!(fit.subjects.len(), 16);
    fit.subjects
        .iter()
        .flat_map(|s| {
            let (_, v) = s.extra_columns.iter().find(|(k, _)| k == name).expect(name);
            assert_eq!(v.len(), 2, "{name}: one value per observation row");
            v.clone()
        })
        .collect()
}

fn assert_all(fit: &FitResult, name: &str, want: f64) {
    let v = column(fit, name);
    assert!(v.iter().all(|&x| x == want), "`{name}` must be {want} on every row: {v:?}");
}

#[test]
fn case_colliding_names_read_their_own_spelling() {
    // c1b: data columns.
    let base = format!("{HEAD}{IP}{SM}");
    let r = fit(&format!("{base}[derived]\n  Y = WT\n  Z = wt\n"), &data("WT", "wt")).unwrap();
    assert_all(&r, "Y", 70.0);
    assert_all(&r, "Z", 80.0);

    // c2: individual parameters (`cl = 2 * TVCL` = 0.4; `CL` carries the ETA).
    let ip2 = "[individual_parameters]\n  CL = TVCL * exp(ETA_CL)\n  cl = 2 * TVCL\n  \
               V  = TVV\n  KA = TVKA\n";
    let r =
        fit(&format!("{HEAD}{ip2}{SM}[derived]\n  Y = CL\n  Z = cl\n"), &data("A1", "A2")).unwrap();
    assert_all(&r, "Z", 0.4);
    for (s, y) in r.subjects.iter().zip(column(&r, "Y").chunks(2)) {
        let cl = 0.2 * s.eta[0].exp();
        assert!(y.iter().all(|&v| (v - cl).abs() <= 1e-12 * cl), "`Y` reads `CL` {cl}: {y:?}");
    }

    // c3: earlier `[derived]` columns.
    let r =
        fit(&format!("{base}[derived]\n  Y = 1\n  y = 2\n  Z = Y\n  Q = y\n"), &data("A1", "A2"))
            .unwrap();
    assert_all(&r, "Z", 1.0);
    assert_all(&r, "Q", 2.0);
}

/// c1d: data columns `Wt` and `wT`, read as `WT`, which spells neither: refused
/// before the fit runs, where it would otherwise read `NaN`.
#[test]
fn a_read_no_column_spells_is_refused_before_the_fit() {
    let model = format!(
        "{HEAD}{IP}{SM}[covariates]\n  Wt continuous\n  wT continuous\n[derived]\n  Y = WT\n"
    );
    let err = fit(&model, &data("Wt", "wT")).err().expect("refused");
    assert!(
        err.contains(
            "[derived] reads `WT` at subject `1`, which matches the data columns `Wt` and `wT`"
        ),
        "{err}"
    );
}
