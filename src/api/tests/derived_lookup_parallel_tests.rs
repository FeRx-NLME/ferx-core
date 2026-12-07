//! #3458: post-fit `[derived]` columns are bit-identical to the per-call variable map
//! they used to be evaluated through, end to end and in subject order.

use super::*;
use nalgebra::{DMatrix, DVector};

/// One-compartment oral, `WT` on CL and V, and one `[derived]` column per read path:
/// an individual parameter and a covariate by alias, compartment states (one out of
/// range), the built-ins, dense aggregates with and without a filter, an observation
/// aggregate, and dense and fixed-interval integrals over an earlier column.
const MODEL: &str = r"
[parameters]
  theta TVCL(0.2, 0.001, 10.0)
  theta TVV(10.0, 0.1, 500.0)
  theta TVKA(1.5, 0.01, 50.0)
  omega ETA_CL ~ 0.09
  omega ETA_V  ~ 0.04
  omega ETA_KA ~ 0.30
  sigma PROP_ERR ~ 0.02 (sd)

[individual_parameters]
  CL = TVCL * (WT/70)^0.75 * exp(ETA_CL)
  V  = TVV * (WT/70) * exp(ETA_V)
  KA = TVKA * exp(ETA_KA)

[structural_model]
  pk one_cpt_oral(cl=CL, v=V, ka=KA)

[error_model]
  DV ~ proportional(PROP_ERR)

[derived]
  KE = CL / V
  KEW = ke * wt
  A0 = compartments[0]
  A5 = compartments[5]
  LOW = time + tad + ipred
  CMAX = max(IPRED, step = 0.5)
  CMAXF = max(ipred * kew, TIME < 24, step = 0.5)
  CMAXU = max(ipred * kew, step = 0.5)
  TMX = tmax(IPRED, step = 0.5)
  CMINO = min(IPRED, TAD > 2)
  AUC = integral(IPRED, window = 12, anchor = 0, step = 0.05)
  AUCK = integral(KEW * IPRED, from = 0, to = 48)
  kel = CL / V
  KEL2 = KEL * 2
";

const WTS: [f64; 6] = [55.0, 62.5, 70.0, 78.0, 86.5, 95.0];

/// Six subjects (enough to split across workers), 100 mg q12h with residual drug
/// at every observation; subject 4 has a second session after an `EVID = 4` reset.
fn population() -> crate::types::Population {
    use std::io::Write;
    let mut csv = String::from("ID,TIME,DV,AMT,EVID,CMT,WT\n");
    for (i, wt) in WTS.iter().enumerate() {
        let id = i + 1;
        for d in 0..4 {
            csv.push_str(&format!("{id},{},0,100,1,1,{wt}\n", 12 * d));
        }
        for t in [1.0, 4.0, 13.0, 26.5, 37.0, 47.0] {
            csv.push_str(&format!("{id},{t},1.0,0,0,1,{wt}\n"));
        }
        if id == 4 {
            csv.push_str(&format!("{id},60,0,100,4,1,{wt}\n"));
            for t in [61.0, 64.0, 70.0] {
                csv.push_str(&format!("{id},{t},1.0,0,0,1,{wt}\n"));
            }
        }
    }
    let mut f = tempfile::NamedTempFile::new().unwrap();
    f.write_all(csv.as_bytes()).unwrap();
    crate::read_nonmem_csv(f.path(), None, None).unwrap()
}

/// `DERIVED_REFERENCE_MAP` on for this thread until dropped, so a panic in the reference
/// run cannot leave a cached pool thread on the map.
struct ReferenceMapOn;

impl ReferenceMapOn {
    fn enter() -> Self {
        crate::parser::model_parser::DERIVED_REFERENCE_MAP.with(|m| m.set(true));
        ReferenceMapOn
    }
}

impl Drop for ReferenceMapOn {
    fn drop(&mut self) {
        crate::parser::model_parser::DERIVED_REFERENCE_MAP.with(|m| m.set(false));
    }
}

fn column<'a>(sr: &'a SubjectResult, name: &str) -> &'a [f64] {
    &sr.extra_columns.iter().find(|(n, _)| n == name).unwrap_or_else(|| panic!("{name}")).1
}

/// The production `[derived]` lookup and per-subject loop give the same columns, bit
/// for bit and in subject order, as the per-call map (#3458). The reference runs on a
/// 1-worker pool with the closures switched to the map, and the hook's call count
/// shows it ran there and not in the production run. The production side runs from
/// this plain test thread, so the engine-pool wrapper is exercised; no test pins it,
/// since a bare `par::map` gives the same values on the global pool.
///
/// Mutations, each reddening this test: M1–M3 of the lookup (see
/// `derived_lookup_matches_the_per_call_map`; this fixture has no stateless subject
/// for M4 and no column shadowing a covariate for M5, which T1 covers); M11 results
/// written back in reverse subject order; M12 `per_obs_tad` left unassigned; the
/// reference hook never firing (both sides production).
#[test]
fn derived_columns_match_the_per_call_map_in_subject_order() {
    let model = crate::parser::model_parser::parse_model_string(MODEL).unwrap();
    let population = population();
    let params = &model.default_params;
    let n = population.subjects.len();
    let eta_hats: Vec<DVector<f64>> = (0..n)
        .map(|i| {
            DVector::from_vec(vec![0.1 * i as f64 - 0.2, 0.05 - 0.02 * i as f64, 0.03 * i as f64])
        })
        .collect();
    let h_matrices: Vec<DMatrix<f64>> =
        population.subjects.iter().map(|s| DMatrix::zeros(s.obs_times.len(), 3)).collect();
    let kappas: Vec<Vec<DVector<f64>>> = vec![vec![]; n];
    let (base, _) = compute_subject_results(
        &model,
        &population,
        params,
        &eta_hats,
        &h_matrices,
        &kappas,
        true,
        None,
        None,
        false,
    );
    let run = |subjects: &mut [SubjectResult]| {
        compute_extra_output_columns(
            &model,
            &population,
            &population,
            &params.theta,
            &kappas,
            subjects,
            None,
        )
    };

    use crate::parser::model_parser::DERIVED_REFERENCE_CALLS;
    use std::sync::atomic::Ordering::Relaxed;
    let calls_before = DERIVED_REFERENCE_CALLS.load(Relaxed);
    let mut reference = base.clone();
    crate::pool::install_on_pool_sized(1, || {
        let _map = ReferenceMapOn::enter();
        run(&mut reference);
    });
    let calls_reference = DERIVED_REFERENCE_CALLS.load(Relaxed);
    assert!(calls_reference > calls_before, "the reference run evaluates on the map");
    let mut production = base.clone();
    run(&mut production);
    assert_eq!(
        DERIVED_REFERENCE_CALLS.load(Relaxed),
        calls_reference,
        "the production run never takes the map"
    );

    let mut filter_live = false;
    for (si, (r, p)) in reference.iter().zip(&production).enumerate() {
        let names =
            |s: &SubjectResult| s.extra_columns.iter().map(|(n, _)| n.clone()).collect::<Vec<_>>();
        assert_eq!(names(r), names(p), "subject {si}: column order");
        assert!(!r.per_obs_tad.is_empty(), "subject {si}: the reference sets per_obs_tad");
        let bits = |v: &[f64]| v.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
        assert_eq!(bits(&r.per_obs_tad), bits(&p.per_obs_tad), "subject {si}: per_obs_tad");
        for ((name, rv), (_, pv)) in r.extra_columns.iter().zip(&p.extra_columns) {
            assert_eq!(bits(rv), bits(pv), "subject {si}: column {name}: {rv:?} vs {pv:?}");
        }
        // Hand checks, independent of both engines.
        assert!(column(p, "A5").iter().all(|v| v.is_nan()), "subject {si}: A5 is out of range");
        for (kew, ke) in column(p, "KEW").iter().zip(column(p, "KE")) {
            assert!(ke.is_finite() && *ke > 0.0, "subject {si}: KE {ke}");
            assert_eq!(kew.to_bits(), (ke * WTS[si]).to_bits(), "subject {si}: KEW = KE * WT");
        }
        // `KEL` reads the earlier column `kel` through its UPPER spelling.
        for (kel2, ke) in column(p, "KEL2").iter().zip(column(p, "KE")) {
            assert_eq!(kel2.to_bits(), (ke * 2.0).to_bits(), "subject {si}: KEL2 = 2 KE");
        }
        let (f, u) = (column(p, "CMAXF")[0], column(p, "CMAXU")[0]);
        assert!(f.is_finite() && u.is_finite(), "subject {si}: CMAXF {f}, CMAXU {u}");
        filter_live |= f != u;
    }
    assert!(filter_live, "the `TIME < 24` filter must change CMAXF for some subject");
}

/// Each subject's `[derived]` columns are evaluated under its own fitted mixture class
/// when subjects run in parallel (#3458). Classes alternate across six subjects, so a
/// class guard entered once on the calling thread (M13), which the workers never see,
/// or set from one subject for all, gives some subject the wrong `MIXNUM` and `CL`.
#[test]
fn derived_columns_read_each_subjects_own_mixture_class_in_parallel() {
    use std::io::Write;
    // `ONE_CPT_IV_12`: class 1 clears at TVCL1 = 1, class 2 at TVCL2 = 3.
    let src = crate::test_models::ONE_CPT_IV_12.to_string()
        + "\n[derived]\n  MX = MIXNUM\n  CLD = CL\n  CM = max(IPRED * MIXNUM, step = 0.5)\n";
    let model = crate::parser::model_parser::parse_model_string(&src).unwrap();
    let mut csv = String::from("ID,TIME,DV,AMT,EVID,CMT\n");
    for id in 1..=6 {
        csv.push_str(&format!("{id},0,0,100,1,1\n"));
        for t in [0.5, 1.0, 2.0, 4.0] {
            csv.push_str(&format!("{id},{t},1.0,0,0,1\n"));
        }
    }
    let mut f = tempfile::NamedTempFile::new().unwrap();
    f.write_all(csv.as_bytes()).unwrap();
    let population = crate::read_nonmem_csv(f.path(), None, None).unwrap();
    let params = &model.default_params;
    let n = population.subjects.len();
    let mixest: [usize; 6] = [0, 1, 1, 0, 1, 0];
    let eta_hats = vec![DVector::zeros(1); n];
    let h_matrices = vec![DMatrix::zeros(4, 1); n];
    let kappas: Vec<Vec<DVector<f64>>> = vec![vec![]; n];
    let (mut subjects, _) = compute_subject_results(
        &model,
        &population,
        params,
        &eta_hats,
        &h_matrices,
        &kappas,
        true,
        Some(&mixest),
        None,
        false,
    );
    compute_extra_output_columns(
        &model,
        &population,
        &population,
        &params.theta,
        &kappas,
        &mut subjects,
        Some(&mixest),
    );
    for (si, sr) in subjects.iter().enumerate() {
        let class = (mixest[si] + 1) as f64;
        let cl = if mixest[si] == 0 { 1.0 } else { 3.0 };
        assert!(column(sr, "MX").iter().all(|&v| v == class), "subject {si}: MIXNUM {class}");
        assert!(column(sr, "CLD").iter().all(|&v| v == cl), "subject {si}: CL {cl}");
        // The dense grid starts at the dose, where C = 100 / 10: max = 10 * class.
        let got = column(sr, "CM")[0];
        assert!((got - 10.0 * class).abs() < 1e-9, "subject {si}: CM {got} vs {}", 10.0 * class);
    }
}
