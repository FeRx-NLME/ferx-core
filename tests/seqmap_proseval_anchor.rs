//! SEQMAP's sequential forecasts against NONMEM, via PsN `proseval`.
//!
//! NONMEM has no SEQMAP estimator, but every forecast SEQMAP scores is a MAP fit on the
//! subject's earlier samples — exactly what PsN `proseval` computes with NONMEM
//! (`$EST MAXEVAL=0 POSTHOC` on the data truncated after each sample). This anchor
//! evaluates SEQMAP (`maxiter = 0`) at the published estimates of the Thomson (2009)
//! vancomycin model and compares each forecast with proseval's.
//!
//! Reference: `nonmem_anchor/results/seqmap_vanco_thomson_proseval.csv`, copied from
//! mipdeval's `inst/extdata/vanco_thomson.csv` (PsN proseval output: one block of rows
//! per `OBS` = number of samples used; a sample not yet used is `EVID = 2` and its `IPRED`
//! is the forecast). The data are mipdeval's `nm_vanco.csv`, used as-is: each subject's
//! dose rows carry the *previous* subject's covariates, which NONMEM and ferx both read
//! per record (PKPDsim reads observation rows only — mipdeval's documented 8% gap against
//! this reference).
//!
//! PsN prints 5 significant figures, so agreement can be no better than half a unit in
//! the 5th figure. Measured (macOS arm64 and Linux): every one of the 40 forecasts and 10
//! a-priori predictions lies within **1.00** half-unit of the printed value (the worst,
//! subject 6's t = 55 forecast, 10.947535 against 10.948, sits on the rounding edge; the
//! median relative gap is 8e-6). The bound is 1.25 half-units: a forecast fitted on one
//! sample too many or too few moves by 4–60%, thousands of half-units.

use std::collections::BTreeMap;

const MODEL: &str = "nonmem_anchor/seqmap_vanco_thomson.ferx";
const DATA: &str = "nonmem_anchor/seqmap_vanco_thomson.csv";
const PROSEVAL: &str = "nonmem_anchor/results/seqmap_vanco_thomson_proseval.csv";

/// Half a unit in the 5th significant figure of `v` — PsN's print resolution.
fn half_unit(v: f64) -> f64 {
    0.5 * 10f64.powf(v.abs().log10().floor() - 4.0)
}

struct Row {
    id: String,
    time: f64,
    dv: f64,
    pred: f64,
    ipred: f64,
    evid: u32,
    obs: usize,
}

fn proseval() -> Vec<Row> {
    let text = std::fs::read_to_string(PROSEVAL).expect("reference present");
    let mut lines = text.lines();
    let header: Vec<&str> = lines.next().unwrap().split(',').collect();
    let col = |name: &str| header.iter().position(|h| *h == name).unwrap();
    let (id, time, dv, pred, ipred, evid, obs) = (
        col("ID"),
        col("TIME"),
        col("DV"),
        col("PRED"),
        col("IPRED"),
        col("EVID"),
        col("OBS"),
    );
    lines
        .map(|l| {
            let f: Vec<&str> = l.split(',').collect();
            let num = |i: usize| f[i].parse::<f64>().unwrap();
            Row {
                id: format!("{}", num(id)),
                time: num(time),
                dv: num(dv),
                pred: num(pred),
                ipred: num(ipred),
                evid: num(evid) as u32,
                obs: f[obs].parse().unwrap(),
            }
        })
        .collect()
}

#[test]
fn seqmap_forecasts_match_psn_proseval() {
    let (fit, _) = ferx_core::run_model_with_data(MODEL, Some(DATA)).expect("fit runs");
    let table = fit.seqmap.as_ref().expect("a seqmap fit carries its table");
    let reference = proseval();

    // (id, OBS = k) → the reference rows of that proseval iteration.
    let mut blocks: BTreeMap<(String, usize), Vec<&Row>> = BTreeMap::new();
    for r in &reference {
        blocks.entry((r.id.clone(), r.obs)).or_default().push(r);
    }

    let mut n_forecast = 0;
    let mut n_apriori = 0;
    for s in &table.subjects {
        let id = format!("{}", s.id.parse::<f64>().unwrap());
        for (j, &t) in s.obs_time.iter().enumerate() {
            let got = s.forecast_ipred[j];
            assert!(got.is_finite(), "subject {id} t={t}: forecast {got}");
            let k = s.group[j];
            let want = if k == 1 {
                // The a-priori forecast is the population prediction.
                n_apriori += 1;
                blocks[&(id.clone(), 1)]
                    .iter()
                    .find(|r| r.time == t)
                    .expect("row at t")
                    .pred
            } else {
                // Forecast from k − 1 samples: proseval's iteration OBS = k − 1, where
                // this sample is the first one not yet used.
                n_forecast += 1;
                let r = blocks[&(id.clone(), k - 1)]
                    .iter()
                    .filter(|r| r.evid == 2 && r.dv > 0.0)
                    .min_by(|a, b| a.time.total_cmp(&b.time))
                    .expect("a next sample");
                assert_eq!(
                    r.time,
                    t,
                    "subject {id}: proseval's next sample after {} samples",
                    k - 1
                );
                r.ipred
            };
            let gap = (got - want).abs() / half_unit(want);
            assert!(
                gap <= 1.25,
                "subject {id} t={t} group {k}: ferx {got} vs PsN {want} ({gap:.2} half-units)"
            );
        }
    }
    assert_eq!(
        (n_forecast, n_apriori),
        (40, 10),
        "every reference forecast compared"
    );
}

/// The table's terms are the OFV: a reader adding up `seqmap.csv` gets the fit's number.
#[test]
fn seqmap_table_sums_to_the_reported_ofv() {
    let (fit, _) = ferx_core::run_model_with_data(MODEL, Some(DATA)).expect("fit runs");
    let table = fit.seqmap.as_ref().unwrap();
    let sum: f64 = table.subjects.iter().flat_map(|s| s.ofv_term.iter()).sum();
    assert!(sum.is_finite());
    assert!(
        (sum - fit.ofv).abs() <= 1e-9 * fit.ofv.abs(),
        "{sum} vs {}",
        fit.ofv
    );
    assert_eq!(fit.method, ferx_core::EstimationMethod::SeqMap);
    assert!(fit.covariance_matrix.is_none());
    assert_eq!(
        fit.covariance_status,
        ferx_core::CovarianceStatus::NotRequested,
        "a step that never runs is not a failed one"
    );

    // The standalone post-hoc steps score the FOCE marginal, which SEQMAP did not
    // minimise: both refuse, naming the step.
    let opts = ferx_core::FitOptions::default();
    for (step, err) in [
        (
            "run_covariance",
            ferx_core::run_covariance(&fit, None, None, &opts).err(),
        ),
        ("run_sir", ferx_core::run_sir(&fit, None, None, &opts).err()),
    ] {
        let err = err.unwrap_or_else(|| panic!("{step} ran on a seqmap fit"));
        assert_eq!(err.code(), Some("E_SEQMAP_UNSUPPORTED"), "{step}: {err}");
        let msg = err.to_string();
        assert!(
            msg.contains(&format!("{step} does not apply")),
            "{step}: {msg}"
        );
        assert!(msg.contains("not a likelihood"), "{step}: {msg}");
    }
}
