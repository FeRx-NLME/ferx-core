//! Several records of one subject on one single-event `[event_model]` CMT (#3797).
//!
//! `fit()` scores each record's own `H(TIME) - H(TENTRY)` and `simulate_tte` draws an event
//! time for each record, so records that overlap in time at risk count the hazard more than
//! once. They are refused as `E_TTE_RECORDS`. Records that do not overlap are scored correctly
//! by `fit()` and refused by `simulate()` (`E_TTE_NOT_SIMULATABLE`).
//!
//! The expected objectives are computed here from the closed-form Weibull `H(t) = (t/20)^1.5`,
//! the hand calculation of the issue.
#![cfg(feature = "survival")]

use ferx_core::api::read_population_for;
use ferx_core::parser::model_parser::parse_model_string;
use ferx_core::types::{EventType, ObsRecord, SimOutcome};
use ferx_core::{
    check_model_data, fit, run_covariance, run_sir, simulate_with_options, simulate_with_seed,
    CompiledModel, FitOptions, FitResult, Population, SimulateOptions,
};
use std::io::Write;

const SCALE: f64 = 20.0;
const SHAPE: f64 = 1.5;

const WEIBULL: &str = "[parameters]\n  theta TVSCALE(20.0, 0.1, 500.0)\n  \
    theta TVSHAPE(1.5, 0.1, 10.0)\n\
    [event_model]\n  cmt = 2\n  family = weibull\n  scale = TVSCALE\n  shape = TVSHAPE\n";

const COMPETING: &str = "[parameters]\n  theta LA(0.10, 0.001, 10.0)\n  \
    theta LB(0.06, 0.001, 10.0)\n\
    [event_model a]\n  cmt = 2\n  family = exponential\n  scale = LA\n\
    [event_model b]\n  cmt = 3\n  family = exponential\n  scale = LB\n";

/// A drug-driven hazard: its cumulative hazard is an ODE state, which an EVID=4 row zeroes.
const JOINT: &str = "[parameters]\n  theta TVCL(1.0, 0.01, 100.0)\n  \
    theta TVV(10.0, 0.1, 500.0)\n  theta TVH0(0.03, 1e-5, 10.0)\n  \
    theta TVBETA(0.25, -10.0, 10.0)\n  sigma PROP_ERR ~ 0.05 (sd)\n\
    [individual_parameters]\n  CL = TVCL\n  V = TVV\n  H0 = TVH0\n  BETA = TVBETA\n\
    [structural_model]\n  ode(obs_cmt=central, states=[central])\n\
    [odes]\n  d/dt(central) = -(CL/V) * central\n\
    [scaling]\n  obs_scale = V\n\
    [event_model]\n  cmt = 2\n  hazard = H0 * exp(BETA * (central / V))\n\
    [error_model]\n  DV ~ proportional(PROP_ERR)\n";

fn model(src: &str) -> CompiledModel {
    parse_model_string(src).expect("parse")
}

/// Read `rows` under `header` through the model-aware reader.
fn read(model: &CompiledModel, header: &str, rows: &str) -> Population {
    let mut f = tempfile::Builder::new().suffix(".csv").tempfile().unwrap();
    write!(f, "{header}\n{rows}").unwrap();
    let path = f.path().to_str().unwrap();
    read_population_for(model, &None, path, None, None, None, &[]).expect("read").0
}

/// Event rows `ID,TIME,DV,EVID,CMT,TENTRY`.
fn events(model: &CompiledModel, rows: &str) -> Population {
    read(model, "ID,TIME,DV,EVID,CMT,TENTRY", rows)
}

fn at_initial(model: &CompiledModel, pop: &Population) -> FitResult {
    let opts = FitOptions { outer_maxiter: 0, run_covariance_step: false, ..Default::default() };
    fit(model, pop, &model.default_params, &opts).unwrap_or_else(|e| panic!("fit refused: {e}"))
}

fn cum_hazard(t: f64) -> f64 {
    (t / SCALE).powf(SHAPE)
}

/// `-2 log L` of an event (`true`) or a censoring at `t`, at risk from 0.
fn hand(t: f64, event: bool) -> f64 {
    let log_h = (SHAPE / SCALE * (t / SCALE).powf(SHAPE - 1.0)).ln();
    2.0 * (cum_hazard(t) - if event { log_h } else { 0.0 })
}

fn assert_ofv(got: f64, want: f64, what: &str) {
    assert!((got - want).abs() < 1e-9, "{what}: OFV {got}, by hand {want}");
}

/// The bundled 30-subject data set, `(id, time, event)`.
fn weibull_data() -> Vec<(String, f64, bool)> {
    let text = std::fs::read_to_string("data/tte_weibull.csv").expect("data");
    text.lines()
        .skip(1)
        .map(|l| {
            let c: Vec<&str> = l.split(',').collect();
            (c[0].to_string(), c[1].parse().unwrap(), c[2] == "1")
        })
        .collect()
}

const OVERLAP: &str = "Subject '7': single-event endpoint CMT=2 has records that overlap in time \
    at risk: (0, 10] and (0, 30]. Each record counts the hazard from its TENTRY (0 when absent) \
    to its TIME, so the overlap would count more than once. Keep one record per subject on this \
    CMT, at the event or the last follow-up time, or give each record its own start in TENTRY. \
    If the event can repeat, declare `type = rtte`.";

const START_STOP: &str = "simulation draws one event time per record, but subject '7' has 2 \
    records on single-event endpoint CMT=2, so its event times would be wrong. fit() accepts \
    such start-stop records. To simulate, give the subject one record on this CMT, from its \
    first TENTRY to its last TIME";

/// Subject 6 has one record, subject 7 is the one refused, so the message must name it.
const OVERLAPPING: &str = "6,12,1,0,2,0\n7,10,0,0,2,0\n7,30,1,0,2,0\n";
const SPLIT: &str = "6,12,1,0,2,0\n7,10,0,0,2,0\n7,30,1,0,2,10\n";

/// Overlapping records are `E_TTE_RECORDS` from every entry point that scores or draws them.
/// Mutation: drop the call at any one site and that site's assertion fails.
#[test]
fn overlapping_records_are_refused_wherever_they_are_scored_or_drawn() {
    let m = model(WEIBULL);
    let bad = events(&m, OVERLAPPING);
    let opts = FitOptions::default();
    let p = &m.default_params;

    let diag = check_model_data(&m, &bad).into_iter().find(|d| d.code == "E_TTE_RECORDS");
    let diag = diag.expect("ferx check reports it");
    assert_eq!((diag.message.as_str(), diag.block.as_deref()), (OVERLAP, Some("event_model")));

    // A fit from before the refusal carries no fingerprint, or was made with these records.
    let mut old = at_initial(&m, &events(&m, "6,12,1,0,2,0\n7,30,1,0,2,0\n"));
    old.population_fingerprint = None;
    let horizon = SimulateOptions { horizon: Some(30.0), seed: Some(1), ..Default::default() };
    for (entry, err) in [
        ("fit", fit(&m, &bad, p, &opts).err()),
        ("run_covariance", run_covariance(&old, Some(&m), Some(&bad), &opts).err()),
        ("run_sir", run_sir(&old, Some(&m), Some(&bad), &opts).err()),
        ("simulate_with_seed", simulate_with_seed(&m, &bad, p, 1, 1).err()),
        ("simulate_with_options", simulate_with_options(&m, &bad, p, 1, &horizon).err()),
    ] {
        let err = err.unwrap_or_else(|| panic!("{entry} accepted overlapping records"));
        assert_eq!(err.code(), Some("E_TTE_RECORDS"), "{entry}: {err}");
        assert_eq!(err.message(), OVERLAP, "{entry}");
    }
}

/// What counts as an overlap: any two records, in any order, whatever their event types;
/// touching intervals and an empty one at TIME 0 do not.
#[test]
fn the_overlap_rule() {
    let m = model(WEIBULL);
    let refused = |rows: &str| {
        check_model_data(&m, &events(&m, rows)).iter().any(|d| d.code == "E_TTE_RECORDS")
    };
    for (what, rows) in [
        ("the same record twice", "1,30,0,0,2,0\n1,30,0,0,2,0\n"),
        ("second starts inside the first", "1,10,0,0,2,0\n1,30,1,0,2,9.9\n"),
        ("only the last two overlap", "1,10,0,0,2,0\n1,20,0,0,2,10\n1,30,1,0,2,15\n"),
        ("later interval written first", "1,30,1,0,2,9\n1,10,0,0,2,0\n"),
        ("a visit row before an interval pair", "1,3,0,0,2,0\n1,5,0,0,2,0\n1,10,2,0,2,0\n"),
    ] {
        assert!(refused(rows), "{what} must be refused");
    }
    for (what, rows) in [
        ("one record", "1,30,1,0,2,0\n"),
        ("touching intervals", "1,10,0,0,2,0\n1,30,1,0,2,10\n"),
        ("a gap", "1,10,0,0,2,0\n1,30,1,0,2,12\n"),
        ("later interval written first", "1,30,1,0,2,10\n1,10,0,0,2,0\n"),
        ("a baseline row at TIME 0", "1,0,0,0,2,0\n1,30,1,0,2,0\n"),
        ("one record each of two subjects", "1,10,0,0,2,0\n2,30,1,0,2,0\n"),
    ] {
        assert!(!refused(rows), "{what} must be accepted");
    }
}

/// `fit()` on start-stop records gives the objective of the unsplit data, by hand 227.9733 on
/// the bundled data (#3797); `simulate()` refuses them.
#[test]
fn start_stop_records_fit_and_do_not_simulate() {
    let m = model(WEIBULL);
    let data = weibull_data();
    let want: f64 = data.iter().map(|(_, t, e)| hand(*t, *e)).sum();
    assert!((want - 227.9733).abs() < 5e-5, "the issue's hand calculation: {want}");
    let whole: String =
        data.iter().map(|(id, t, e)| format!("{id},{t},{},0,2,0\n", u8::from(*e))).collect();
    let split: String = data
        .iter()
        .map(|(id, t, e)| {
            let half = t / 2.0;
            format!("{id},{half},0,0,2,0\n{id},{t},{},0,2,{half}\n", u8::from(*e))
        })
        .collect();
    assert_ofv(at_initial(&m, &events(&m, &whole)).ofv, want, "one record per subject");
    let halves = events(&m, &split);
    assert!(halves.subjects.iter().all(|s| s.obs_records.len() == 2), "fixture: two records each");
    assert_ofv(at_initial(&m, &halves).ofv, want, "split at T/2 with TENTRY");

    let pop = events(&m, SPLIT);
    let err = simulate_with_seed(&m, &pop, &m.default_params, 1, 1).expect_err("refused");
    assert_eq!(err.code(), Some("E_TTE_NOT_SIMULATABLE"), "{err}");
    assert_eq!((err.message(), err.block()), (START_STOP, Some("event_model")));
}

/// `DV = 0` then `DV = 2` is one interval-censored record, not two.
#[test]
fn an_interval_censored_pair_is_one_record() {
    let m = model(WEIBULL);
    let pop = events(&m, "1,5,0,0,2,0\n1,10,2,0,2,0\n");
    let records = &pop.subjects[0].obs_records;
    assert!(
        matches!(
            records[..],
            [ObsRecord::Event { event_type: EventType::IntervalCensored { left, right }, .. }]
                if left == 5.0 && right == 10.0
        ),
        "{records:?}"
    );
    let want = -2.0 * ((-cum_hazard(5.0)).exp() - (-cum_hazard(10.0)).exp()).ln();
    assert_ofv(at_initial(&m, &pop).ofv, want, "interval-censored");
    simulate_with_seed(&m, &pop, &m.default_params, 1, 1).expect("simulate accepts it");
}

/// One record per cause, each on its own CMT, is not a repeated record.
#[test]
fn competing_causes_stay_accepted() {
    let m = model(COMPETING);
    let pop = events(&m, "1,12,1,0,2,0\n1,12,0,0,3,0\n");
    let want = 2.0 * (12.0 * 0.16 - 0.10_f64.ln());
    assert_ofv(at_initial(&m, &pop).ofv, want, "competing causes");
    // P(any event by 5) = 1 - exp(-0.16 * 5) = 0.551.
    assert_event_share(&m, "3,14,0,0,2,0\n3,14,0,0,3,0\n", 5.0, 1.0 - (-0.8_f64).exp());
    // Two records on the second cause: the message names that CMT.
    let bad = events(&m, "1,12,1,0,2,0\n1,6,0,0,3,0\n1,12,0,0,3,0\n");
    let err = fit(&m, &bad, &m.default_params, &FitOptions::default()).err().expect("refused");
    assert!(err.message().contains("CMT=3") && !err.message().contains("CMT=2"), "{err}");
}

/// The simulated share of 4000 replicates with an event by `t` is within 4 binomial standard
/// errors of `want`.
fn assert_event_share(m: &CompiledModel, rows: &str, t: f64, want: f64) {
    const N: usize = 4000;
    let rows = simulate_with_seed(m, &events(m, rows), &m.default_params, N, 3797).expect("sim");
    let hits = rows
        .iter()
        .filter(|r| matches!(r.outcome, SimOutcome::Event { time, observed: true } if time <= t));
    let share = hits.count() as f64 / N as f64;
    let se = (want * (1.0 - want) / N as f64).sqrt();
    println!("share {share}, exact {want}, se {se}");
    assert!((share - want).abs() < 4.0 * se, "share {share}, exact {want}, se {se}");
}

/// With one record the draw is the closed form: P(event by 10) = 1 - exp(-H(10)) = 0.298.
#[test]
fn one_record_simulates_the_closed_form() {
    assert_event_share(&model(WEIBULL), "1,30,0,0,2,0\n", 10.0, 1.0 - (-cum_hazard(10.0)).exp());
}

/// Repeated events take several records of one subject.
#[test]
fn repeated_events_stay_accepted() {
    let m = model(&WEIBULL.replace("cmt = 2\n", "cmt = 2\n  type = rtte\n"));
    let pop = events(&m, "1,10,1,0,2,0\n1,30,0,0,2,0\n");
    // Clock-forward: log h(10) - H(30).
    let want = hand(10.0, true) - 2.0 * cum_hazard(10.0) + 2.0 * cum_hazard(30.0);
    assert_ofv(at_initial(&m, &pop).ofv, want, "repeated events");
    let horizon = SimulateOptions { horizon: Some(30.0), seed: Some(1), ..Default::default() };
    simulate_with_options(&m, &pop, &m.default_params, 1, &horizon).expect("simulate accepts it");
}

/// An EVID=4 row zeroes the cumulative hazard of a drug-driven hazard, so one event record per
/// period does not count it twice: two periods score as two subjects with one period each. An
/// analytic `H(t)` runs through the reset, so there the same records overlap.
#[test]
fn a_reset_separates_the_records_of_a_drug_driven_hazard_only() {
    const HEADER: &str = "ID,TIME,DV,EVID,AMT,CMT";
    let m = model(JOINT);
    let ofv = |rows: &str| at_initial(&m, &read(&m, HEADER, rows)).ofv;
    let first = "1,0,.,1,100,1\n1,20,0,0,.,2\n";
    let one = ofv(first);
    let other = ofv("1,0,.,1,50,1\n1,30,1,0,.,2\n");
    let both = ofv(&format!("{first}1,0,.,4,50,1\n1,30,1,0,.,2\n"));
    println!("reset: {both} against {one} + {other}, gap {:e}", both - one - other);
    assert!((both - one - other).abs() < 1e-6, "{both} against {one} + {other}");

    let codes = |m: &CompiledModel, rows: &str| {
        let diags = check_model_data(m, &read(m, HEADER, rows));
        diags.into_iter().find(|d| d.code == "E_TTE_RECORDS").map(|d| d.message)
    };
    // Two records inside the second period overlap; times are the file's.
    let msg = codes(&m, &format!("{first}1,0,.,4,50,1\n1,10,0,0,.,2\n1,30,1,0,.,2\n"));
    assert!(msg.as_deref().is_some_and(|m| m.contains(": (0, 10] and (0, 30].")), "{msg:?}");
    let analytic = JOINT
        .replace("hazard = H0 * exp(BETA * (central / V))", "family = exponential\n  scale = TVH0");
    let msg = codes(&model(&analytic), &format!("{first}1,0,.,4,50,1\n1,30,1,0,.,2\n"));
    assert!(msg.is_some(), "an analytic hazard is not reset");
}
