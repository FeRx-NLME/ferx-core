//! Several records of one subject on one single-event `[event_model]` CMT (#3797).
//!
//! `fit()` scores each record's own `H(TIME) - H(TENTRY)` and `simulate_tte` draws an event
//! time for each record, so records that overlap in time at risk count the hazard more than
//! once. Where records are scored that is `E_TTE_RECORDS`; records that do not overlap are scored
//! correctly. The same code refuses a record after the event, and a reset that restarts `TIME`
//! inside a censoring interval or a drug-driven delayed entry's time at risk. `simulate()`
//! takes one record per subject and CMT (`E_TTE_NOT_SIMULATABLE`).
//!
//! The expected objectives are computed here from the closed-form Weibull `H(t) = (t/20)^1.5`,
//! the hand calculation of the issue.
#![cfg(feature = "survival")]

use ferx_core::api::read_population_for;
use ferx_core::parser::model_parser::parse_model_string;
use ferx_core::types::{EventType, ModelParameters, ObsRecord, SimOutcome};
use ferx_core::{
    check_model_data, fit, run_covariance, run_sir, simulate_with_options, simulate_with_seed,
    CompiledModel, FitOptions, FitResult, MatchMethod, Population, SimulateOptions,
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

/// A drug-driven hazard: its cumulative hazard is an ODE state.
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
    CMT (a `DV=0`, `DV=2` pair is one), at the event or the last follow-up time, or give each \
    record its own start in TENTRY. \
    If the event can repeat, declare `type = rtte`.";

const ONE_RECORD: &str = "simulation draws one event time per record, but subject '7' has 2 \
    records on single-event endpoint CMT=2, so its event times would be wrong. Give the subject \
    one record on this CMT (a `DV=0`, `DV=2` pair is one), from its first TENTRY to its last TIME";

/// Subject 6 has one record, subject 7 is the one refused, so the message must name it.
const OVERLAPPING: &str = "6,12,1,0,2,0\n7,10,0,0,2,0\n7,30,1,0,2,0\n";
const SPLIT: &str = "6,12,1,0,2,0\n7,10,0,0,2,0\n7,30,1,0,2,10\n";

/// Overlapping records are `E_TTE_RECORDS` from every entry point that scores them.
/// Mutation: drop the call at any one site and that site's assertion fails.
#[test]
fn overlapping_records_are_refused_wherever_they_are_scored() {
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
    let matched = |m: &CompiledModel, pop: &Population, p: &ModelParameters| {
        let by = Some(MatchMethod::Optimal);
        ferx_core::stats::npde::compute_npde_npd(m, pop, p, 5, Some(1), None, by)
    };
    for (entry, err) in [
        ("fit", fit(&m, &bad, p, &opts).err()),
        ("run_covariance", run_covariance(&old, Some(&m), Some(&bad), &opts).err()),
        ("run_sir", run_sir(&old, Some(&m), Some(&bad), &opts).err()),
        ("matched compute_npde_npd", matched(&m, &bad, p).err()),
    ] {
        let err = err.unwrap_or_else(|| panic!("{entry} accepted overlapping records"));
        assert_eq!(err.code(), Some("E_TTE_RECORDS"), "{entry}: {err}");
        assert_eq!(err.message(), OVERLAP, "{entry}");
    }
}

/// `simulate()` refuses any second record on the CMT, overlapping or not, with the one remedy
/// it has: its message does not offer `TENTRY` starts.
#[test]
fn simulate_takes_one_record_per_subject() {
    let m = model(WEIBULL);
    let p = &m.default_params;
    let horizon = SimulateOptions { horizon: Some(30.0), seed: Some(1), ..Default::default() };
    for rows in [OVERLAPPING, SPLIT] {
        let pop = events(&m, rows);
        for err in [
            simulate_with_seed(&m, &pop, p, 1, 1).err(),
            simulate_with_options(&m, &pop, p, 1, &horizon).err(),
        ] {
            let err = err.unwrap_or_else(|| panic!("simulate accepted {rows}"));
            assert_eq!(err.code(), Some("E_TTE_NOT_SIMULATABLE"), "{err}");
            assert_eq!((err.message(), err.block()), (ONE_RECORD, Some("event_model")));
        }
    }
    // The advice works: one record from the first TENTRY to the last TIME.
    let one = events(&m, "6,12,1,0,2,0\n7,30,1,0,2,0\n");
    simulate_with_options(&m, &one, p, 1, &horizon).expect("one record each");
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
        ("the baseline row written last", "1,30,1,0,2,0\n1,0,0,0,2,0\n"),
        ("one record each of two subjects", "1,10,0,0,2,0\n2,30,1,0,2,0\n"),
    ] {
        assert!(!refused(rows), "{what} must be accepted");
    }
}

/// `fit()` on start-stop records gives the objective of the unsplit data, by hand 227.9733 on
/// the bundled data (#3797).
#[test]
fn start_stop_records_score_as_one_record() {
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

/// An EVID=4 row that restarts `TIME` starts the cumulative hazard again, so one event record per
/// period does not count it twice: two periods score as two subjects with one period each. On a
/// running clock the hazard goes on through the reset (#3801), so there the same records overlap,
/// for a drug-driven hazard as for a built-in family.
#[test]
fn only_a_restart_separates_the_records() {
    const HEADER: &str = "ID,TIME,DV,EVID,AMT,CMT";
    let m = model(JOINT);
    let ofv = |rows: &str| at_initial(&m, &read(&m, HEADER, rows)).ofv;
    let first = "1,0,.,1,100,1\n1,20,0,0,.,2\n";
    let one = ofv(first);
    let other = ofv("1,0,.,1,50,1\n1,30,1,0,.,2\n");
    let both = ofv(&format!("{first}1,0,.,4,50,1\n1,30,1,0,.,2\n"));
    println!("reset: {both} against {one} + {other}, gap {:e}", both - one - other);
    assert!((both - one - other).abs() < 1e-6, "{both} against {one} + {other}");

    // A baseline row at the reset itself reads H = 0: it adds nothing and is no overlap.
    let baseline = ofv(&format!("{first}1,0,.,4,50,1\n1,0,0,0,.,2\n1,30,1,0,.,2\n"));
    assert!((baseline - both).abs() < 1e-9, "{baseline} against {both}");
    // `simulate()` names the reset, not the number of records: one record would not help.
    let two_periods = read(&m, HEADER, &format!("{first}1,0,.,4,50,1\n1,30,1,0,.,2\n"));
    let horizon = SimulateOptions { horizon: Some(30.0), seed: Some(1), ..Default::default() };
    let err = simulate_with_options(&m, &two_periods, &m.default_params, 1, &horizon).err();
    let err = err.expect("a restart is refused");
    assert!(err.message().contains("EVID=3/4 reset that restarts TIME"), "{err}");
    // Without one, two records on the drug-driven endpoint are refused for their number.
    let visits = read(&m, HEADER, "1,0,.,1,100,1\n1,10,0,0,.,2\n1,20,0,0,.,2\n");
    let err = simulate_with_options(&m, &visits, &m.default_params, 1, &horizon).err();
    assert!(err.is_some_and(|e| e.message().contains("has 2 records")));

    let codes = |m: &CompiledModel, rows: &str| {
        let diags = check_model_data(m, &read(m, HEADER, rows));
        diags.into_iter().find(|d| d.code == "E_TTE_RECORDS").map(|d| d.message)
    };
    // Two records inside the second period overlap; times are the file's.
    let msg = codes(&m, &format!("{first}1,0,.,4,50,1\n1,10,0,0,.,2\n1,30,1,0,.,2\n"));
    assert!(msg.as_deref().is_some_and(|m| m.contains(": (0, 10] and (0, 30].")), "{msg:?}");
    let analytic = JOINT
        .replace("hazard = H0 * exp(BETA * (central / V))", "family = exponential\n  scale = TVH0");
    let analytic = model(&analytic);
    for m in [&m, &analytic] {
        let msg = codes(m, &format!("{first}1,24,.,4,50,1\n1,30,1,0,.,2\n")).expect("overlap");
        assert!(msg.contains(": (0, 20] and (0, 30]."), "{msg}");
        // The way out it names is the one that is scored.
        let advice =
            " The EVID=3/4 reset at TIME=24 does not start the hazard again: to start the \
                      later record there, set its TENTRY to 24. If";
        assert!(msg.contains(advice), "{msg}");
        assert_eq!(codes(m, &format!("{first}1,0,.,4,50,1\n1,30,1,0,.,2\n")), None);
        // An overlap no reset separates does not name one.
        let rows = format!("{first}1,24,.,4,50,1\n1,26,0,0,.,2\n1,30,1,0,.,2\n");
        let msg = codes(m, &rows.replacen("1,20,0,0,.,2\n", "", 1)).expect("overlap");
        assert!(!msg.contains("reset at TIME"), "{msg}");
        // Nor does one with the reset after both records, or with a `DV=0`, `DV=2` pair that
        // began before the reset: neither can enter at it.
        for rows in [
            "1,0,.,1,100,1\n1,20,0,0,.,2\n1,30,1,0,.,2\n1,35,.,4,50,1\n",
            "1,0,.,1,100,1\n1,10,0,0,.,2\n1,20,0,0,.,2\n1,24,.,4,100,1\n1,40,2,0,.,2\n",
        ] {
            let msg = codes(m, rows).expect("overlap");
            assert!(!msg.contains("reset at TIME"), "{msg}");
        }
        // A pair that began after it can.
        let rows = format!("{first}1,24,.,4,50,1\n1,30,0,0,.,2\n1,40,2,0,.,2\n");
        assert!(codes(m, &rows).expect("overlap").contains(advice));
        // Which reset it names: the first of several, one at the end of the earlier record, one at
        // the start of a pair. Not one at the later record's own time: nothing would be at risk.
        for (rows, named) in [
            ("1,20,0,0,.,2\n1,24,.,4,50,1\n1,30,.,4,50,1\n1,40,1,0,.,2\n", Some(24)),
            ("1,20,.,4,50,1\n1,20,0,0,.,2\n1,40,1,0,.,2\n", Some(20)),
            ("1,20,0,0,.,2\n1,20,.,4,50,1\n1,40,1,0,.,2\n", Some(20)),
            ("1,20,0,0,.,2\n1,24,.,4,50,1\n1,24,0,0,.,2\n1,40,2,0,.,2\n", Some(24)),
            ("1,20,0,0,.,2\n1,40,.,4,50,1\n1,40,1,0,.,2\n", None),
        ] {
            let msg = codes(m, &format!("1,0,.,1,100,1\n{rows}")).expect("overlap");
            match named {
                Some(t) => assert!(msg.contains(&format!("set its TENTRY to {t}.")), "{msg}"),
                None => assert!(!msg.contains("reset at TIME"), "{msg}"),
            }
        }
    }
    let entry = "1,0,.,1,100,1,0\n1,20,0,0,.,2,0\n1,24,.,4,50,1,0\n1,30,1,0,.,2,24\n";
    assert_eq!(joint_refusal(entry), None);
}

/// The refusal text for joint-model rows `ID,TIME,DV,EVID,AMT,CMT,TENTRY`, or `None`.
fn joint_refusal(rows: &str) -> Option<String> {
    let m = model(JOINT);
    let diags = check_model_data(&m, &read(&m, "ID,TIME,DV,EVID,AMT,CMT,TENTRY", rows));
    diags.into_iter().find(|d| d.code == "E_TTE_RECORDS").map(|d| d.message)
}

/// `TENTRY` is on the clock of its row's `TIME`, also in a period that restarts `TIME`: there it
/// was read on period 1's clock, and two periods scored 11.8111 where the same periods as
/// separate subjects score 13.2348.
#[test]
fn tentry_restarts_with_time() {
    let m = model(JOINT);
    let ofv = |rows: &str| at_initial(&m, &read(&m, "ID,TIME,DV,EVID,AMT,CMT,TENTRY", rows)).ofv;
    let first = "1,0,.,1,100,1,0\n1,20,0,0,.,2,0\n";
    let second = "1,30,1,0,.,2,5\n";
    let want = ofv(first) + ofv(&format!("1,0,.,1,50,1,0\n{second}"));
    assert!((want - 13.2348).abs() < 5e-5, "the review's measurement: {want}");
    let both = ofv(&format!("{first}1,0,.,4,50,1,0\n{second}"));
    println!("restarted TENTRY: gap {:e}", both - want);
    assert!((both - want).abs() < 1e-6, "{both} against {want}");

    // Start-stop records inside the second period score as its one record.
    let split = ofv(&format!("{first}1,0,.,4,50,1,0\n1,10,0,0,.,2,0\n1,30,1,0,.,2,10\n"));
    let whole = ofv(&format!("{first}1,0,.,4,50,1,0\n1,30,1,0,.,2,0\n"));
    println!("restarted start-stop: gap {:e}", split - whole);
    assert!((split - whole).abs() < 1e-4, "{split} against {whole}");

    // TENTRY 25 is after TIME 20 of its own period, though not after the moved TIME.
    let pop = read(
        &m,
        "ID,TIME,DV,EVID,AMT,CMT,TENTRY",
        &format!("{first}1,0,.,4,50,1,0\n1,20,1,0,.,2,25\n"),
    );
    assert_eq!(pop.subjects[0].obs_records.len(), 1, "the row is not scored");
    assert!(pop.warnings.iter().any(|w| w.contains("TENTRY=25 > TIME=20")), "{:?}", pop.warnings);
}

/// A reset on a running clock between a delayed entry and its record's time leaves a drug-driven
/// `H` alone (#3801). In a period that restarts `TIME`, a drug-driven `H` starts at that period's
/// first row, so a `TENTRY` before that row has none; entry at the row is fine.
#[test]
fn a_restart_inside_a_delayed_entry_is_refused_for_a_drug_driven_hazard() {
    let rows = |entry: &str| format!("7,0,.,1,100,1,0\n7,24,.,4,100,1,0\n7,40,1,0,.,2,{entry}\n");
    for entry in ["0", "5", "24", "30"] {
        assert_eq!(joint_refusal(&rows(entry)), None, "TENTRY={entry}");
    }
    let restarted = |entry: &str| {
        format!("7,0,.,1,100,1,0\n7,50,.,2,.,1,0\n7,24,.,4,100,1,0\n7,40,1,0,.,2,{entry}\n")
    };
    assert_eq!(
        joint_refusal(&restarted("5")).as_deref(),
        Some(
            "Subject '7': single-event endpoint CMT=2 has a record with TENTRY=5 in a period that \
             an EVID=3/4 reset starts at TIME=24. A `hazard = ...` endpoint follows the hazard \
             from that reset on, so it has none at the TENTRY. Set TENTRY to 24, or leave it at 0."
        )
    );
    for entry in ["0", "24", "30"] {
        assert_eq!(joint_refusal(&restarted(entry)), None, "TENTRY={entry} after a restart");
    }
    // Entry before the first record: H(TENTRY) = 0, nothing is subtracted.
    let late_start = "7,10,.,1,100,1,0\n7,24,.,4,100,1,0\n7,40,1,0,.,2,5\n";
    assert_eq!(joint_refusal(late_start), None);
    // An analytic H(t) runs through the reset.
    let m = model(WEIBULL);
    let mut pop = events(&m, "7,40,1,0,2,5\n");
    pop.subjects[0].pk_only_times = vec![0.0];
    pop.subjects[0].reset_times = vec![24.0];
    assert!(check_model_data(&m, &pop).iter().all(|d| d.code != "E_TTE_RECORDS"));
}

/// Nothing is at risk after the event of a single-event endpoint; a reset starts a new period.
#[test]
fn a_record_after_the_event_is_refused() {
    let m = model(WEIBULL);
    let refusal = |rows: &str| {
        let diags = check_model_data(&m, &events(&m, rows));
        diags.into_iter().find(|d| d.code == "E_TTE_RECORDS").map(|d| d.message)
    };
    assert_eq!(
        refusal("7,10,1,0,2,0\n7,30,0,0,2,10\n").as_deref(),
        Some(
            "Subject '7': single-event endpoint CMT=2 has an event at TIME=10 and a later record, \
             at risk (10, 30]. A subject is no longer at risk after the event of a single-event \
             endpoint. Remove the later record, or declare `type = rtte` if the event can repeat."
        )
    );
    let interval = refusal("7,5,0,0,2,0\n7,10,2,0,2,0\n7,30,0,0,2,10\n");
    assert!(interval.is_some_and(|m| m.contains("an event at TIME=10")), "interval-censored event");
    assert_eq!(refusal("7,10,0,0,2,0\n7,30,1,0,2,10\n"), None, "event last");
    // One event per period of a drug-driven hazard.
    let period = "1,0,.,4,100,1,0\n1,20,1,0,.,2,0\n";
    assert_eq!(joint_refusal(&format!("{period}{period}")), None);
}

/// Review round 2: a reset on a running clock does not start `H` again, so an analytic hazard has
/// one event whatever such resets, and a censored row at the event time is not "later".
#[test]
fn a_reset_does_not_excuse_a_second_event_of_an_analytic_hazard() {
    let m = model(WEIBULL);
    let codes = |rows: &str, resets: Vec<f64>| {
        let mut pop = events(&m, rows);
        pop.subjects[0].reset_times = resets;
        let diags = check_model_data(&m, &pop);
        diags
            .into_iter()
            .filter(|d| d.code == "E_TTE_RECORDS")
            .map(|d| d.message)
            .collect::<Vec<_>>()
    };
    let two = codes("7,20,1,0,2,0\n7,30,1,0,2,25\n", vec![25.0]);
    assert!(two.len() == 1 && two[0].contains("an event at TIME=20"), "{two:?}");
    // An event and a later row that both start at 0: named for the event, not the overlap.
    let from_zero = codes("7,20,1,0,2,0\n7,30,0,0,2,0\n", vec![]);
    assert!(from_zero.len() == 1 && from_zero[0].contains("an event at TIME=20"), "{from_zero:?}");
    assert!(codes("7,20,1,0,2,0\n7,20,0,0,2,20\n", vec![]).is_empty(), "adds no hazard");
    assert_eq!(codes("7,20,1,0,2,0\n7,20,1,0,2,20\n", vec![]).len(), 1, "a second event");
    // That row hides no later record from the event before it.
    let hidden = codes("7,20,1,0,2,0\n7,20,0,0,2,20\n7,30,0,0,2,20\n", vec![]);
    assert!(hidden.len() == 1 && hidden[0].contains("at risk (20, 30]"), "{hidden:?}");
    // The same event twice, or an earlier second one, is an overlap: neither is later.
    for rows in ["7,20,1,0,2,0\n7,20,1,0,2,0\n", "7,20,1,0,2,0\n7,10,1,0,2,5\n"] {
        let text = codes(rows, vec![]);
        assert!(text.len() == 1 && text[0].contains("overlap in time at risk"), "{text:?}");
    }
}

/// An interval-censored event with a restart of `TIME` inside its interval has its two ends on two
/// clocks. A reset on a running clock is no obstacle (#3801).
#[test]
fn a_restart_inside_a_censoring_interval_is_refused() {
    let rows = |reset: &str| format!("7,0,.,1,100,1,0\n7,20,0,0,.,2,0\n{reset}7,40,2,0,.,2,0\n");
    let refusal = joint_refusal(&rows("7,5,.,4,100,1,0\n")).expect("refused");
    let want = "an interval-censored event from TIME=20 to TIME=40, and an EVID=3/4 reset that \
                restarts TIME between them.";
    assert!(refusal.contains(want), "{refusal}");
    for reset in ["", "7,24,.,4,100,1,0\n"] {
        assert_eq!(joint_refusal(&rows(reset)), None, "{reset}");
    }
}

/// Messages print times as the file has them, and name the period where that is the unit.
#[test]
fn refusals_in_a_later_period_print_the_file_times() {
    let first = "7,0,.,1,100,1,0\n7,20,0,0,.,2,0\n";
    let overlap = |entry: &str| {
        let rows = format!("{first}7,0,.,4,50,1,0\n7,10,0,0,.,2,{entry}\n7,30,1,0,.,2,{entry}\n");
        joint_refusal(&rows).expect("overlap in period 2")
    };
    let text = overlap("5");
    assert!(text.contains("(5, 10] and (5, 30]"), "{text}");
    assert!(
        text.contains(
            "one record per subject and period between EVID=3/4 resets that restart TIME on"
        ),
        "{text}"
    );
    assert!(!OVERLAP.contains("period"));
    // TENTRY=5 before the first row of period 2, analytic hazard.
    let m = model(WEIBULL);
    let mut pop = events(&m, "7,20,0,0,2,0\n7,61,1,0,2,26\n7,62,0,0,2,26\n");
    pop.subjects[0].reset_times = vec![31.0];
    pop.subjects[0].restart_times = vec![31.0];
    pop.subjects[0].reset_period_times = vec![(31.0, 10.0), (61.0, 40.0), (62.0, 41.0)];
    let diags = check_model_data(&m, &pop);
    let text = &diags.iter().find(|d| d.code == "E_TTE_RECORDS").expect("refused").message;
    assert!(text.contains("at risk (5, 41]"), "{text}");
    // No TENTRY there: H runs from TIME 0, not from the period's first row at 10.
    for record in pop.subjects[0].obs_records.iter_mut() {
        if let ObsRecord::Event { entry_time, .. } = record {
            *entry_time = 0.0;
        }
    }
    let diags = check_model_data(&m, &pop);
    let text = &diags.iter().find(|d| d.code == "E_TTE_RECORDS").expect("refused").message;
    assert!(text.contains("at risk (0, 41]"), "{text}");
    // A decimal TIME keeps no residue of the offset.
    let rows = format!("{first}7,0,.,4,50,1,0\n7,10.1,0,0,.,2,0\n7,30,1,0,.,2,0\n");
    let text = joint_refusal(&rows).expect("overlap in period 2");
    assert!(text.contains("(0, 10.1] and (0, 30]"), "{text}");
    // A reset tied with an earlier record moves the rows after it by a hair: not printed.
    let tied = "7,0,.,1,100,1,0\n7,3,0,0,.,2,0\n7,3,.,4,100,1,0\n\
                7,10,0,0,.,2,5\n7,40,1,0,.,2,5\n";
    let text = joint_refusal(tied).expect("overlap after a tied reset");
    assert!(text.contains("(5, 10] and (5, 40]"), "{text}");
}

/// `simulate()` names what stands in the way: the number of records when the subject itself
/// enters at 0, and the `TENTRY` when the horizon is below it.
#[test]
fn simulate_names_the_real_obstacle() {
    let run = |m: &CompiledModel, pop: &Population| {
        let horizon = SimulateOptions { horizon: Some(30.0), seed: Some(1), ..Default::default() };
        simulate_with_options(m, pop, &m.default_params, 1, &horizon)
            .err()
            .expect("refused")
            .message()
            .to_string()
    };
    let m = model(JOINT);
    let joint = |rows: &str| read(&m, "ID,TIME,DV,EVID,AMT,CMT,TENTRY", rows);
    let dose = "7,0,.,1,100,1,0\n";
    let split = run(&m, &joint(&format!("{dose}7,10,0,0,.,2,0\n7,30,1,0,.,2,10\n")));
    assert_eq!(split, ONE_RECORD);
    let late = run(&m, &joint(&format!("{dose}7,30,1,0,.,2,10\n")));
    assert!(late.contains("does not support left truncation (entry_time=10"), "{late}");

    // A repeated-event stream enters at its first record, whatever a later row says.
    let rtte = model(
        &JOINT.replace("[event_model]\n", "[event_model]\n  type = rtte\n  clock = forward\n"),
    );
    let stream = format!("{dose}7,15,1,0,.,2,5\n7,30,0,0,.,2,0\n");
    let stream = read(&rtte, "ID,TIME,DV,EVID,AMT,CMT,TENTRY", &stream);
    let entry = run(&rtte, &stream);
    assert!(entry.contains("does not support left truncation (entry_time=5"), "{entry}");

    let w = model(WEIBULL);
    let below = run(&w, &events(&w, "7,131,1,0,2,106\n"));
    assert!(below.contains("entry_time (106); the"), "{below}");
}
