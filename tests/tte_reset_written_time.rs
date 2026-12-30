//! Built-in hazard families across an EVID=3/4 reset that restarts `TIME` (#3803).
//!
//! The reader shifts a restarted period past the one before it, and `family =` endpoints read
//! `H(t)` on that shifted clock: an event at `TIME` 20 after a reset that restarts `TIME` scored
//! as an event at 31 or 121, depending on how long the first period was. `H` is a function of the
//! data's `TIME`, so what comes before a restart may not matter to a record after it. Scoring,
//! residuals, `simulate()`, npde and the VPCs are each asserted against the same data without the
//! first period.
#![cfg(feature = "survival")]

mod common;

use ferx_core::api::read_population_for;
use ferx_core::parser::model_parser::parse_model_string;
use ferx_core::stats::npde::compute_tte_npde;
use ferx_core::types::{SimOutcome, TteObsDiagnostic};
use ferx_core::{
    check_model_data, fit, simulate_with_options, vpc_cif, vpc_kmmc, vpc_tte, CompiledModel,
    FitOptions, FitResult, Population, SimulateOptions, VpcCifOptions, VpcKmmcOptions,
    VpcTteOptions,
};
use std::io::Write;

const HEADER: &str = "ID,TIME,DV,EVID,CMT,TENTRY";
const FAMILIES: [&str; 3] = [
    "family = exponential\n  scale = LAM",
    "family = weibull\n  scale = SCL\n  shape = SHP",
    "family = gompertz\n  alpha = ALP\n  gamma = GAM",
];
const FORWARD: &str = "  type = rtte\n  clock = forward\n";
const RESET: &str = "  type = rtte\n  clock = reset\n";
/// The resets of a dose-free first period up to `TIME` 10 or 100; `""` for none.
const RESETS: [&str; 3] =
    ["", "#,0,.,2,1,0\n#,10,.,2,1,0\n#,0,.,3,1,0\n", "#,0,.,2,1,0\n#,100,.,2,1,0\n#,0,.,3,1,0\n"];

fn parse(event_models: &str) -> CompiledModel {
    parse_model_string(&format!(
        "[parameters]\n  theta LAM(0.05, 0.001, 10.0)\n  theta SCL(20.0, 0.1, 500.0)\n  \
         theta SHP(1.5, 0.1, 10.0)\n  theta ALP(0.02, 0.0001, 10.0)\n  \
         theta GAM(0.05, -1.0, 1.0)\n{event_models}"
    ))
    .expect("parse")
}

/// A model with one endpoint on `CMT` 2.
fn model(family: &str, recurrence: &str) -> CompiledModel {
    parse(&format!("[event_model]\n  cmt = 2\n{recurrence}  {family}\n"))
}

fn competing() -> CompiledModel {
    parse(
        "[event_model a]\n  cmt = 2\n  family = weibull\n  scale = SCL\n  shape = SHP\n\
         [event_model b]\n  cmt = 3\n  family = exponential\n  scale = LAM\n",
    )
}

fn read(model: &CompiledModel, header: &str, rows: &str) -> Population {
    let mut f = tempfile::Builder::new().suffix(".csv").tempfile().unwrap();
    write!(f, "{header}\n{rows}").unwrap();
    read_population_for(model, &None, f.path().to_str().unwrap(), None, None, None, &[])
        .expect("read")
        .0
}

fn score(model: &CompiledModel, pop: &Population, npde_nsim: usize) -> FitResult {
    let opts = FitOptions {
        outer_maxiter: 0,
        run_covariance_step: false,
        npde_nsim,
        npde_seed: Some(3),
        ..Default::default()
    };
    fit(model, pop, &model.default_params, &opts).unwrap_or_else(|e| panic!("fit refused: {e}"))
}

fn ofv(model: &CompiledModel, rows: &str) -> f64 {
    score(model, &read(model, HEADER, &rows.replace('#', "1")), 0).ofv
}

fn refusal(model: &CompiledModel, rows: &str) -> Option<(String, String)> {
    let pop = read(model, HEADER, &rows.replace('#', "1"));
    check_model_data(model, &pop)
        .into_iter()
        .find(|d| d.code.starts_with("E_"))
        .map(|d| (d.code.to_string(), d.message))
}

/// The length of a first period with no record does not reach the objective, for every family and
/// every kind of record. The offsets are whole numbers, so the times convert back exactly.
#[test]
fn a_first_period_does_not_move_the_objective() {
    let single = "#,20,1,0,2,0\n";
    let interval = "#,15,0,0,2,0\n#,20,2,0,2,0\n";
    let entered = "#,20,1,0,2,5\n";
    let stream = "#,5.5,1,0,2,0\n#,12,1,0,2,0\n#,20,0,0,2,0\n";
    let mut cases = Vec::new();
    for family in FAMILIES {
        cases.extend([
            (model(family, ""), single),
            (model(family, ""), interval),
            (model(family, ""), entered),
            (model(family, FORWARD), stream),
            (model(family, RESET), stream),
        ]);
    }
    cases.push((competing(), "#,20,1,0,2,0\n#,20,0,0,3,0\n"));
    for (i, (m, rows)) in cases.iter().enumerate() {
        let [none, short, long] = RESETS.map(|r| ofv(m, &format!("{r}{rows}")));
        assert!(none.is_finite() && none < 1e3, "case {i}: {none}");
        assert_eq!((short, long), (none, none), "case {i}: {rows}");
    }
}

/// Two periods with records in both score as two subjects, `TENTRY` counted from the second
/// period's own origin, also when it lies before that period's first row.
#[test]
fn two_periods_score_as_two_subjects() {
    let single = ("#,10,0,0,2,0\n", "#,20,1,0,2,5\n");
    let stream = ("#,4,1,0,2,0\n", "#,6,1,0,2,5\n#,20,0,0,2,0\n");
    for family in FAMILIES {
        for (recurrence, (first, second)) in [("", single), (FORWARD, stream), (RESET, stream)] {
            let m = model(family, recurrence);
            let both = ofv(&m, &format!("{first}#,0,.,3,1,0\n{second}"));
            let want = ofv(&m, first) + ofv(&m, second);
            // Measured: at most 3.6e-15.
            assert!((both - want).abs() < 1e-12, "{family} {recurrence}: {both} against {want}");
            // The second period's first row is at 3, after its own TENTRY of 1.
            let early = second.replace(",2,5\n", ",2,1\n");
            let both = ofv(&m, &format!("{first}#,3,.,3,1,0\n{early}"));
            let want = ofv(&m, first) + ofv(&m, &early);
            assert!((both - want).abs() < 1e-12, "{family} {recurrence}: {both} against {want}");
        }
    }
}

/// A reset on a clock that keeps running changes nothing, bit for bit.
#[test]
fn a_reset_that_keeps_the_clock_changes_nothing() {
    for family in FAMILIES {
        let m = model(family, "");
        let with = ofv(&m, "#,0,.,2,1,0\n#,8,.,3,1,0\n#,20.3,1,0,2,3.1\n");
        assert_eq!(with.to_bits(), ofv(&m, "#,20.3,1,0,2,3.1\n").to_bits(), "{family}");
        // Two records on either side of it still overlap: `H` runs through it.
        let text = refusal(&m, "#,10,0,0,2,0\n#,12,.,3,1,0\n#,20,1,0,2,0\n").expect("overlap");
        assert_eq!(text.0, "E_TTE_RECORDS");
        assert!(text.1.contains("(0, 10] and (0, 20]") && !text.1.contains("period"), "{text:?}");
    }
}

const ACROSS: &str =
    "Subject '1': single-event endpoint CMT=2 has an interval-censored event from \
    TIME=10 to TIME=20, and an EVID=3/4 reset that restarts TIME between them. The two times are \
    on different clocks, so the interval cannot be scored. Give the `DV=0`, `DV=2` pair within \
    one period.";

/// What a restart allows, and what it does not, on each kind of endpoint.
#[test]
fn the_restart_exemptions_stop_at_the_restart() {
    let single = model(FAMILIES[1], "");
    let first = "#,10,1,0,2,0\n#,0,.,3,1,0\n";
    // An event in each period; a second record after the event within one period is refused.
    assert_eq!(refusal(&single, &format!("{first}#,20,1,0,2,0\n")), None);
    let after = refusal(&single, &format!("{first}#,20,1,0,2,0\n#,30,0,0,2,20\n")).expect("after");
    assert_eq!(after.0, "E_TTE_RECORDS");
    let overlap = refusal(&single, &format!("{first}#,12,0,0,2,3\n#,20,1,0,2,3\n")).expect("two");
    assert!(
        overlap.1.contains("(3, 12] and (3, 20]")
            && overlap.1.contains("and period between EVID=3/4 resets that restart TIME"),
        "{overlap:?}"
    );
    // The two ends of a censoring interval on two clocks are no interval.
    let across = refusal(&single, "#,10,0,0,2,0\n#,0,.,3,1,0\n#,20,2,0,2,0\n").expect("across");
    assert_eq!(across, ("E_TTE_RECORDS".to_string(), ACROSS.to_string()));
    assert_eq!(refusal(&single, "#,10,0,0,2,0\n#,12,.,3,1,0\n#,20,2,0,2,0\n"), None);

    // Repeated events: the second period may start before the first ended. A censoring before
    // it stays refused under `clock = reset`.
    let stream = "#,10,0,0,2,0\n#,0,.,3,1,0\n#,5,1,0,2,0\n";
    assert_eq!(refusal(&model(FAMILIES[1], FORWARD), stream), None);
    let censored = refusal(&model(FAMILIES[1], RESET), stream).expect("mid-stream censoring");
    assert_eq!(censored.0, "E_RTTE_RECORDS");
    assert!(censored.1.contains("mid-stream censor"), "{censored:?}");
}

/// 120 Weibull subjects, each after the same resets; a third are censored at 18.
fn weibull_rows(resets: &str) -> String {
    let mut rows = String::new();
    for i in 1..=120 {
        let u = (i as f64 - 0.5) / 120.0;
        let t = ((20.0 * (-f64::ln(u)).powf(1.0 / 1.5)) * 8.0).round() / 8.0 + 0.125;
        let (t, dv) = if t > 18.0 && i % 2 == 0 { (18.0, 0) } else { (t, 1) };
        rows += &format!("{resets}#,{t},{dv},0,2,0\n").replace('#', &i.to_string());
    }
    rows
}

/// Residuals, npde, the draws of `simulate()` with and without a horizon, and `vpc_tte` /
/// `vpc_kmmc` on data after a restart are those of the data without the first period.
#[test]
fn every_reader_of_the_records_is_on_the_written_time() {
    let m = model(FAMILIES[1], "");
    let run = |resets: &str| {
        let with_wt: String = weibull_rows(resets)
            .lines()
            .map(|l| {
                let id: usize = l.split(',').next().unwrap().parse().unwrap();
                format!("{l},{}\n", 50 + id % 30)
            })
            .collect();
        let pop = read(&m, &format!("{HEADER},WT"), &with_wt);
        let scored = score(&m, &pop, 200);
        let rows = |f: fn(&TteObsDiagnostic) -> f64| -> Vec<u64> {
            scored.subjects.iter().flat_map(|s| s.tte_rows.iter()).map(|r| f(r).to_bits()).collect()
        };
        assert!(scored.subjects.iter().all(|s| s.tte_rows.iter().all(|r| r.npde.is_finite())));
        let tables =
            [rows(|r| r.time), rows(|r| r.coxsnell), rows(|r| r.deviance), rows(|r| r.npde)];
        let sim =
            |horizon: Option<f64>| SimulateOptions { horizon, seed: Some(5), ..Default::default() };
        let draws = [None, Some(25.0)].map(|h| -> Vec<(u64, bool)> {
            simulate_with_options(&m, &pop, &m.default_params, 3, &sim(h))
                .expect("simulate")
                .iter()
                .map(|r| match r.outcome {
                    SimOutcome::Event { time, observed } => (time.to_bits(), observed),
                    _ => panic!("an event row"),
                })
                .collect()
        });
        assert!(draws[0].iter().any(|d| !d.1) && draws[1].iter().any(|d| !d.1));
        let (npde, _) = compute_tte_npde(&m, &pop, &m.default_params, 200, Some(3), None).unwrap();
        for (score, subject) in npde.iter().zip(&scored.subjects) {
            assert_eq!(score[0].time, subject.tte_rows[0].time);
        }
        let vpc = VpcTteOptions { n_sim: 60, sim: sim(None), ..Default::default() };
        let mut kmmc = VpcKmmcOptions::new("WT");
        kmmc.vpc = vpc.clone();
        let p = &m.default_params;
        let curves = [
            format!("{:?}", vpc_tte(&m, &pop, p, &vpc).expect("vpc_tte")),
            format!("{:?}", vpc_kmmc(&m, &pop, p, &kmmc).expect("vpc_kmmc")),
        ];
        (tables, draws, curves)
    };
    let [none, short, long] = RESETS.map(run);
    for (what, got) in [("10", short), ("100", long)] {
        assert!(got.0 == none.0, "residuals or npde after a restart at {what}");
        assert!(got.1 == none.1, "simulate() after a restart at {what}");
        assert!(got.2 == none.2, "a VPC after a restart at {what}");
    }
}

/// The same for the cumulative incidence VPC of two competing causes.
#[test]
fn vpc_cif_is_on_the_written_time() {
    let m = competing();
    let curve = |resets: &str| {
        let rows: String = (1..=60)
            .map(|i| {
                let t = 1.0 + 0.25 * i as f64;
                format!(
                    "{resets}#,{t},{},0,2,0\n#,{t},{},0,3,0\n",
                    i % 2,
                    u8::from(i % 3 == 0 && i % 2 == 0)
                )
                .replace('#', &i.to_string())
            })
            .collect();
        let opts = VpcCifOptions {
            n_sim: 50,
            sim: SimulateOptions { seed: Some(5), ..Default::default() },
            ..Default::default()
        };
        format!("{:?}", vpc_cif(&m, &read(&m, HEADER, &rows), &m.default_params, &opts).unwrap())
    };
    let [none, short, long] = RESETS.map(curve);
    assert!(short == none && long == none);
}

/// Each record's residuals over two periods are those of the periods as two subjects: a term is
/// handed to its own record, counted over the periods.
#[test]
fn the_residuals_of_two_periods_are_those_of_two_subjects() {
    let first = "#,4,1,0,2,0\n#,9,1,0,2,0\n";
    let second = "#,6,1,0,2,5\n#,20,0,0,2,0\n";
    for recurrence in [FORWARD, RESET] {
        let m = model(FAMILIES[1], recurrence);
        let residuals = |rows: &str| -> Vec<(f64, f64)> {
            let scored = score(&m, &read(&m, HEADER, &rows.replace('#', "1")), 0);
            scored.subjects[0].tte_rows.iter().map(|r| (r.time, r.coxsnell)).collect()
        };
        let want = [residuals(first), residuals(second)].concat();
        assert!(want.len() == 4 && want.iter().all(|r| r.1 > 0.0), "{want:?}");
        assert_eq!(residuals(&format!("{first}#,0,.,3,1,0\n{second}")), want, "{recurrence}");
    }
}

/// `horizon` is compared with the `TENTRY` in the file, and a draw is conditioned on it.
#[test]
fn a_delayed_entry_after_a_restart_simulates_from_its_own_tentry() {
    let m = model(FAMILIES[2], "");
    let draws = |resets: &str, horizon: f64| {
        let rows = format!("{resets}#,20,0,0,2,5\n").replace('#', "1");
        let opts = SimulateOptions { horizon: Some(horizon), seed: Some(9), ..Default::default() };
        simulate_with_options(&m, &read(&m, HEADER, &rows), &m.default_params, 200, &opts)
            .map(|r| r.iter().map(|x| x.time).collect::<Vec<_>>())
            .map_err(|e| e.to_string())
    };
    let none = draws(RESETS[0], 25.0).expect("simulate");
    assert!(none.iter().all(|&t| t > 5.0 && t <= 25.0));
    for resets in RESETS {
        assert_eq!(draws(resets, 25.0).as_ref(), Ok(&none));
        let below = draws(resets, 4.0).expect_err("below the entry");
        assert!(below.contains("entry_time (5);"), "{below}");
    }
}

/// `simulate()` draws one follow-up per subject. It refuses an interval across a restart as `fit()`
/// does (its `TENTRY` was ignored), and for records in two periods, which `fit()` accepts, it does
/// not advise one record "from its first TENTRY to its last TIME": those are on two clocks.
#[test]
fn simulate_refuses_records_on_both_sides_of_a_restart() {
    let m = model(FAMILIES[1], "");
    let refusal = |rows: &str| {
        let opts = SimulateOptions { horizon: Some(30.0), seed: Some(9), ..Default::default() };
        let pop = read(&m, HEADER, rows);
        let e = simulate_with_options(&m, &pop, &m.default_params, 1, &opts).err()?;
        assert_eq!(e.code(), Some("E_TTE_NOT_SIMULATABLE"), "{e}");
        Some(e.message().to_string())
    };
    let across = "1,10,0,0,2,8\n1,0,.,3,1,0\n1,20,2,0,2,8\n";
    assert_eq!(refusal(across).as_deref(), Some(ACROSS));
    let two = refusal("1,10,1,0,2,0\n1,0,.,3,1,0\n1,20,1,0,2,0\n").expect("two periods");
    let head = "simulation draws one event time per record, but subject '1' has 2 records on \
                single-event endpoint CMT=2, so its event times would be wrong. ";
    let periods = "They lie in periods that an EVID=3/4 reset starts by restarting TIME, and \
                   simulation draws one follow-up per subject. Give each period its own ID, with \
                   one record on this CMT";
    assert_eq!(two, format!("{head}{periods}"));
    // Two records within the second period: one follow-up, so the advice is one record.
    let within = refusal("1,10,.,2,1,0\n1,0,.,3,1,0\n1,5,0,0,2,0\n1,20,1,0,2,5\n");
    assert!(within.is_some_and(|m| m.contains("from its first TENTRY to its last TIME")));
    // So are two records with a reset between them that does not restart TIME.
    let running = refusal("1,10,0,0,2,0\n1,12,.,3,1,0\n1,20,1,0,2,10\n");
    assert!(running.is_some_and(|m| m.contains("from its first TENTRY to its last TIME")));
    // The advice works, and so does an interval within a period.
    for ok in
        ["1,10,1,0,2,0\n2,20,1,0,2,0\n", "1,10,.,2,1,0\n1,0,.,3,1,0\n1,10,0,0,2,8\n1,20,2,0,2,8\n"]
    {
        assert_eq!(refusal(ok), None, "{ok}");
    }
}

/// NONMEM 7.6.0's objective per subject of `nonmem_anchor/reset_tte_family.ctl`: 3 families ×
/// {one event, interval-censored, repeated under each clock} × {no reset, a restart after 10 or
/// 100, records in both periods with `TENTRY` in the second}. One evaluation each.
#[test]
fn nonmem_scores_the_written_time() {
    let text = std::fs::read_to_string("nonmem_anchor/reset_tte_family.csv").expect("data");
    let (header, rows) = text.split_once('\n').unwrap();
    let nonmem = common::nonmem_rows("reset_tte_family.phi");
    assert_eq!(nonmem.len(), 48);
    let mut worst = 0.0f64;
    for (i, want) in nonmem.iter().enumerate() {
        let id = (i + 1).to_string();
        let mine: Vec<&str> =
            rows.lines().filter(|l| l.split(',').next() == Some(id.as_str())).collect();
        let cols: Vec<usize> =
            mine[0].split(',').skip(7).map(|c| c.parse().expect("a code")).collect();
        let recurrence = ["", "", FORWARD, RESET][cols[1] - 1];
        let m = model(FAMILIES[cols[0] - 1], recurrence);
        let got = score(&m, &read(&m, header, &mine.join("\n")), 0).ofv;
        let err = (got - want["OBJ"]).abs();
        assert!(err.is_finite());
        worst = worst.max(err);
        assert!(err < 1e-10, "ID {id}: {got} against {}", want["OBJ"]);
    }
    println!("worst against NONMEM: {worst:.2e}");
}
