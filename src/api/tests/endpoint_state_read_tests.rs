//! `E_ENDPOINT_READS_STATE` (#3165): a `[count_model]` / `[binary_model]` predictor that
//! reads a PK state. The predictor namespace has no states, so the name fell through to
//! the covariate lookup: `ferx check` passed the model and the fit then refused `central`
//! as a covariate missing from the data. The refusal now happens at parse time, so every
//! entry point reports the same code, naming the block, the key and the state.
#![cfg(feature = "survival")]

use crate::api::{run_model_simulate, run_model_with_data, validate_model_file};
use crate::parser::model_parser::{parse_model_string, ENDPOINT_READS_STATE};

const ODE_HEAD: &str = "[parameters]
  theta TVCL(5, 0.1, 100)
  theta TVV(50, 1, 500)
  theta TVKA(1, 0.01, 10)
  theta TVBASE(3, 0.1, 50)
  theta TVR(5, 0.01, 1000)
  omega ETA_CL ~ 0.09
  sigma PROP ~ 0.15 (sd)
[individual_parameters]
  CL = TVCL * exp(ETA_CL)
  V = TVV
  KA = TVKA
[structural_model]
  ode(obs_cmt=central, states=[depot, central])
[odes]
  d/dt(depot) = -KA*depot
  d/dt(central) = KA*depot - CL/V*central
[error_model]
  DV ~ proportional(PROP)
";

const ANALYTIC_HEAD: &str = "[parameters]
  theta TVCL(5, 0.1, 100)
  theta TVV(50, 1, 500)
  theta TVKA(1, 0.01, 10)
  theta TVBASE(3, 0.1, 50)
  theta TVR(5, 0.01, 1000)
  omega ETA_CL ~ 0.09
  sigma PROP ~ 0.15 (sd)
[individual_parameters]
  CL = TVCL * exp(ETA_CL)
  V = TVV
  KA = TVKA
[structural_model]
  pk one_cpt_oral(cl=CL, v=V, ka=KA)
[error_model]
  DV ~ proportional(PROP)
";

const COUNT_MEAN: &str = "[count_model]
  cmt = 4
  type = negbin
  log_lambda = log(TVBASE) + log(1 - 0.7 * (central / V) / (2 + central / V))
  r = TVR
";

const COUNT_SIZE: &str = "[count_model]
  cmt = 4
  type = negbin
  log_lambda = log(TVBASE)
  r = TVR * depot
";

const BINARY: &str = "[binary_model]
  cmt = 4
  logit = TVBASE - central / V
";

fn parse_err(src: &str) -> String {
    match parse_model_string(src) {
        Ok(_) => panic!("parsed:\n{src}"),
        Err(e) => e.to_string(),
    }
}

/// Each block and key, on both engines, is refused with a message naming the block, the
/// key and the state — and not another block, key or state.
#[test]
fn predictor_reading_a_pk_state_is_refused_at_parse() {
    for head in [ODE_HEAD, ANALYTIC_HEAD] {
        for (tail, block, other_block, key, state, other_state) in [
            (COUNT_MEAN, "[count_model]", "[binary_model]", "`log_lambda`", "`central`", "`depot`"),
            (COUNT_SIZE, "[count_model]", "[binary_model]", "`r`", "`depot`", "`central`"),
            (BINARY, "[binary_model]", "[count_model]", "`logit`", "`central`", "`depot`"),
        ] {
            let e = parse_err(&format!("{head}{tail}"));
            assert!(e.contains(ENDPOINT_READS_STATE), "{e}");
            assert!(e.contains(&format!("{block}: {key} reads {state}, a PK state")), "{e}");
            assert!(!e.contains(other_block) && !e.contains(other_state), "{e}");
            assert!(e.contains("not from PK states"), "{e}");
            assert!(e.contains("exposure summary computed from parameters"), "{e}");
            assert!(!e.contains("covariate(s) not found"), "{e}");
        }
    }
}

/// The same read through an `[individual_parameters]` value (`CP = central / V`, read as
/// `log_lambda = CP` / `logit = CP`), on both engines: the predictor itself names no state,
/// so the refusal names the value and the state it reads (review round 1).
#[test]
fn predictor_reading_a_pk_state_through_an_individual_parameter_is_refused() {
    for head in [ODE_HEAD, ANALYTIC_HEAD] {
        let head = head.replace("  KA = TVKA\n", "  KA = TVKA\n  CP = central / V\n");
        assert!(head.contains("CP = central / V"), "{head}");
        for (tail, block, other_block) in [
            (COUNT_MEAN, "[count_model]", "[binary_model]"),
            (BINARY, "[binary_model]", "[count_model]"),
        ] {
            let tail = tail.replace("central / V", "CP");
            let e = parse_err(&format!("{head}{tail}"));
            assert!(e.contains(ENDPOINT_READS_STATE), "{e}");
            assert!(
                e.contains(&format!(
                    "{block}: the predictor reads the `[individual_parameters]` value `CP`, \
                     which reads `central`, a PK state"
                )),
                "{e}"
            );
            assert!(!e.contains(other_block), "{e}");
        }
    }
}

/// A `compartments[N]` read lowers to an unbound `__cmt_N` variable, not a covariate, and
/// the endpoint compiled it as a silent `0.0` (review round 2). It is refused too, read
/// directly and through an `[individual_parameters]` value, on both engines and for every
/// key, named as written.
#[test]
fn predictor_reading_compartments_index_is_refused() {
    for head in [ODE_HEAD, ANALYTIC_HEAD] {
        let indirect_head =
            head.replace("  KA = TVKA\n", "  KA = TVKA\n  CP = compartments[1] / V\n");
        assert!(indirect_head.contains("CP = compartments[1]"), "{indirect_head}");
        for (tail, block, key) in
            [(COUNT_MEAN, "[count_model]", "`log_lambda`"), (BINARY, "[binary_model]", "`logit`")]
        {
            let direct = tail.replace("central / V", "compartments[1] / V");
            let e = parse_err(&format!("{head}{direct}"));
            assert!(e.contains(ENDPOINT_READS_STATE), "{e}");
            assert!(
                e.contains(&format!("{block}: {key} reads `compartments[1]`, a PK state")),
                "{e}"
            );
            assert!(!e.contains("__cmt_"), "{e}");
            let via = tail.replace("central / V", "CP");
            let e = parse_err(&format!("{indirect_head}{via}"));
            assert!(e.contains(ENDPOINT_READS_STATE), "{e}");
            assert!(
                e.contains(&format!(
                    "{block}: the predictor reads the `[individual_parameters]` value `CP`, \
                     which reads `compartments[1]`, a PK state"
                )),
                "{e}"
            );
        }
        let size = COUNT_SIZE.replace("depot", "compartments[0]");
        let e = parse_err(&format!("{head}{size}"));
        assert!(e.contains("[count_model]: `r` reads `compartments[0]`, a PK state"), "{e}");
    }
}

/// The negative: the same blocks reading an exposure summary from
/// `[individual_parameters]` (and a covariate) parse, on both engines.
#[test]
fn predictor_reading_an_exposure_summary_parses() {
    for head in [ODE_HEAD, ANALYTIC_HEAD] {
        for tail in [
            COUNT_MEAN.replace("central / V", "DOSE / CL"),
            COUNT_SIZE.replace("depot", "WT"),
            BINARY.replace("central / V", "DOSE / CL"),
        ] {
            let src = format!("{head}{tail}");
            if let Err(e) = parse_model_string(&src) {
                panic!("{e}\n{src}");
            }
        }
    }
}

/// The ODE model with `CP = central / V` added to `[individual_parameters]`: inert unless
/// the tail reads `CP`.
fn model_file(tail: &str) -> tempfile::NamedTempFile {
    let f = tempfile::Builder::new().suffix(".ferx").tempfile().unwrap();
    let head = ODE_HEAD.replace("  KA = TVKA\n", "  KA = TVKA\n  CP = central / V\n");
    std::fs::write(f.path(), format!("{head}{tail}")).unwrap();
    f
}

/// `ferx check` (`validate_model_file`) refuses the model with the code, the block in
/// the message, and no `E_PARSE` fallback.
#[test]
fn ferx_check_reports_the_state_read() {
    let indirect = |t: &str| t.replace("central / V", "CP");
    for (tail, block) in [
        (COUNT_MEAN.to_string(), "[count_model]"),
        (BINARY.to_string(), "[binary_model]"),
        (indirect(COUNT_MEAN), "[count_model]"),
        (indirect(BINARY), "[binary_model]"),
    ] {
        let f = model_file(&tail);
        let report = validate_model_file(f.path().to_str().unwrap(), None);
        assert!(!report.valid);
        let codes: Vec<&str> = report.diagnostics.iter().map(|d| d.code.as_str()).collect();
        assert_eq!(codes, ["E_ENDPOINT_READS_STATE"], "{:?}", report.diagnostics);
        let msg = &report.diagnostics[0].message;
        assert!(msg.starts_with(block) && msg.contains("`central`"), "{msg}");
    }
}

/// The fit and simulate entry points refuse it with the same code, before data is read.
/// `predict()` takes a `CompiledModel`, which this model cannot become.
#[test]
fn fit_and_simulate_report_the_state_read() {
    let indirect = |t: &str| t.replace("central / V", "CP");
    for (tail, block) in [
        (COUNT_MEAN.to_string(), "[count_model]"),
        (BINARY.to_string(), "[binary_model]"),
        (indirect(COUNT_MEAN), "[count_model]"),
        (indirect(BINARY), "[binary_model]"),
    ] {
        let f = model_file(&tail);
        let path = f.path().to_str().unwrap();
        let fit = run_model_with_data(path, Some("data/warfarin.csv")).unwrap_err();
        let sim = run_model_simulate(path).unwrap_err();
        for err in [fit, sim] {
            assert_eq!(err.code(), Some("E_ENDPOINT_READS_STATE"), "{err}");
            let shown = err.to_string();
            assert!(shown.contains(block) && shown.contains("`central`"), "{shown}");
        }
    }
}
