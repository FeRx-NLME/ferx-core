//! `W_OBS_CMT_UNREAD` (#3621): Gaussian observations on two or more compartments that
//! the model predicts with one output.
//!
//! The mirror of `W_PER_CMT_UNMATCHED` (`per_cmt_unmatched_tests`), whose check returns
//! early on a model with no per-CMT map, which is exactly this case. Measured at
//! `55f8ba5e4`: `pk one_cpt_oral` fitted to `data/emax_pkpd.csv` (PK on CMT 2, PD on
//! CMT 3) scored the PD rows as concentrations, with no diagnostic from `fit()` or
//! `ferx check`.
//!
//! Every population here is read through `read_population_for`, the routed reader the
//! entry points use, so endpoint rows and `[data]` renames are handled as in a fit.
use crate::api::validation::CmtConsumer;
use crate::api::{check_model_data_warnings, predict_diag, simulate_with_options_diag};
use crate::parser::model_parser::parse_full_model;
use crate::types::{CompiledModel, FitOptions, Population, WarningCode};
use crate::SimulateOptions;
use ferx_model::internal::*;
use std::io::Write;

const CODE: &str = "W_OBS_CMT_UNREAD";

/// PK on compartment 2 (5 rows), PD on compartment 3 (4 rows). `FLAG` is 0 on every
/// CMT-2 row and 1 on every CMT-3 row (the `DVID` idiom). `WT` changes within each
/// subject, so it is constant within neither compartment. `SEX` is the same on every
/// row, so it is constant within each compartment but does not tell them apart.
const OBS_2_AND_3: &str = "\
ID,TIME,DV,EVID,AMT,CMT,MDV,FLAG,WT,SEX
1,0,.,1,100,1,1,0,70,1
1,1,1.2,0,.,2,0,0,70,1
1,1,0.2,0,.,3,0,1,70,1
1,4,0.9,0,.,2,0,0,72,1
1,4,0.3,0,.,3,0,1,72,1
1,8,0.5,0,.,2,0,0,73,1
2,0,.,1,100,1,1,0,80,1
2,1,1.1,0,.,2,0,0,80,1
2,1,0.25,0,.,3,0,1,80,1
2,4,0.8,0,.,2,0,0,81,1
2,4,0.35,0,.,3,0,1,81,1
";

/// `OBS_2_AND_3` with every observation on compartment 2.
const OBS_2_ONLY: &str = "\
ID,TIME,DV,EVID,AMT,CMT,MDV
1,0,.,1,100,1,1
1,1,1.2,0,.,2,0
1,4,0.9,0,.,2,0
2,0,.,1,100,1,1
2,1,1.1,0,.,2,0
2,4,0.8,0,.,2,0
";

/// The same rows with every observation on compartment 1.
const OBS_1_ONLY: &str = "\
ID,TIME,DV,EVID,AMT,CMT,MDV
1,0,.,1,100,1,1
1,1,1.2,0,.,1,0
1,4,0.9,0,.,1,0
2,0,.,1,100,1,1
2,1,1.1,0,.,1,0
2,4,0.8,0,.,1,0
";

/// Observations on compartments 0 and 2. `CMT = 0` is NONMEM's default compartment,
/// not a second quantity.
const OBS_0_AND_2: &str = "\
ID,TIME,DV,EVID,AMT,CMT,MDV
1,0,.,1,100,1,1
1,1,1.2,0,.,0,0
1,4,0.9,0,.,2,0
2,0,.,1,100,1,1
2,1,1.1,0,.,0,0
2,4,0.8,0,.,2,0
";

/// Observations on 1 and 2, where every CMT-1 observation comes from a blank cell the
/// reader defaulted (`W_CMT_DEFAULTED`).
const OBS_DEFAULTED_1_AND_2: &str = "\
ID,TIME,DV,EVID,AMT,CMT,MDV
1,0,.,1,100,1,1
1,1,1.2,0,.,,0
1,4,0.9,0,.,2,0
2,0,.,1,100,1,1
2,1,1.1,0,.,,0
2,4,0.8,0,.,2,0
";

/// The non-defaulted twin of `OBS_DEFAULTED_1_AND_2`: the same compartments, written.
const OBS_WRITTEN_1_AND_2: &str = "\
ID,TIME,DV,EVID,AMT,CMT,MDV
1,0,.,1,100,1,1
1,1,1.2,0,.,1,0
1,4,0.9,0,.,2,0
2,0,.,1,100,1,1
2,1,1.1,0,.,1,0
2,4,0.8,0,.,2,0
";

fn csv(body: &str) -> tempfile::NamedTempFile {
    let mut f = tempfile::Builder::new().suffix(".csv").tempfile().unwrap();
    write!(f, "{body}").unwrap();
    f.flush().unwrap();
    f
}

/// The routed read, with the model's own `[data]` renames applied.
fn population(model: &CompiledModel, body: &str) -> Population {
    let f = csv(body);
    crate::api::read_population_for(
        model,
        &None,
        f.path().to_str().unwrap(),
        None,
        None,
        None,
        model.indiv_param_partials.data_renames(),
    )
    .expect("fixture CSV reads")
    .0
}

fn model_of(src: &str) -> CompiledModel {
    parse_full_model(src).unwrap_or_else(|e| panic!("fixture model parses: {e:?}\n{src}")).model
}

fn messages(model: &CompiledModel, pop: &Population) -> Vec<String> {
    check_model_data_warnings(model, pop, &model.default_params)
        .into_iter()
        .filter(|d| d.code == CODE)
        .map(|d| d.message)
        .collect()
}

/// The one finding, asserted to be alone.
fn the_message(model: &CompiledModel, body: &str) -> String {
    let msgs = messages(model, &population(model, body));
    assert_eq!(msgs.len(), 1, "expected exactly one {CODE}, got {msgs:?}");
    msgs.into_iter().next().unwrap()
}

fn assert_silent(model: &CompiledModel, body: &str, why: &str) {
    let msgs = messages(model, &population(model, body));
    assert!(msgs.is_empty(), "{why}: got {msgs:?}");
}

/// `pk one_cpt_oral` with one error model. `head` goes ahead of `[parameters]` (a
/// `[data]` block), `covs` after `[structural_model]`, `cl` is the `CL` expression.
fn pk_oral(head: &str, covs: &str, cl: &str, error: &str) -> CompiledModel {
    model_of(&format!(
        "{head}
[parameters]
  theta TVCL(1.0, 0.01, 100.0)
  theta TVV(10.0, 0.1, 1000.0)
  theta TVKA(1.0, 0.01, 10.0)
  omega ETA_CL ~ 0.09
  sigma PROP ~ 0.1 (sd)
  sigma ADD ~ 0.1 (sd)

[individual_parameters]
  CL = {cl}
  V  = TVV
  KA = TVKA

[structural_model]
  pk one_cpt_oral(cl=CL, v=V, ka=KA)
{covs}
[error_model]
{error}
"
    ))
}

fn plain_pk_oral() -> CompiledModel {
    pk_oral("", "", "TVCL * exp(ETA_CL)", "  DV ~ combined(PROP, ADD)")
}

/// A two-state `[odes]` model with one readout, `extra` added after `[odes]`.
fn ode_model(scaling: &str, error: &str) -> CompiledModel {
    model_of(&ode_src(scaling, error))
}

fn ode_src(scaling: &str, error: &str) -> String {
    format!(
        "[parameters]
  theta TVCL(1.0, 0.01, 100.0)
  theta TVV(10.0, 0.1, 1000.0)
  theta TVKA(1.0, 0.01, 10.0)
  omega ETA_CL ~ 0.09
  sigma PROP ~ 0.1 (sd)
  sigma ADD ~ 0.1 (sd)

[individual_parameters]
  CL = TVCL * exp(ETA_CL)
  V  = TVV
  KA = TVKA

[structural_model]
  ode(obs_cmt=central, states=[depot, central])

[odes]
  d/dt(depot) = -KA * depot
  d/dt(central) = KA * depot - CL/V * central

[scaling]
{scaling}

[error_model]
{error}
"
    )
}

// ---------------------------------------------------------------------------
// The rule
// ---------------------------------------------------------------------------

#[test]
fn observations_on_two_compartments_with_one_output_warn() {
    // T1. Mutation `counts.len() < 2` → `< 3` reddens this.
    let m = plain_pk_oral();
    let msg = the_message(&m, OBS_2_AND_3);
    assert!(msg.starts_with(CODE), "the message carries its own token: {msg}");
    assert!(msg.contains("2 (5 rows), 3 (4 rows)"), "names each compartment's rows: {msg}");
    assert!(msg.contains("predicted by the same output"), "{msg}");
    // Not "scored": predict() and simulate() carry the same text and score nothing.
    assert!(!msg.contains("scored"), "{msg}");
    assert!(msg.contains("[data_selection]"), "offers the one-compartment fix: {msg}");
    // `[derived]` may read `CMT` (see below), so the text must not claim nothing does.
    assert!(!msg.contains("nothing reads"), "{msg}");
    assert!(!msg.contains("W_CMT_DEFAULTED"), "no defaulted cells here: {msg}");

    let d = check_model_data_warnings(&m, &population(&m, OBS_2_AND_3), &m.default_params)
        .into_iter()
        .find(|d| d.code == CODE)
        .unwrap();
    assert!(matches!(d.severity, crate::diagnostics::Severity::Warning), "{d:?}");
}

#[test]
fn a_single_observed_compartment_is_silent() {
    // T2. Mutation `< 2` → `< 1` reddens this.
    let m = plain_pk_oral();
    assert_silent(&m, OBS_2_ONLY, "every observation on CMT 2");
    assert_silent(&m, OBS_1_ONLY, "every observation on CMT 1");
}

#[test]
fn compartment_zero_is_not_counted() {
    // T3. Mutation: drop the `c != 0` filter.
    assert_silent(&plain_pk_oral(), OBS_0_AND_2, "CMT 0 is the default compartment");
}

#[test]
fn an_observation_free_population_is_silent() {
    // T10: a population with no scored observation (doses only).
    let doses_only = "ID,TIME,DV,EVID,AMT,CMT,MDV\n1,0,.,1,100,1,1\n2,0,.,1,100,1,1\n";
    assert_silent(&plain_pk_oral(), doses_only, "no observation, no evidence");
}

// ---------------------------------------------------------------------------
// A per-CMT channel declares the compartments (T4, one fixture per channel)
// ---------------------------------------------------------------------------

/// The fixture's per-CMT channel is the only live one, so each test below reddens
/// alone when its channel stops counting.
fn assert_only_channel(model: &CompiledModel, want: CmtConsumer) {
    let opts = FitOptions::default();
    let live: Vec<CmtConsumer> = CmtConsumer::iter()
        .filter(|c| c.is_live(model, &opts) && *c != CmtConsumer::DoseCompartment)
        .collect();
    assert_eq!(live, vec![want], "fixture must make exactly {want:?} live");
}

#[test]
fn a_per_cmt_readout_is_silent() {
    let m =
        ode_model("  y[CMT=2] = central / V\n  y[CMT=3] = depot / V", "  DV ~ combined(PROP, ADD)");
    assert_only_channel(&m, CmtConsumer::PerCmtReadout);
    assert_silent(&m, OBS_2_AND_3, "y[CMT=N] gives each compartment its output");
}

#[test]
fn a_per_cmt_scaling_is_silent() {
    let m = pk_oral(
        "",
        "\n[scaling]\n  obs_scale[CMT=2] = V\n  obs_scale[CMT=3] = V * 10\n",
        "TVCL * exp(ETA_CL)",
        "  DV ~ combined(PROP, ADD)",
    );
    assert_only_channel(&m, CmtConsumer::PerCmtScaling);
    assert_silent(&m, OBS_2_AND_3, "obs_scale[CMT=N] scales each compartment");
}

#[test]
fn a_per_cmt_error_model_alone_is_silent() {
    // Accepted by design (maintainer decision 2): the user declared per-CMT intent.
    let m = ode_model(
        "  obs_scale = V",
        "  CMT=2: DV ~ proportional(PROP)\n  CMT=3: DV ~ additive(ADD)",
    );
    assert_only_channel(&m, CmtConsumer::PerCmtErrorModel);
    assert_silent(&m, OBS_2_AND_3, "CMT=N: entries declare the compartments");
}

// ---------------------------------------------------------------------------
// A data column the model reads separates the compartments
// ---------------------------------------------------------------------------

#[test]
fn a_cmt_covariate_is_silent_and_its_removal_warns() {
    // T5. Mutation: delete `output_selected_by_column`.
    let with = pk_oral(
        "",
        "\n[covariates]\n  CMT continuous\n",
        "TVCL * exp(ETA_CL) * (1 + 0.1 * CMT)",
        "  DV ~ combined(PROP, ADD)",
    );
    assert!(with.referenced_covariates.iter().any(|c| c == "CMT"), "fixture reads CMT");
    assert_silent(&with, OBS_2_AND_3, "CL reads CMT per row");
    the_message(&plain_pk_oral(), OBS_2_AND_3);
}

#[test]
fn an_error_model_selected_by_cmt_is_silent() {
    // T12: an expression read of `CMT`, the other registration path to
    // `referenced_covariates` than a `[covariates]` declaration.
    let m = pk_oral(
        "",
        "",
        "TVCL * exp(ETA_CL)",
        "  if (CMT == 2) {\n    DV ~ proportional(PROP)\n  } else {\n    DV ~ additive(ADD)\n  }",
    );
    assert!(m.referenced_covariates.iter().any(|c| c == "CMT"), "{:?}", m.referenced_covariates);
    assert_silent(&m, OBS_2_AND_3, "the error model is selected per row by CMT");
}

#[test]
fn an_output_selected_by_an_aligned_column_is_silent() {
    // T11, the `DVID` / `FLAG` idiom (maintainer decision a). `FLAG` is 0 on CMT 2 and
    // 1 on CMT 3. Mutation: delete `output_selected_by_column`.
    let m = pk_oral(
        "",
        "",
        "TVCL * exp(ETA_CL)",
        "  if (FLAG == 0) {\n    DV ~ proportional(PROP)\n  } else {\n    DV ~ additive(ADD)\n  }",
    );
    assert!(m.referenced_covariates.iter().any(|c| c == "FLAG"), "{:?}", m.referenced_covariates);
    assert_silent(&m, OBS_2_AND_3, "FLAG selects the error model and is aligned with CMT");
}

#[test]
fn a_time_varying_covariate_does_not_separate_the_compartments() {
    // T7: `WT` changes within each subject, so it is not constant per compartment. The
    // per-record snapshot is what is read, and the text is T1's.
    let m = pk_oral(
        "",
        "\n[covariates]\n  WT continuous\n",
        "TVCL * (WT / 70)",
        "  DV ~ combined(PROP, ADD)",
    );
    assert!(m.referenced_covariates.iter().any(|c| c == "WT"));
    assert_eq!(the_message(&m, OBS_2_AND_3), the_message(&plain_pk_oral(), OBS_2_AND_3));
}

#[test]
fn a_column_constant_everywhere_does_not_separate_the_compartments() {
    // Constant within each compartment but equal across them. Mutation: drop the
    // "differs between compartments" half of the gate.
    let m = pk_oral(
        "",
        "\n[covariates]\n  SEX categorical\n",
        "TVCL * (1 + 0.1 * SEX)",
        "  DV ~ combined(PROP, ADD)",
    );
    assert!(m.referenced_covariates.iter().any(|c| c == "SEX"));
    the_message(&m, OBS_2_AND_3);
}

#[test]
fn cmt_read_only_in_derived_still_warns() {
    // T6. Measured: `[derived]` built-ins do not reach `referenced_covariates`, and a
    // `[derived]` column is a post-fit output, not a prediction.
    let m = pk_oral(
        "",
        "\n[derived]\n  ISPD = CMT\n",
        "TVCL * exp(ETA_CL)",
        "  DV ~ combined(PROP, ADD)",
    );
    assert!(m.referenced_covariates.is_empty(), "{:?}", m.referenced_covariates);
    the_message(&m, OBS_2_AND_3);
}

#[test]
fn a_cmt_column_renamed_in_data_is_read_as_cmt() {
    // T13. `[data] CMT = COMP` keeps the column under its role only, so no snapshot
    // carries `COMP`. Mutation: skip the rename lookup (this one reddens).
    let renamed = OBS_2_AND_3.replacen("CMT", "COMP", 1);
    let m = pk_oral(
        "[data]\n  CMT = COMP\n",
        "",
        "TVCL * exp(ETA_CL)",
        "  if (COMP == 2) {\n    DV ~ proportional(PROP)\n  } else {\n    DV ~ additive(ADD)\n  }",
    );
    assert!(m.referenced_covariates.iter().any(|c| c == "COMP"), "{:?}", m.referenced_covariates);
    let pop = population(&m, &renamed);
    assert!(
        pop.subjects.iter().any(|s| s.obs_cmts.contains(&3)),
        "the reader must have read COMP as CMT, or this fixture tests nothing"
    );
    assert!(messages(&m, &pop).is_empty(), "COMP is the compartment: {:?}", messages(&m, &pop));

    // The lowercase spelling, read under its own name (no rename).
    let lower = OBS_2_AND_3.replacen("CMT", "cmt", 1);
    let m = pk_oral(
        "",
        "",
        "TVCL * exp(ETA_CL)",
        "  if (cmt == 2) {\n    DV ~ proportional(PROP)\n  } else {\n    DV ~ additive(ADD)\n  }",
    );
    assert_silent(&m, &lower, "a lowercase cmt read is a CMT read");
}

// ---------------------------------------------------------------------------
// The message
// ---------------------------------------------------------------------------

#[test]
fn the_advice_depends_on_the_engine() {
    // `CMT=N:` refuses to parse on a `pk` model, so it is offered on `[odes]` only.
    let pk = the_message(&plain_pk_oral(), OBS_2_AND_3);
    assert!(!pk.contains("CMT=N:"), "{pk}");
    assert!(
        pk.contains("y[CMT=N]") && pk.contains("if (CMT == N)") && pk.contains("[odes]"),
        "{pk}"
    );

    let ode = the_message(&ode_model("  obs_scale = V", "  DV ~ combined(PROP, ADD)"), OBS_2_AND_3);
    assert!(ode.contains("CMT=N:") && ode.contains("y[CMT=N]"), "{ode}");
    assert!(!ode.contains("if (CMT == N)"), "{ode}");
}

#[test]
fn defaulted_cells_are_named_only_when_the_reader_defaulted_some() {
    // Maintainer decision 3: name the defaulted rows, through the same
    // `W_CMT_DEFAULTED` predicate `W_PER_CMT_UNMATCHED` reads. On an `[odes]` model:
    // on an oral `pk` model `{1, 2}` is `W_OBS_CMT_NOT_PREDICTED`'s case.
    let m = ode_model("  obs_scale = V", "  DV ~ combined(PROP, ADD)");
    let defaulted = the_message(&m, OBS_DEFAULTED_1_AND_2);
    assert!(defaulted.contains("W_CMT_DEFAULTED"), "{defaulted}");
    assert!(defaulted.contains("1 (2 rows), 2 (2 rows)"), "{defaulted}");
    let written = the_message(&m, OBS_WRITTEN_1_AND_2);
    assert!(!written.contains("W_CMT_DEFAULTED"), "{written}");
}

#[test]
fn the_warning_classifies_by_its_own_token() {
    // Mutation: delete the `w_obs_cmt_unread` arm in `classify_warning`.
    let msg = the_message(&plain_pk_oral(), OBS_2_AND_3);
    assert_eq!(crate::types::classify_warning(&msg).category, WarningCode::DataQuality);
    let detokenised = msg.replace(CODE, "a compartment note");
    assert_ne!(
        crate::types::classify_warning(&detokenised).category,
        WarningCode::DataQuality,
        "the token must be what claims this message, not its prose: {detokenised}"
    );
}

#[test]
fn predict_and_simulate_report_it_too() {
    // T15: the bundle reaches `predict()` and `simulate()`, and the text is true there.
    let m = plain_pk_oral();
    let pop = population(&m, OBS_2_AND_3);
    let predicted = predict_diag(&m, &pop, &m.default_params).unwrap();
    assert!(predicted.warnings.iter().any(|w| w.contains(CODE)), "{:?}", predicted.warnings);
    let simulated = simulate_with_options_diag(
        &m,
        &pop,
        &m.default_params,
        1,
        &SimulateOptions { seed: Some(7), ..Default::default() },
    )
    .expect("simulate");
    assert!(simulated.warnings.iter().any(|w| w.contains(CODE)), "{:?}", simulated.warnings);

    let single = population(&m, OBS_2_ONLY);
    assert!(!predict_diag(&m, &single, &m.default_params)
        .unwrap()
        .warnings
        .iter()
        .any(|w| w.contains(CODE)));
}

// ---------------------------------------------------------------------------
// Endpoint rows (T14): not Gaussian, so not counted
// ---------------------------------------------------------------------------

#[cfg(feature = "survival")]
#[test]
fn endpoint_rows_are_not_counted() {
    // `pktte_joint`: Gaussian PK on CMT 2, TTE on CMT 3. The routed reader puts the
    // TTE rows in `obs_records`, so only CMT 2 is observed. Mutation: count
    // `obs_records` too, or read model-blind.
    let root = env!("CARGO_MANIFEST_DIR");
    let m =
        model_of(&std::fs::read_to_string(format!("{root}/examples/pktte_joint.ferx")).unwrap());
    let body = std::fs::read_to_string(format!("{root}/data/pktte_joint.csv")).unwrap();
    assert_silent(&m, &body, "TTE rows have their own prediction");

    // A Gaussian copy of the CMT-2 rows on CMT 4: the finding names 2 and 4, not 3.
    let mut lines: Vec<String> = body.lines().map(str::to_string).collect();
    let header: Vec<&str> = lines[0].split(',').collect();
    let (cmt, evid) = (
        header.iter().position(|h| *h == "CMT").unwrap(),
        header.iter().position(|h| *h == "EVID").unwrap(),
    );
    let copies: Vec<String> = lines[1..]
        .iter()
        .filter_map(|l| {
            let mut f: Vec<&str> = l.split(',').collect();
            (f[cmt] == "2" && f[evid] == "0").then(|| {
                f[cmt] = "4";
                f.join(",")
            })
        })
        .collect();
    assert!(!copies.is_empty());
    lines.extend(copies);
    let msg = the_message(&m, &(lines.join("\n") + "\n"));
    assert!(msg.contains("2 (") && msg.contains("4 ("), "{msg}");
    assert!(!msg.contains("3 ("), "the TTE compartment is not Gaussian: {msg}");
}

#[cfg(feature = "survival")]
#[test]
fn a_column_read_only_by_an_endpoint_does_not_silence_the_finding() {
    // Review round 3: `FLAG` separates the Gaussian rows on CMT 2 and 3 (0 and 1), but
    // only a `[binary_model]` on CMT 4 reads it, so the Gaussian rows still share one
    // output. Read by an individual parameter the ODE uses (`V`), the same column does
    // silence it. Mutation: let an endpoint-only covariate count.
    let binary_rows = "1,6,1,0,.,4,0,0,72,1\n2,6,0,0,.,4,0,0,81,1\n";
    let data = format!("{OBS_2_AND_3}{binary_rows}");
    let error = "DV ~ proportional(PROP)";
    let binary = "\n[binary_model]\n  cmt = 4\n  logit = log(TVKA) + 0.01 * FLAG\n";
    let endpoint_reads = model_of(&(ode_src("", error) + binary));
    assert!(endpoint_reads.referenced_covariates.iter().any(|c| c == "FLAG"));
    let msg = the_message(&endpoint_reads, &data);
    assert!(msg.contains("2 (5 rows), 3 (4 rows)") && !msg.contains("4 ("), "{msg}");

    // Review round 4: through an individual parameter only the endpoint reads, the
    // column is still endpoint-only. Mutation: seed the walk with every parameter.
    let v = "  V  = TVV\n";
    assert!(ode_src("", error).contains(v));
    let through_param = model_of(
        &(ode_src("", error).replace(v, "  V  = TVV\n  EP = 0.01 * FLAG\n")
            + &binary.replace("0.01 * FLAG", "EP")),
    );
    assert!(through_param.referenced_covariates.iter().any(|c| c == "FLAG"));
    let msg = the_message(&through_param, &data);
    assert!(msg.contains("2 (5 rows), 3 (4 rows)"), "{msg}");

    // Review round 5: a canonical PK name (`Q`) the ODE never reads is no more
    // Gaussian than `EP`. Mutation: seed the walk with every `PkParams` name.
    assert!(!ode_src("", error).contains(" Q "));
    let unused_pk_name = model_of(
        &(ode_src("", error).replace(v, "  V  = TVV\n  Q  = 0.01 * FLAG\n")
            + &binary.replace("0.01 * FLAG", "Q")),
    );
    let msg = the_message(&unused_pk_name, &data);
    assert!(msg.contains("2 (5 rows), 3 (4 rows)"), "{msg}");

    let gaussian_reads =
        model_of(&(ode_src("", error).replace(v, "  V  = TVV * (1 + 0.01 * FLAG)\n") + binary));
    assert_silent(&gaussian_reads, &data, "FLAG separates the outputs");
}

#[test]
fn a_column_read_by_an_overwritten_assignment_does_not_silence_the_finding() {
    // Review round 6: `V = 1 + FLAG` is overwritten by `V = TVV` before anything reads
    // `V`, so `FLAG` reaches no prediction and CMT 2 and 3 still share one output.
    // Reading `V` back (`V = TVV * V`) keeps it live, and an `if` that may not run
    // overwrites nothing. Mutation: skip the kill, or kill on a self-read.
    let error = "  DV ~ proportional(PROP)";
    let v = "  V  = TVV\n";
    let with = |params: &str| model_of(&ode_src("  obs_scale = V", error).replace(v, params));
    let dead = with("  V  = 1 + 0.01 * FLAG\n  V  = TVV\n");
    assert!(dead.referenced_covariates.iter().any(|c| c == "FLAG"));
    let msg = the_message(&dead, OBS_2_AND_3);
    assert!(msg.contains("2 (5 rows), 3 (4 rows)"), "{msg}");

    let self_read = with("  V  = 1 + 0.01 * FLAG\n  V  = TVV * V\n");
    assert_silent(&self_read, OBS_2_AND_3, "V reads the FLAG-dependent value");
    let conditional = with("  V  = 1 + 0.01 * FLAG\n  if (TVV > 100) {\n    V = TVV\n  }\n");
    assert_silent(&conditional, OBS_2_AND_3, "the if may leave V = 1 + FLAG");
}

#[test]
fn a_selector_missing_on_every_row_separates_nothing() {
    // Review round 8: one Gaussian row on each of CMT 2 and 3, `FLAG` blank on both. A
    // blank reads as NaN and NaN differs from itself, so the column looked like one
    // distinct value per compartment. Mutation: drop the `is_finite` filter.
    let v = "  V  = TVV\n";
    let reads_flag = model_of(
        &ode_src("  obs_scale = V", "  DV ~ proportional(PROP)")
            .replace(v, "  V  = TVV * (1 + 0.01 * FLAG)\n"),
    );
    let sparse = "ID,TIME,DV,EVID,AMT,CMT,MDV,FLAG\n1,0,.,1,100,1,1,.\n1,1,1.2,0,.,2,0,.\n1,2,0.2,0,.,3,0,.\n";
    let pop = population(&reads_flag, sparse);
    // Constant per subject, so the subject-level value stands for both rows.
    let flag = pop.subjects[0].covariates.get("FLAG").copied();
    assert!(flag.is_some_and(f64::is_nan), "fixture: {flag:?}");
    let msg = the_message(&reads_flag, sparse);
    assert!(msg.contains("2 (1 rows), 3 (1 rows)"), "{msg}");
}

#[test]
fn an_if_else_assigning_in_every_arm_overwrites_too() {
    // Review round 7: an `if` / `else` that assigns `V` in both arms kills the earlier
    // `V = 1 + FLAG` as a plain assignment does, and an assignment a later one in the same
    // arm overwrites is dead there. Mutation: union the after-set into an `if` with an
    // `else`, or run the arm without killing (the `if` without `else` above stays silent).
    let error = "  DV ~ proportional(PROP)";
    let v = "  V  = TVV\n";
    let with = |params: &str| model_of(&ode_src("  obs_scale = V", error).replace(v, params));
    let every_arm = with(
        "  V  = 1 + 0.01 * FLAG\n  if (TVV > 100) {\n    V = TVV\n  } else {\n    V = 2 * TVV\n  }\n",
    );
    assert!(every_arm.referenced_covariates.iter().any(|c| c == "FLAG"));
    let msg = the_message(&every_arm, OBS_2_AND_3);
    assert!(msg.contains("2 (5 rows), 3 (4 rows)"), "{msg}");

    let dead_in_arm = with(
        "  if (TVV > 100) {\n    V = 1 + 0.01 * FLAG\n    V = TVV\n  } else {\n    V = 2 * TVV\n  }\n",
    );
    let msg = the_message(&dead_in_arm, OBS_2_AND_3);
    assert!(msg.contains("2 (5 rows), 3 (4 rows)"), "{msg}");

    let one_arm_reads = with(
        "  V  = 1 + 0.01 * FLAG\n  if (TVV > 100) {\n    V = TVV\n  } else {\n    V = 2 * V\n  }\n",
    );
    assert_silent(&one_arm_reads, OBS_2_AND_3, "the else arm reads V = 1 + FLAG");
    let condition_reads =
        with("  if (FLAG > 0) {\n    V = TVV\n  } else {\n    V = 2 * TVV\n  }\n");
    assert_silent(&condition_reads, OBS_2_AND_3, "FLAG chooses V");
}

// ---------------------------------------------------------------------------
// `W_OBS_CMT_NOT_PREDICTED`: an observation on a `pk` compartment other than central
// ---------------------------------------------------------------------------

const NOT_PREDICTED: &str = "W_OBS_CMT_NOT_PREDICTED";

fn codes(model: &CompiledModel, body: &str) -> Vec<(String, String)> {
    check_model_data_warnings(model, &population(model, body), &model.default_params)
        .into_iter()
        .filter(|d| d.code == CODE || d.code == NOT_PREDICTED)
        .map(|d| (d.code, d.message))
        .collect()
}

/// The one `W_OBS_CMT_NOT_PREDICTED`, asserted to be the only finding of either code.
fn not_predicted(model: &CompiledModel, body: &str) -> String {
    let found = codes(model, body);
    assert_eq!(found.len(), 1, "expected exactly one finding, got {found:?}");
    assert_eq!(found[0].0, NOT_PREDICTED, "{found:?}");
    found[0].1.clone()
}

fn assert_no_finding(model: &CompiledModel, body: &str, why: &str) {
    let found = codes(model, body);
    assert!(found.is_empty(), "{why}: got {found:?}");
}

/// A closed-form `pk` model with one error model.
fn pk(structural: &str, params: &str) -> CompiledModel {
    model_of(&format!(
        "[parameters]
  theta TVCL(1.0, 0.01, 100.0)
  theta TVV(10.0, 0.1, 1000.0)
  theta TVKA(1.0, 0.01, 10.0)
  theta TVQ(1.0, 0.01, 100.0)
  theta TVV2(20.0, 0.1, 1000.0)
  omega ETA_CL ~ 0.09
  sigma PROP ~ 0.1 (sd)

[individual_parameters]
  CL = TVCL * exp(ETA_CL)
  V  = TVV
  KA = TVKA
  Q  = TVQ
  V2 = TVV2

[structural_model]
  pk {structural}({params})

[error_model]
  DV ~ proportional(PROP)
"
    ))
}

/// Observations on compartment 3 only (the peripheral of a two-compartment oral model).
const OBS_3_ONLY: &str = "\
ID,TIME,DV,EVID,AMT,CMT,MDV
1,0,.,1,100,1,1
1,1,1.2,0,.,3,0
1,4,0.9,0,.,3,0
2,0,.,1,100,1,1
2,1,1.1,0,.,3,0
";

/// No `CMT` column: every row is defaulted to compartment 1 (`W_CMT_DEFAULTED`).
const OBS_NO_CMT_COLUMN: &str = "\
ID,TIME,DV,EVID,AMT,MDV
1,0,.,1,100,1
1,1,1.2,0,.,0
1,4,0.9,0,.,0
2,0,.,1,100,1
2,1,1.1,0,.,0
";

/// Observations on 1 and 2 with `FLAG` = 0 on every CMT-1 row and 1 on every CMT-2 row.
const OBS_1_AND_2_FLAG: &str = "\
ID,TIME,DV,EVID,AMT,CMT,MDV,FLAG
1,0,.,1,100,1,1,0
1,1,1.2,0,.,1,0,0
1,4,0.9,0,.,2,0,1
2,0,.,1,100,1,1,0
2,1,1.1,0,.,1,0,0
2,4,0.8,0,.,2,0,1
";

/// Doses into the depot and into central, observations on central: the ferx-r
/// `bioavailability` / `warfarin_logit_f` shape (ferx-r #878), which must stay silent.
const ORAL_AND_IV_DOSES_OBS_2: &str = "\
ID,TIME,DV,EVID,AMT,CMT,MDV
1,0,.,1,100,1,1
1,1,1.2,0,.,2,0
1,4,0.9,0,.,2,0
2,0,.,1,100,2,1
2,1,1.1,0,.,2,0
2,4,0.8,0,.,2,0
";

#[test]
fn an_observation_on_the_oral_depot_warns_even_alone() {
    // T16. Mutation: put this arm behind the first arm's `counts.len() < 2`.
    let m = plain_pk_oral();
    let msg = not_predicted(&m, OBS_1_ONLY);
    assert!(msg.starts_with(NOT_PREDICTED), "{msg}");
    assert!(msg.contains("1 (depot, 4 rows)"), "names CMT 1 as the depot: {msg}");
    assert!(msg.contains("`pk one_cpt_oral`"), "{msg}");
    assert!(msg.contains("central concentration (compartment 2)"), "{msg}");
    assert!(msg.contains("NONMEM"), "says what NONMEM reads: {msg}");
    assert!(msg.contains("on CMT 2 (or 0)"), "gives the recode: {msg}");
    assert!(!msg.contains("same output"), "not the first arm's text: {msg}");
    assert_no_finding(&m, OBS_2_ONLY, "CMT 2 is central on an oral model");
    assert_no_finding(&m, OBS_0_AND_2, "CMT 0 is the default compartment");
}

#[test]
fn an_observation_on_central_of_an_iv_model_is_silent() {
    // T17. Mutation: hard-code central as compartment 2.
    let m = pk("one_cpt_iv", "cl=CL, v=V");
    assert_no_finding(&m, OBS_1_ONLY, "CMT 1 is central on an IV model");
}

#[test]
fn an_observation_on_a_peripheral_names_it_and_not_the_depot() {
    // T18. Mutation: report CMT 1 only.
    let m = pk("two_cpt_oral", "cl=CL, v1=V, q=Q, v2=V2, ka=KA");
    let msg = not_predicted(&m, OBS_3_ONLY);
    assert!(msg.contains("3 (peripheral, 3 rows)"), "{msg}");
    assert!(!msg.contains("depot"), "{msg}");
}

#[test]
fn the_depot_finding_replaces_the_shared_output_one() {
    // T19. `{1, 2}` on an oral model: both findings hold, only the more specific one is
    // emitted, naming CMT 1 alone. Mutation: drop the early return.
    let m = plain_pk_oral();
    let msg = not_predicted(&m, OBS_WRITTEN_1_AND_2);
    assert!(msg.contains("1 (depot, 2 rows)") && !msg.contains("2 (2 rows"), "{msg}");
    // Its negative: `{2, 3}` on `one_cpt_oral`, where 3 is past the model's two
    // compartments, is the first arm's case and only the first arm's.
    let found = codes(&m, OBS_2_AND_3);
    assert_eq!(found.len(), 1, "{found:?}");
    assert_eq!(found[0].0, CODE, "{found:?}");
}

#[test]
fn a_compartment_past_the_model_is_still_reported_beside_the_depot() {
    // `{1, 3}` on `one_cpt_oral` (review round 2): CMT 1 is the depot, and CMT 3, past the
    // model's two compartments, still shares the one output. Both findings, the shared-
    // output one naming both compartments. Mutation: let the depot finding always replace
    // the other.
    let m = plain_pk_oral();
    let body = "ID,TIME,DV,EVID,AMT,CMT,MDV\n1,0,.,1,100,1,1\n1,1,1.2,0,.,1,0\n1,4,0.3,0,.,3,0\n1,8,0.2,0,.,3,0\n";
    let found = codes(&m, body);
    assert_eq!(found.len(), 2, "{found:?}");
    assert_eq!(found[0].0, NOT_PREDICTED, "{found:?}");
    assert!(found[0].1.contains("1 (depot, 1 rows)") && !found[0].1.contains("3 ("), "{found:?}");
    assert_eq!(found[1].0, CODE, "{found:?}");
    assert!(found[1].1.contains("1 (1 rows), 3 (2 rows)"), "{found:?}");
}

#[test]
fn defaulted_cmt_cells_are_not_reported_as_the_depot() {
    // NONMEM reads a blank `CMT`, or a dataset without the column, from its default
    // observation compartment, which is central. Mutation: drop the
    // `defaulted && c == 1` exclusion.
    let m = plain_pk_oral();
    assert!(population(&m, OBS_NO_CMT_COLUMN)
        .warnings
        .iter()
        .any(|w| w.starts_with("W_CMT_DEFAULTED")));
    assert_no_finding(&m, OBS_NO_CMT_COLUMN, "the defaulted rows are central in NONMEM too");
}

#[test]
fn a_defaulted_dose_cell_does_not_hide_written_depot_observations() {
    // Review round 1: only the dose row's cell is blank; the observations say CMT 1.
    // Mutation: suppress on the population-wide `W_CMT_DEFAULTED` bit.
    let m = plain_pk_oral();
    let body = "ID,TIME,DV,EVID,AMT,CMT,MDV\n1,0,.,1,100,,1\n1,1,1.2,0,.,1,0\n1,4,0.9,0,.,1,0\n";
    assert!(population(&m, body).warnings.iter().any(|w| w.starts_with("W_CMT_DEFAULTED")));
    assert!(not_predicted(&m, body).contains("1 (depot, 2 rows)"));
}

#[test]
fn blank_and_written_depot_observations_count_only_the_written_ones() {
    // One blank observation cell (central in NONMEM) beside two written 1s.
    let m = plain_pk_oral();
    let body =
        "ID,TIME,DV,EVID,AMT,CMT,MDV\n1,0,.,1,100,1,1\n1,1,1.2,0,.,,0\n1,4,0.9,0,.,1,0\n1,8,0.5,0,.,1,0\n";
    assert!(not_predicted(&m, body).contains("1 (depot, 2 rows)"));
}

#[test]
fn the_reader_count_of_defaulted_observations_is_read_back() {
    // `defaulted_obs_rows` parses the reader's `W_CMT_DEFAULTED` text; a rewording of
    // that message must redden here rather than silently count 0.
    let m = plain_pk_oral();
    let pop = population(&m, OBS_NO_CMT_COLUMN);
    assert_eq!(crate::api::validation::defaulted_obs_rows(&pop), 3, "{:?}", pop.warnings);
    assert_eq!(crate::api::validation::defaulted_obs_rows(&population(&m, OBS_1_ONLY)), 0);
}

#[test]
fn doses_into_depot_and_central_with_central_observations_are_silent() {
    // ferx-r #878's `bioavailability` / `warfarin_logit_f` shape: the negative control.
    assert_no_finding(&plain_pk_oral(), ORAL_AND_IV_DOSES_OBS_2, "observations on central");
}

#[test]
fn a_per_cmt_scaling_does_not_make_the_depot_predicted() {
    // `obs_scale[CMT=1]` divides the central prediction; the CMT-1 rows are still not
    // the depot. Mutation: let a declared per-CMT set silence this arm (review round 1).
    let m = pk_oral(
        "",
        "\n[scaling]\n  obs_scale[CMT=1] = V\n",
        "TVCL * exp(ETA_CL)",
        "  DV ~ combined(PROP, ADD)",
    );
    assert!(not_predicted(&m, OBS_1_ONLY).contains("1 (depot, 4 rows)"));
}

#[test]
fn a_per_cmt_readout_of_the_depot_is_silent() {
    // `y[CMT=1]` states what CMT 1 is: the readout is the user's, not the closed form's.
    let m = pk_oral(
        "",
        "\n[scaling]\n  y[CMT=1] = DEPOT / V\n  y[CMT=2] = CENTRAL / V\n",
        "TVCL * exp(ETA_CL)",
        "  DV ~ combined(PROP, ADD)",
    );
    assert!(m.analytic_readout.is_some(), "fixture must carry the per-CMT readout");
    assert_no_finding(&m, OBS_WRITTEN_1_AND_2, "y[CMT=1] predicts CMT 1");
}

#[test]
fn a_column_separating_depot_and_central_rows_silences_the_depot_finding_too() {
    // Maintainer decision a applies to both arms: `FLAG` is 0 on CMT 1 and 1 on CMT 2
    // and selects the error model. Mutation: run the gate after the depot arm (review
    // round 1).
    let m = pk_oral(
        "",
        "",
        "TVCL * exp(ETA_CL)",
        "  if (FLAG == 0) {\n    DV ~ proportional(PROP)\n  } else {\n    DV ~ additive(ADD)\n  }",
    );
    assert_no_finding(&m, OBS_1_AND_2_FLAG, "FLAG separates the compartments");
    // Its negative: one CMT-2 row with FLAG 0, so FLAG no longer separates them.
    let misaligned = OBS_1_AND_2_FLAG.replace("2,4,0.8,0,.,2,0,1", "2,4,0.8,0,.,2,0,0");
    assert!(not_predicted(&m, &misaligned).contains("1 (depot"));
}

#[test]
fn a_column_constant_on_a_single_compartment_does_not_silence_it() {
    // On one observed compartment every constant column trivially "separates" it, so
    // the gate needs two. Mutation: drop `cmts.len() >= 2` from the gate.
    let m = pk_oral(
        "",
        "\n[covariates]\n  SEX categorical\n",
        "TVCL * (1 + 0.1 * SEX)",
        "  DV ~ combined(PROP, ADD)",
    );
    let body = "ID,TIME,DV,EVID,AMT,CMT,MDV,SEX\n1,0,.,1,100,1,1,1\n1,1,1.2,0,.,1,0,1\n2,0,.,1,100,1,1,1\n2,1,1.1,0,.,1,0,1\n";
    assert!(not_predicted(&m, body).contains("1 (depot, 2 rows)"));
}

#[test]
fn an_odes_model_states_its_own_readout() {
    // Mutation: drop the `is_ode_based` clause.
    let m = ode_model("  obs_scale = V", "  DV ~ combined(PROP, ADD)");
    assert_no_finding(&m, OBS_1_ONLY, "an [odes] model reads its obs_cmt");
}

#[test]
fn pk_and_ode_template_spellings_report_the_same_compartments() {
    // TeunP's review: `ode_template one_cpt_oral` is the same closed form, numbering and
    // prediction as `pk one_cpt_oral`, so it reports the same depot rows, naming its own
    // spelling. A uniform `y = …` readout on the template still gives every row one
    // prediction and warns, worded for the readout, as on `pk` (review round 6); the
    // hand-written `[odes]` twin, above, numbers its own states and is silent. Mutation:
    // drop the template branch, or read the template's layout from `pk_model`.
    let closed = pk("one_cpt_oral", "cl=CL, v=V, ka=KA");
    let src = |extra: &str| {
        let closed_src = format!(
            "{}{extra}",
            "[parameters]\n  theta TVCL(1.0, 0.01, 100.0)\n  theta TVV(10.0, 0.1, 1000.0)\n  \
             theta TVKA(1.0, 0.01, 10.0)\n  omega ETA_CL ~ 0.09\n  sigma PROP ~ 0.1 (sd)\n\n\
             [individual_parameters]\n  CL = TVCL * exp(ETA_CL)\n  V  = TVV\n  KA = TVKA\n\n\
             [structural_model]\n  ode_template one_cpt_oral(cl=CL, v=V, ka=KA)\n\n\
             [error_model]\n  DV ~ proportional(PROP)\n"
        );
        model_of(&closed_src)
    };
    let template = src("");
    for data in [OBS_1_ONLY, OBS_WRITTEN_1_AND_2] {
        let (p, t) = (not_predicted(&closed, data), not_predicted(&template, data));
        assert!(p.contains("`pk one_cpt_oral`"), "{p}");
        assert!(t.contains("`ode_template one_cpt_oral`") && !t.contains("`pk "), "{t}");
        let rows = |m: &str| m[..m.find(" of `").unwrap()].to_string();
        assert_eq!(rows(&p), rows(&t));
        assert!(t.contains("compartment 2)"), "{t}");
    }
    assert_no_finding(&template, OBS_2_ONLY, "central on the template");
    let readout = src("\n[scaling]\n  y = central / V\n");
    let t = not_predicted(&readout, OBS_1_ONLY);
    assert!(t.contains("`ode_template one_cpt_oral`, whose `y = …` readout"), "{t}");
    assert!(t.contains("record them on CMT 2"), "{t}");
}

#[test]
fn a_readout_that_reads_cmt_chooses_its_own_prediction() {
    // Review round 7: `y = if (CMT == 1) …` predicts the depot for the CMT-1 rows, so they
    // are predicted, even with no second compartment for the column gate to separate.
    // Mutation: drop the CMT-read return, or run it only on two or more compartments.
    let readout = |y: &str| {
        pk_oral(
            "",
            &format!("\n[scaling]\n  y = {y}\n"),
            "TVCL * exp(ETA_CL)",
            "  DV ~ combined(PROP, ADD)",
        )
    };
    let by_cmt = readout("if (CMT == 1) DEPOT / V else CENTRAL / V");
    assert!(by_cmt.referenced_covariates.iter().any(|c| c.eq_ignore_ascii_case("CMT")));
    assert_no_finding(&by_cmt, OBS_1_ONLY, "the readout predicts the depot on CMT 1");
    assert!(not_predicted(&readout("CENTRAL / V"), OBS_1_ONLY).contains("1 (depot, 4 rows)"));
}

#[test]
fn a_uniform_readout_still_reports_the_depot_rows() {
    // Review round 6: `y = central / V` predicts the same for every row, so written CMT-1
    // rows are as unpredicted as without it, and only a per-CMT `y[CMT=N]` (above) says
    // what CMT 1 is. The message names the readout, not "the central concentration".
    // Mutation: let any analytic readout silence the arm, or word both alike.
    let uniform = pk_oral(
        "",
        "\n[scaling]\n  y = CENTRAL / V\n",
        "TVCL * exp(ETA_CL)",
        "  DV ~ combined(PROP, ADD)",
    );
    assert!(uniform.analytic_readout.is_some(), "fixture must carry the uniform readout");
    let msg = not_predicted(&uniform, OBS_WRITTEN_1_AND_2);
    assert!(msg.contains("1 (depot") && !msg.contains("2 (central"), "{msg}");
    assert!(msg.contains("whose `y = …` readout gives one prediction"), "{msg}");
    assert!(msg.contains("If they are what that readout predicts, record them on CMT 2"));
    assert!(!msg.contains("central concentration"), "{msg}");
    let default = not_predicted(&plain_pk_oral(), OBS_WRITTEN_1_AND_2);
    assert!(default.contains("predicts the central concentration (compartment 2)"));
    assert!(!default.contains("readout gives"), "{default}");
}

#[test]
fn the_depot_warning_classifies_by_its_own_token() {
    // Mutation: drop `w_obs_cmt_not_predicted` from the token arm.
    let msg = not_predicted(&plain_pk_oral(), OBS_1_ONLY);
    assert_eq!(crate::types::classify_warning(&msg).category, WarningCode::DataQuality);
    let detokenised = msg.replace(NOT_PREDICTED, "a compartment note");
    assert_ne!(
        crate::types::classify_warning(&detokenised).category,
        WarningCode::DataQuality,
        "{detokenised}"
    );
}
