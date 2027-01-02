//! Model/data validation gauntlet shared verbatim by `fit()`/`fit_inner()`
//! and the `ferx check` orchestrator (`validate_model_file`). Pure predicate
//! functions returning `Vec<Diagnostic>` / `Option<String>` — no panicking
//! wrappers (#898) — no numerical surface, no f64 arithmetic reordered by this move.
//!
//! Extracted verbatim from `api.rs`; every path stays resolvable through the
//! `pub` / `pub(crate)` re-exports in the parent module.
use super::*;
use crate::cold_sort::ColdSort;
#[allow(unused_imports)]
use ferx_model::internal::*;
use ferx_model::math::PortableMath;

#[cfg(all(test, feature = "markov"))]
pub(crate) use crate::model_checks::check_ctmm_time_dependent_pk;
#[cfg(feature = "markov")]
pub(crate) use crate::model_checks::check_ctmm_time_dependent_pk_diags;
#[cfg(feature = "survival")]
pub(crate) use crate::model_checks::check_survival_tv_covariates;
/// Does this identifier read as a random-effect name (`ETA_CL`, `eta_v`,
/// `KAPPA_CL`)?
///
/// A random effect exists only because an `omega` / `kappa` line declares it —
/// there is no reserved prefix — so an identifier that *looks* like one but binds
/// to nothing is far more likely a forgotten declaration than a covariate the data
/// was supposed to carry. Since #989 dropped the parse-time `No omega parameters
/// defined` rejection, this heuristic is what keeps a model whose whole `omega`
/// block was deleted from silently resolving its etas as covariate columns.
/// Prefix-only and case-insensitive; a genuine `ETA_CL` *column* in the data
/// resolves normally and never reaches this predicate.
pub(crate) use crate::model_checks::{
    bound_level_columns, check_covariate_levels, check_covariate_model_bound,
    check_dose_compartments, check_endpoint_routing, check_level_index_columns, check_level_labels,
    check_modeled_dose_rates, check_ode_method_linear, model_scores_gaussian_observations,
    LevelDataEntry,
};

pub(crate) fn is_random_effect_shaped(name: &str) -> bool {
    let upper = name.to_ascii_uppercase();
    upper.starts_with("ETA") || upper.starts_with("KAPPA")
}

/// The model's unresolved identifiers that read as random-effect names.
///
/// Data-independent: reads `referenced_covariates`, which holds every identifier
/// the parser could not bind to a theta, a declared eta/kappa, or a built-in.
pub(crate) fn undeclared_random_effect_names(model: &CompiledModel) -> Vec<&str> {
    model
        .referenced_covariates
        .iter()
        .map(|s| s.as_str())
        .filter(|n| is_random_effect_shaped(n))
        .collect()
}

/// Message body shared by the data-present error and the data-absent warning, so
/// the two cannot drift apart.
pub(crate) fn undeclared_random_effect_message(names: &[&str]) -> String {
    format!(
        "Model references {} as {} but no `omega` / `kappa` declaration defines {}. \
         Declare the random effect in [parameters] (e.g. `omega {} ~ 0.09`), or — if this \
         is meant to be a data column — add that column to the data file. A model with no \
         random effects at all is valid (#989): to make it fixed-effects-only, drop the \
         `exp({})` term as well as the omega line.",
        names.join(", "),
        if names.len() == 1 { "a random effect" } else { "random effects" },
        if names.len() == 1 { "it" } else { "them" },
        names[0],
        names[0],
    )
}

/// Fail early if the model references covariates that the data doesn't carry.
/// Case-sensitive: `CRCL` and `crcl` are distinct names. A missing covariate used to
/// evaluate silently to zero, leaving fits stuck at the initial estimates.
///
/// Unresolved names that read as random effects get their own `E_ETA_NOT_DECLARED`
/// diagnostic, pushed first so [`first_error`](crate::diagnostics::first_error) (what
/// `fit()` reports) surfaces it. Of the rest, a name that is an exact header of the
/// file the population was read from gets `E_MISSING_COVARIATE` text (the reader did
/// not take the column, #1936); other names keep the historical message byte-for-byte.
///
/// "Carries" means the *predictor* can resolve the name: a name every subject carries
/// in its `Subject::covariates` map counts as present even if `Population::covariate_names`
/// is empty (in-memory populations): without that, `predict()` gaining this check (#1028)
/// would have started panicking on those callers. A name missing from some subject is
/// missing (#2181), since the predictor reads it as 0 there.
///
/// A bound level block's synthesized index column is never named here:
/// [`check_level_index_columns`] reports an unbound population first (#1647).
pub(crate) fn check_covariates(model: &CompiledModel, population: &Population) -> Vec<Diagnostic> {
    let level_columns = bound_level_columns(model);
    let missing: Vec<&str> = model
        .referenced_covariates
        .iter()
        .filter(|name| !population_carries(population, name))
        .filter(|name| !level_columns.iter().any(|(_, c)| c == *name))
        .map(|s| s.as_str())
        .collect();

    if missing.is_empty() {
        return Vec::new();
    }

    let (eta_shaped, plain): (Vec<&str>, Vec<&str>) =
        missing.iter().partition(|n| is_random_effect_shaped(n));

    let mut diags = Vec::new();
    if !eta_shaped.is_empty() {
        diags.push(
            Diagnostic::error("E_ETA_NOT_DECLARED", undeclared_random_effect_message(&eta_shaped))
                .with_block("parameters")
                .with_suggestion(format!("declare `omega {} ~ <variance>`", eta_shaped[0])),
        );
    }

    // A name that is an exact header of the file this population was read from is
    // not missing from the data: the reader that built the population did not take
    // it as a covariate. A model-aware read takes every column the model
    // references (#1936), so this is reachable only from a model-free
    // `read_nonmem_csv*` population handed to `fit()`. It gets its own message;
    // the historical text below keeps every other name byte-for-byte. An in-memory
    // population (`input_columns` empty) and a case-differing spelling stay there.
    // So does a header some map of the population holds (#2671): the reader *did*
    // take that column, and a population later edited in code to drop it from one
    // map is missing it there, not unread.
    let (unread, plain): (Vec<&str>, Vec<&str>) = plain.iter().partition(|n| {
        population.input_columns.iter().any(|h| h == *n)
            && !population.subjects.iter().any(|s| {
                s.covariates.contains_key(**n) || s.record_maps().any(|m| m.contains_key(**n))
            })
    });

    if !plain.is_empty() {
        diags.push(missing_covariate_diagnostic(population, &plain));
    }
    if !unread.is_empty() {
        diags.push(unread_column_diagnostic(&unread));
    }
    diags
}

/// Refuse every `[derived]` read no subject can resolve (#3445): a name that is not
/// an individual parameter, compartment, built-in or earlier `[derived]` column
/// (the parser's `derived_data_names`) and that no subject carries as a covariate,
/// under any spelling `[derived]` resolves. Evaluation reads such a name as 0, so
/// `if (FOO == 2) …` gave a plausible wrong value with no warning. A name some
/// subject carries is not refused: one missing from other subjects is the
/// `W_COVARIATE_MISSING` case. An empty population evaluates nothing.
pub(crate) fn check_derived_names(
    model: &CompiledModel, population: &Population,
) -> Vec<Diagnostic> {
    if population.subjects.is_empty() {
        return Vec::new();
    }
    let keys: std::collections::BTreeSet<&str> = population
        .subjects
        .iter()
        .flat_map(|s| std::iter::once(&s.covariates).chain(s.record_maps()))
        .flat_map(|m| m.keys().map(String::as_str))
        .collect();
    let mut diags: Vec<Diagnostic> = model
        .derived_data_names()
        .iter()
        .filter(|(_, name)| !keys.iter().any(|k| crate::columns::column_read_resolves(k, name)))
        .map(|(column, name)| derived_unknown_name(model, population, &keys, column, name))
        .collect();
    diags.extend(derived_ambiguous_names(model, population));
    diags
}

/// `E_DERIVED_AMBIGUOUS_NAME` for each `[derived]` read that two or more columns of
/// one subject map resolve, none spelt as the read (#3474): evaluation would read
/// `NaN` there. Every read that reaches the data (`derived_reads`, not
/// `derived_data_names`: a covariate shadows an individual parameter), checked per
/// map, as `derived_lookup` sees one map per row: `Wt` on one subject and `wT` on
/// another are each unique. One diagnostic per distinct set of names, naming the
/// first subject that carries it.
fn derived_ambiguous_names(model: &CompiledModel, population: &Population) -> Vec<Diagnostic> {
    use crate::columns::{ambiguous_column_message, column_match, ColumnMatch};
    let mut diags = Vec::new();
    for name in model.derived_reads() {
        let mut sets: Vec<(Vec<&str>, &str)> = Vec::new();
        for (map, id) in population.subjects.iter().flat_map(|s| {
            std::iter::once(&s.covariates).chain(s.record_maps()).map(move |m| (m, s.id.as_str()))
        }) {
            if let ColumnMatch::Ambiguous(names) =
                column_match(map.keys().map(|k| (k.as_str(), ())), name)
            {
                if !sets.iter().any(|(n, _)| *n == names) {
                    sets.push((names, id));
                }
            }
        }
        for (names, id) in sets {
            let head = format!("[derived] reads `{name}` at subject `{id}`");
            diags.push(
                Diagnostic::error(
                    "E_DERIVED_AMBIGUOUS_NAME",
                    format!("{}.", ambiguous_column_message(&head, "data columns", &names)),
                )
                .with_block("derived")
                .with_suggestion(format!(
                    "write one of {} as it is spelt",
                    crate::levels::and_list(&names)
                )),
            );
        }
    }
    diags
}

/// The message and suggestion of a `[derived]` read spelt `__cmt_…` (prefix in any case)
/// that `compartments[i]` would not emit (#3462), `None` for any other name; `head` is
/// the message's opening. Three classes: digits naming an index `compartments[i]` accepts
/// (`__cmt_03`, `__CMT_1`); digits past `MAX_CMT_INDEX` (`__cmt_300`), whose index text
/// is the digits themselves, never a parsed number, so an overflow reaches the message
/// intact; no digits (`__cmt_`, `__cmt_x`), which name no index.
fn derived_cmt_refusal(head: &str, name: &str) -> Option<(String, String)> {
    use crate::parser::model_parser::MAX_CMT_INDEX as MAX;
    let suffix = crate::parser::model_parser::cmt_prefix_suffix(name)?;
    if suffix.is_empty() || !suffix.bytes().all(|b| b.is_ascii_digit()) {
        return Some((
            format!(
                "{head}, which is not a compartment read: the `__cmt_` prefix names one by its \
                 index, and `{name}` carries none. Read a compartment as `compartments[i]`, \
                 with `i` a literal integer from 0 to {MAX}."
            ),
            "write `compartments[i]`".to_string(),
        ));
    }
    let index = match suffix.trim_start_matches('0') {
        "" => "0",
        i => i,
    };
    Some(if index.parse::<usize>().is_ok_and(|i| i <= MAX) {
        (
            format!("{head}, a compartment read written by hand: write `compartments[{index}]`."),
            format!("write `compartments[{index}]`"),
        )
    } else {
        (
            format!(
                "{head}, a compartment read written by hand whose index {index} exceeds the \
                 maximum ({MAX}): use `compartments[0]` through `compartments[{MAX}]`."
            ),
            format!("use an index from 0 to {MAX}"),
        )
    })
}

/// The `E_DERIVED_UNKNOWN_NAME` of `check_derived_names` for `column` reading `name`.
/// Six input classes, decided in this order: a hand-written `__cmt_` name that
/// `compartments[i]` would not emit (`derived_cmt_refusal`, #3462; first, so an
/// undeclared header in that spelling gets it too); a wrong-case spelling of a name that
/// exists (it resolves only verbatim, all upper or all lower case); a header of the data
/// the reader did not keep as a covariate, a record column (no remedy, #3454 review) or
/// another one, the `iov_column` included (declare it, #3452); a header the `[data]`
/// block renames away, read under its new name only (#3452); a near miss (edit
/// distance ≤ 2); none of these.
fn derived_unknown_name(
    model: &CompiledModel, population: &Population, keys: &std::collections::BTreeSet<&str>,
    column: &str, name: &str,
) -> Diagnostic {
    use crate::parser::model_parser::DERIVED_BUILTIN_VARS;
    let candidates: Vec<&str> = keys
        .iter()
        .copied()
        .chain(model.indiv_param_names.iter().map(String::as_str))
        .chain(model.derived_state_names().iter().map(String::as_str))
        .chain(DERIVED_BUILTIN_VARS.iter().copied())
        // Only a column defined before this one resolves, so only those are advice.
        .chain(model.derived_exprs.iter().map(|s| s.name.as_str()).take_while(|n| *n != column))
        .collect();
    let head = format!("[derived] `{column}` reads `{name}`");
    let (message, suggestion) = if let Some(refusal) = derived_cmt_refusal(&head, name) {
        refusal
    } else if let Some(k) = candidates.iter().find(|k| k.eq_ignore_ascii_case(name)) {
        (
            format!(
                "{head}, which resolves to nothing: a name matches only as written, in all \
                 upper case or in all lower case. Did you mean `{k}`?"
            ),
            format!("write `{k}`"),
        )
    } else if let Some(h) = population.input_columns.iter().find(|h| h.eq_ignore_ascii_case(name)) {
        if crate::io::datareader::RECORD_COLUMNS.iter().any(|r| r.eq_ignore_ascii_case(h)) {
            // No remedy (#3454 review): declaring a record column does read it, but a
            // dose-only one (`AMT`, blank on observation rows) then reads the subject's
            // first dose on every row, a plausible wrong value. What such a read should
            // mean is an open question, so the message states only the reader's rule.
            (
                format!(
                    "{head}, a record column of the data: the reader keeps `{h}` in the dose \
                     and observation records, not as a covariate."
                ),
                format!("remove `{name}` from `{column}`"),
            )
        } else {
            // The `iov_column` too: declaring it reads it, row by row (#3452).
            (
                format!(
                    "{head}, a column of the data that was not read as a covariate: declare \
                     `{h}` in `[covariates]` (or, reading the data without the model, add it \
                     to `covariate_columns`)."
                ),
                format!("declare `{h}` in `[covariates]`"),
            )
        }
    } else if let Some((new, header)) = model
        .indiv_param_partials
        .data_renames()
        .iter()
        .find(|(_, header)| header.eq_ignore_ascii_case(name))
    {
        // After `input_columns`: those are the renamed headers, so a name still there is
        // that column (`AMT = amt`), not this rename's old header (#3454 review). The
        // reader resolves a rename's header by `column_match` (#3530) and keeps the
        // column under its new name only, so declaring the old header finds nothing.
        //
        // The case fold has at most one hit, and only picks hint text (#3511 row 5): the
        // `[data]` parser refuses two sources that differ only in case ("targets X and Y
        // both map to column …" in `parse_data_block`), pinned by
        // `test_parse_data_block_duplicate_target_is_error`.
        (
            format!(
                "{head}, which `[data]` renames to `{new}`: the column is read as `{new}` \
                 only, so write `{new}`."
            ),
            format!("write `{new}` (`[data]` renames `{header}` to it)"),
        )
    } else {
        let lower = name.to_lowercase();
        let near = candidates
            .iter()
            .map(|k| (crate::parser::covariate_model::levenshtein(&lower, &k.to_lowercase()), k))
            .filter(|&(d, _)| d <= 2 && d < name.len())
            .min_by_key(|&(d, _)| d);
        let hint = near.map_or(String::new(), |(_, k)| format!(" Did you mean `{k}`?"));
        (
            format!(
                "{head}, which is not an individual parameter, compartment, built-in, earlier \
                 `[derived]` column or data column, so every row would read 0.{hint}"
            ),
            near.map_or(format!("define `{name}` or remove it from `{column}`"), |(_, k)| {
                format!("write `{k}`")
            }),
        )
    };
    Diagnostic::error("E_DERIVED_UNKNOWN_NAME", message)
        .with_block("derived")
        .with_suggestion(suggestion)
}

/// `E_MISSING_COVARIATE` for columns the data has but the population's reader did
/// not read as covariates (#1936). Never says "not found in data" (it was found),
/// and never names `[covariates]`: the caller read the data without the model, so
/// a model-file remedy would not reach the read that dropped the column.
fn unread_column_diagnostic(unread: &[&str]) -> Diagnostic {
    Diagnostic::error(
        "E_MISSING_COVARIATE",
        format!(
            "Model references column(s) that are in the data but were not read as \
             covariates: {}. A read that does not know the model takes only the \
             covariate columns it is given, or, auto-detecting, every column except the \
             record columns (ID, TIME, DV, AMT, CMT, ...) and the `iov_column`. Read the \
             data with the model (`read_population_with` / `read_population_for`), which \
             reads every column the model references, or add the column(s) to \
             `covariate_columns`.",
            unread.join(", "),
        ),
    )
    .with_suggestion(format!(
        "read the data with `read_population_with`, or add {} to `covariate_columns`",
        unread.join(", ")
    ))
}

/// The historical `E_MISSING_COVARIATE`, byte-for-byte: `plain` are names the data
/// does not have under that exact spelling.
fn missing_covariate_diagnostic(population: &Population, plain: &[&str]) -> Diagnostic {
    let available = available_covariate_columns(population);
    // `TAFD` / `TAD` / `MACHEPS` are solver-injected built-ins *inside `[odes]`* and
    // ordinary covariates everywhere else — including `[scaling]`, which is
    // deliberate (`docs/model-file/scaling.qmd`) so a dataset that really carries a
    // `TAD` column can use it. The failure mode is a user who expected the `[odes]`
    // built-in and gets the bare "covariate not found in data: TAD", which reads as
    // a typo report rather than a scope explanation. Name the scope when one of them
    // is among the missing (#1028). Appended only in that case, so the historical
    // message text is byte-for-byte unchanged for every ordinary covariate.
    const ODE_ONLY_BUILTINS: &[&str] = &["TAFD", "TAD", "MACHEPS"];
    let builtin_shaped: Vec<&str> =
        plain.iter().copied().filter(|n| ODE_ONLY_BUILTINS.contains(n)).collect();
    let builtin_hint = if builtin_shaped.is_empty() {
        String::new()
    } else {
        format!(
            " Note: {} {} a solver-injected built-in only inside `[odes]` (and `TAD` is \
             also the engine-computed time after dose inside an `[error_model]` \
             magnitude or exponent expression); anywhere else (including `[scaling]`) \
             the name is an ordinary covariate and must be a data column. Compute it as \
             an `[odes]` intermediate and read that state instead.",
            builtin_shaped.join(", "),
            if builtin_shaped.len() == 1 { "is" } else { "are" },
        )
    };
    Diagnostic::error(
        "E_MISSING_COVARIATE",
        format!(
            "Model references covariate(s) not found in data (case-sensitive): {}. \
             Available covariate columns: {}.{}",
            plain.join(", "),
            available,
            builtin_hint,
        ),
    )
    .with_suggestion(format!("available covariate columns: {}", available))
}

/// Whether `population` carries the covariate `name` in the sense
/// [`check_covariates`] documents: every subject carries it. Decided from the
/// subjects alone, never from `covariate_names` (#2181). An empty population carries
/// nothing.
///
/// A subject carries `name` when its static map **and** every per-record snapshot
/// (`Subject::record_maps`: observation, dose, PK-only, reset, non-Gaussian endpoint)
/// holds it, since some predictor reads each:
/// - the static map is the fallback of every lookup without a snapshot of its own;
/// - a record's snapshot is what that record reads (the PK at that row, an adaptive
///   `observe` / dose expression via `locf_decision_cov` (#2671), a binary /
///   categorical / DTMM endpoint row via `record_cov`).
///
/// The CSV reader cannot produce either gap (static map filled from each subject's
/// first value, snapshots copy it); only a population built in code can. Shared with
/// the `[adaptive_dosing]` checks in `simulate_adaptive_from_spec`.
pub(crate) fn population_carries(population: &Population, name: &str) -> bool {
    !population.subjects.is_empty()
        && population.subjects.iter().all(|s| {
            s.covariates.contains_key(name) && s.record_maps().all(|m| m.contains_key(name))
        })
}

/// The "Available covariate columns" list of an `E_MISSING_COVARIATE`: the listed
/// names the population carries ([`population_carries`]), `(none)` if there are none.
/// A listed name some subject lacks is left out, or the message would name the
/// covariate as both missing and available (#2181). A CSV-read population carries
/// every listed name, so its list is `covariate_names` unchanged.
pub(crate) fn available_covariate_columns(population: &Population) -> String {
    let carried: Vec<&str> = population
        .covariate_names
        .iter()
        .filter(|n| population_carries(population, n))
        .map(|s| s.as_str())
        .collect();
    if carried.is_empty() {
        "(none)".to_string()
    } else {
        carried.join(", ")
    }
}

/// Map an error string from [`read_population_for`] onto a `ferx check`
/// diagnostic, so the covariate-validation failures the strict reader raises at
/// fit time surface with the same code/block in `ferx check` (rather than as a
/// generic `E_DATA`). The classification is [`data_read_diagnostic`]'s; `ferx
/// check` only words an `E_DATA` read failure with the path it read.
fn covariate_read_diagnostic(err: &str, path: &str) -> Diagnostic {
    let mut d = data_read_diagnostic(err);
    if d.code == "E_DATA" {
        d.message = format!("Failed to read data file '{}': {}", path, err);
    }
    d
}

/// The one classifier of a data-file read failure (#1774): `ferx check`'s read of
/// the data and `run_sir` / `run_covariance`'s re-read of `fit.data_path` both code
/// through it. A covariate the strict reader finds missing is
/// `E_MISSING_COVARIATE`, one it finds non-numeric `E_COVARIATE_NOT_NUMERIC`, both
/// on block `covariates`; any other failure (the file cannot be opened or parsed)
/// is `E_DATA`. Keys off the reader's stable message prefixes
/// ([`ERR_COV_MISSING_COLUMNS`] / [`ERR_COV_NON_NUMERIC`]). The message is `err`
/// as given.
pub(crate) fn data_read_diagnostic(err: &str) -> Diagnostic {
    if err.starts_with(ERR_COV_MISSING_COLUMNS) {
        Diagnostic::error("E_MISSING_COVARIATE", err.to_string()).with_block("covariates")
    } else if err.starts_with(ERR_COV_NON_NUMERIC) {
        Diagnostic::error("E_COVARIATE_NOT_NUMERIC", err.to_string()).with_block("covariates")
    } else {
        Diagnostic::error("E_DATA", err.to_string())
    }
}

/// The one classifier of a `[data_selection]` clause that does not compile into a
/// row filter: `E_PARSE` on block `data_selection`, message as given. `ferx check`
/// reaches it from a hand-built [`FitOptions`]; `run_sir` / `run_covariance` from
/// recorded reader settings whose clauses were edited after the fit (#1774).
pub(crate) fn selection_filter_diagnostic(err: String) -> Diagnostic {
    Diagnostic::error("E_PARSE", err).with_block("data_selection")
}

/// The one classifier of a failed model-file read (#1752, #1774): `ferx check` and
/// `run_sir` / `run_covariance`'s re-read of `fit.model_path` both code through it.
/// A file that cannot be read or is not UTF-8 is `E_MODEL_READ` with no block; one
/// that does not parse gets the parse's own code ([`parse_error_to_diagnostic`]);
/// one whose SHA-256 is not the fit's recorded one is `E_FIT_INPUT_CHANGED`, which
/// `ferx check` never reaches, since it compares no hash. The message is the read's.
pub(crate) fn model_source_diagnostic(e: crate::io::model_source::ModelSourceError) -> Diagnostic {
    use crate::io::model_source::ModelSourceError;
    match e {
        ModelSourceError::Read(m) => Diagnostic::error("E_MODEL_READ", m),
        ModelSourceError::Hash(m) => crate::entry_refusals::fit_input_changed_diag(m),
        ModelSourceError::Parse { raw, .. } => parse_error_to_diagnostic(&raw),
    }
}

/// A failed model-file read as an entry point's `Err`: [`model_source_diagnostic`]'s
/// code, block and line, with the read's own text as the message. The diagnostic
/// rewords some parse errors for `ferx check`, which shows `block:line` beside them (it
/// strips ` (line N)` and an `E_…:` prefix); an entry point prints only `Display`, so
/// it keeps the text `ModelSource::read` returns, byte for byte (#2062 review B1).
pub(crate) fn model_source_refusal(
    e: crate::io::model_source::ModelSourceError,
) -> crate::diagnostics::EngineError {
    let message = e.message().to_string();
    crate::diagnostics::EngineError::from_diagnostic_keeping_text(
        model_source_diagnostic(e),
        message,
    )
}

/// The `[data_selection]` filter `ferx check`'s data read applies, compiled by the
/// **fit's** builder ([`crate::api::run::build_selection_filter`]) rather than a
/// second spelling (#1465).
///
/// `Err` is unreachable from a model file (the parser compiles every clause with the
/// same `FilterClause::parse`; a bad clause is already `E_PARSE`). It is split out
/// because it must not panic and is testable from a hand-built [`FitOptions`] (see
/// `check_data_read_tests`). The `Err` arm skips the data checks rather than falling
/// back to no filter, which would describe records the fit will not score (#1465).
fn check_selection_filter(
    opts: &FitOptions,
) -> Result<Option<crate::io::datareader::SelectionFilter>, Diagnostic> {
    crate::api::run::build_selection_filter(opts).map_err(selection_filter_diagnostic)
}

/// The code a reader warning already carries, for the `ferx check` diagnostic that
/// relays it; `W_DATA` only when the message states none.
///
/// The reader writes its code at the head of every message (`W_MISSING_DV: …`,
/// `W_ADDL_MISSING_II subject 3: …`), so this reads it rather than deciding again
/// (a hand-written prefix list relayed other codes as `W_DATA`, #1465). Not a third
/// taxonomy: `types::classify_warning` maps fit-side warnings onto `WarningCode`.
///
/// The code is the leading run of `[A-Z0-9_]`; a message that does not open with one
/// is relayed as `W_DATA`.
fn reader_warning_code(w: &str) -> &str {
    // Both arms are live: `None` is a message that is *nothing but* a code, which
    // `a_reader_warning_is_relayed_under_the_code_it_states` covers. (An earlier
    // `split(..).next().unwrap_or_default()` had a `None` arm `str::split` can
    // never take — dead, and so unpinnable by any test.)
    let end = w
        .find(|c: char| !(c.is_ascii_uppercase() || c.is_ascii_digit() || c == '_'))
        .unwrap_or(w.len());
    let code = &w[..end];
    // `W_` alone is a prefix, not a code.
    if code.len() > 2 && code.starts_with("W_") {
        code
    } else {
        "W_DATA"
    }
}

/// Per-CMT scaling needs every observed CMT to have an entry in the `ScalingSpec::PerCmt` map
/// or the per-CMT `y[CMT=N]` readout, of an `[odes]`, analytical or compartment-free model
/// (#1457). Wraps `pk::validate_per_cmt_scaling` (which the parser can't run — it doesn't see
/// the data), preserving its message verbatim; the diagnostic's block is the one the message
/// opens with, so the two cannot disagree. Run by `fit()` and `ferx check` (through
/// [`check_model_data_rule`]) and inline by `predict` / `predict_diag` and every `simulate*`
/// that runs the draw-independent checks, where a missing readout key would otherwise read
/// back as NaN with no diagnostic (#3225).
pub(crate) fn check_per_cmt_scaling(
    model: &CompiledModel, population: &Population,
) -> Vec<Diagnostic> {
    match pk::validate_per_cmt_scaling(model, &population.subjects) {
        Ok(()) => Vec::new(),
        Err(msg) => {
            let block = msg.strip_prefix('[').and_then(|m| m.split_once(']')).map(|(b, _)| b);
            let block = block.expect("validate_per_cmt_scaling opens with its block").to_string();
            vec![Diagnostic::error("E_PER_CMT_SCALING", msg).with_block(&block)]
        }
    }
}

/// The other direction of the two per-CMT coverage errors: a **declared** entry that
/// no observation matched (#1405).
///
/// `pk::validate_per_cmt_scaling` and [`check_per_cmt_error_model`] check
/// `observed ⊆ declared` only, so `obs_scale[CMT=2]` against data with no CMT-2 row
/// validated clean and the entry silently did nothing. Measured on `pk one_cpt_iv`
/// with `obs_scale[CMT=1] = 1000` / `obs_scale[CMT=2] = 1`: OFV **0.0357** with the
/// observations on CMT 2 against **6097015712.1246** with the `CMT` column dropped,
/// no diagnostic either way.
///
/// **A warning, not an error**: a scaling block shared across studies may declare
/// more compartments than one dataset exercises. One code for all three channels,
/// with the channel named in the message. Walks [`CmtConsumer`] (generated from one
/// token list) so a channel cannot be forgotten; [`CmtConsumer::declared_cmts`] says
/// why the other three variants have no declared map.
fn check_per_cmt_unmatched(model: &CompiledModel, population: &Population) -> Vec<Diagnostic> {
    use std::collections::BTreeSet;
    // Declared side first. A model with no per-CMT map anywhere is the common case and
    // has nothing to report whatever the data holds, so the population walk below never
    // runs for it. Not a fast path that hides the logic behind it: every fixture in
    // `per_cmt_unmatched_tests` declares a map and passes straight through this.
    let declared: Vec<(&'static str, &'static str, BTreeSet<usize>)> =
        CmtConsumer::iter().filter_map(|c| c.declared_cmts(model)).collect();
    if declared.is_empty() {
        return Vec::new();
    }

    // `obs_cmts` is the **Gaussian** grid only: a row on a declared TTE / discrete-state
    // / count endpoint is routed to `Subject::obs_records` and never lands here, so a
    // compartment carrying nothing but non-Gaussian observations reads as unobserved and
    // its declared entry is reported (#1456 review r2). Named rather than fixed, because
    // fixing it here is the wrong shape: `check_per_cmt_error_model` reads the same field
    // and has the same blind spot in the safe direction (it under-reports where this
    // over-reports), so the two should gain endpoint awareness together, in the accessor,
    // not one-off in this walk. No fixture can currently see it either — the tests read
    // through the model-blind `read_nonmem_csv`, which runs no endpoint routing at all.
    let mut observed: BTreeSet<usize> = BTreeSet::new();
    for subj in &population.subjects {
        observed.extend(subj.obs_cmts.iter().copied());
    }
    // `ferx check` without `--data` validates against an empty population, and
    // `declared − {}` is every declared entry. Reporting them all would make the check
    // wrong on its most common invocation, so an observation-free population says
    // nothing: there is no evidence either way about which entries are exercised.
    if observed.is_empty() {
        return Vec::new();
    }

    // Which compartments a `[data_selection]` clause took away. Named rather than
    // special-cased: a filter legitimately removes rows, so a live entry can read as
    // dead, and suppressing the warning there re-silences the case this check exists
    // for — the user disambiguates, ferx does not guess. Read off the population's own
    // exclusion record rather than off a `CMT`-comparing clause, because a clause on
    // any other column (`ignore = STUDY == 2`) removes the same rows just as
    // effectively.
    let filtered_cmts: BTreeSet<usize> = population
        .exclusions
        .as_ref()
        .map(|e| e.obs_cmts_excluded.iter().copied().collect())
        .unwrap_or_default();

    // The advice half depends on the data and not on the channel, so it is built once,
    // outside the loop.
    //
    // **Gated on the reader's own finding** (`W_CMT_DEFAULTED`, #1009), not on a proxy:
    // the sentence asserts the `CMT` *column* is missing or mis-mapped. Gating on the
    // observed set (`observed == {1}`, then `observed ∪ excluded == {1}`) also fires for
    // a present, correct, all-`1` column (the ordinary `predict()` shape): measured
    // (#1456 review), that dataset and a column-less one produced byte-identical
    // messages while `W_CMT_DEFAULTED` was `false` / `true`.
    //
    // Matched on the code prefix because `Population::warnings` is `Vec<String>` (the
    // same key `reader_warning_suppressed` and `non_fit_diagnostics` use). Known
    // residual: the reader also raises `W_CMT_DEFAULTED` when only *dose* rows were
    // defaulted (`cmt_defaults.record_dose`), so this is slightly broader than
    // "observations were defaulted"; splitting that is a reader-side change.
    let advice = if cmt_defaulted(population) {
        "The usual cause is on the data side: a missing or mis-mapped CMT column keys \
         every observation to compartment 1. Check the CMT column, or delete the unused \
         entries."
    } else {
        "The CMT column is being read — observations are recorded on other \
         compartment(s) — so check that these entries name the compartments this dataset \
         actually uses, or delete them."
    };

    let mut diags = Vec::new();
    for (syntax, block, declared) in declared {
        let unmatched: Vec<usize> = declared.difference(&observed).copied().collect();
        if unmatched.is_empty() {
            continue;
        }
        // Only the compartments that are *both* unmatched here and removed by the
        // filter, which is why `ExclusionSummary` records the set and not just the
        // count (#1456 review r1): gating on "some observation was excluded" blamed
        // `ignore = CMT == 3` for a dead `[CMT=2]` entry, sending the user to edit a
        // block that cannot be the cause. Per channel, since `unmatched` is.
        //
        // The intersection is also what makes the sentence below exactly true rather
        // than merely plausible: a compartment is unmatched only when *no* scored
        // observation on it survived, so one the filter also touched is one the filter
        // emptied.
        let blamed: Vec<usize> =
            unmatched.iter().copied().filter(|c| filtered_cmts.contains(c)).collect();
        // What the note may claim is bounded by what `obs_cmts_excluded` records: the
        // compartments of rows the reader *classified* as observations when the filter
        // removed them (the bucket `n_obs_excluded` counts). That is **not**
        // `Subject::obs_cmts`: a row with `EVID=0, MDV=0` but `DV = .` is classified here
        // and then skipped by `MissingDvPolicy::Skip`, and a row on a declared TTE /
        // discrete / count endpoint goes to `obs_records`. Measured: `obs_cmts_excluded ==
        // [2]` on a dataset whose CMT-2 rows are all `DV = .`, where the *unfiltered* read
        // reports entry 2 dead.
        //
        // Narrowing the recording would re-decide "would this row have been scored" at the
        // filter site, a second copy of a predicate the reader owns (AGENTS.md: one
        // implementation). So the field records what it can see and the sentence claims
        // only the intersection, without which `ignore = CMT == 3` was named as the cause of
        // a dead `[CMT=2]` entry.
        let entries = if blamed.len() == 1 { "that entry" } else { "those entries" };
        let filter_note = if blamed.is_empty() {
            String::new()
        } else {
            format!(
                " A `[data_selection]` clause removed record(s) the reader classed as \
                 observations on compartment(s) {}, so check the unfiltered dataset \
                 before deleting {entries}.",
                join_cmts(&blamed),
            )
        };
        // When the filter accounts for *every* unmatched entry the finding is already
        // fully explained, and the advice half — which ends "or delete them" — would
        // contradict the sentence above it, which has just said to check before deleting
        // (#1456 review r2, finding 4). `advice` is loop-invariant and cannot know this,
        // so the decision is made here, per channel, where `blamed` and `unmatched` are
        // both in scope.
        let advice_applies = blamed.len() != unmatched.len();
        diags.push(
            Diagnostic::warning(
                "W_PER_CMT_UNMATCHED",
                format!(
                    "W_PER_CMT_UNMATCHED: `{syntax}` declares compartment(s) {} that no \
                     observation is recorded on (observed: {}). Those entries are inert — \
                     nothing dispatches to them.{filter_note}{}",
                    join_cmts(&unmatched),
                    join_cmts(&observed.iter().copied().collect::<Vec<_>>()),
                    if advice_applies { format!(" {advice}") } else { String::new() },
                ),
            )
            .with_block(block),
        );
    }
    diags
}

/// `[2, 3]` as `2, 3` — the compartment lists in [`check_per_cmt_unmatched`]'s message,
/// without `Vec`'s `Debug` brackets.
fn join_cmts(cmts: &[usize]) -> String {
    cmts.iter().map(|c| c.to_string()).collect::<Vec<_>>().join(", ")
}

/// Whether the reader defaulted some `CMT` cell to compartment 1 (`W_CMT_DEFAULTED`,
/// #1009). Matched on the code prefix because `Population::warnings` is `Vec<String>`.
/// Shared by the two per-CMT data warnings, whose advice both depend on it.
fn cmt_defaulted(population: &Population) -> bool {
    population.warnings.iter().any(|w| w.starts_with("W_CMT_DEFAULTED"))
}

/// The mirror of [`check_per_cmt_unmatched`] (#3621): Gaussian observations recorded
/// on two or more compartments, and a model with nothing that tells them apart, so
/// every one of those rows is predicted by the same output. The common trigger is a
/// PK+PD or parent+metabolite dataset fitted with a PK-only model, whose PD rows are
/// then fitted as concentrations. Measured at `55f8ba5e4`: `pk one_cpt_oral` on
/// `data/emax_pkpd.csv` (CMT 2 and 3) and `data/pkpd_nonmem.csv` (CMT 1 and 2) fitted
/// and checked with no diagnostic.
///
/// Silent when any of these holds:
/// - fewer than two non-zero compartments carry a Gaussian observation. `CMT = 0` is
///   NONMEM's default compartment, not a second quantity, and `obs_cmts` holds Gaussian
///   rows only: an endpoint row has its own prediction;
/// - a per-CMT `[scaling]`, `[error_model]` or `y[CMT=N]` channel declares a map.
///   [`CmtConsumer::declared_cmts`] is `Some` when such a channel is live on a parsed
///   model: the parser builds `ScalingSpec::PerCmt` and `OdeReadout::PerCmt` only from
///   a non-empty map, and the one empty per-CMT map it builds, the endpoint-only
///   `ErrorSpec::PerCmt`, has no Gaussian rows to reach this check
///   (`declared_cmts_is_some_only_when_the_channel_is_live` pins both directions);
/// - [`output_selected_by_column`]: the model reads a data column that separates the
///   compartments (`CMT` itself, or a `DVID` / `FLAG` aligned with it).
fn check_obs_cmt_unread(model: &CompiledModel, population: &Population) -> Vec<Diagnostic> {
    use std::collections::BTreeMap;
    let mut counts: BTreeMap<usize, usize> = BTreeMap::new();
    for subj in &population.subjects {
        for &c in subj.obs_cmts.iter().filter(|&&c| c != 0) {
            *counts.entry(c).or_default() += 1;
        }
    }
    // A model whose Gaussian side reads `CMT` itself chooses its prediction by compartment
    // (`y = if (CMT == 1) depot else central / V`), on one compartment as on several
    // (#3621 review round 7).
    if gaussian_columns(model).any(|c| c.eq_ignore_ascii_case("CMT")) {
        return Vec::new();
    }
    // Another column that separates two or more compartments silences both findings
    // (maintainer decision a). Not on a single compartment, where any constant column
    // would trivially "separate" it.
    let cmts: Vec<usize> = counts.keys().copied().collect();
    if cmts.len() >= 2 && output_selected_by_column(model, population, &cmts) {
        return Vec::new();
    }
    // The more specific cause first: on `{1, 2}` of an oral `pk` model both findings are
    // true, and the depot is the one to fix, so it replaces the shared-output finding. Only
    // when every observed compartment is one of the model's, though: on `{1, 3}` of
    // `one_cpt_oral` the CMT-3 rows (a PD endpoint past the model's two compartments) still
    // share the output, and that is reported too (#3621 review round 2).
    let mut diags: Vec<Diagnostic> =
        obs_cmt_not_predicted(model, population, &counts).into_iter().collect();
    let n_cmts = default_readout_layout(model).map_or(0, |l| l.names.len());
    if !diags.is_empty() && cmts.iter().all(|&c| c <= n_cmts) {
        return diags;
    }
    if counts.len() < 2 || CmtConsumer::iter().any(|c| c.declared_cmts(model).is_some()) {
        return diags;
    }
    let listed = counts.iter().map(|(c, n)| format!("{c} ({n} rows)")).collect::<Vec<_>>();
    // `CMT=N:` error models parse on `[odes]` models only ("Per-CMT error models …
    // require an ODE-based [structural_model]"), so the advice depends on the engine.
    let how = if model.is_ode_based() {
        "give each compartment its own output with `y[CMT=N]` entries in `[scaling]` and \
         `CMT=N:` entries in `[error_model]`"
    } else {
        "give each compartment its own output with `y[CMT=N]` entries, select the error \
         model with `if (CMT == N)` in `[error_model]`, or write the model in `[odes]`"
    };
    let defaulted = if cmt_defaulted(population) {
        " Some `CMT` cells were blank or missing and were read as compartment 1 \
         (`W_CMT_DEFAULTED`), so check the `CMT` column first."
    } else {
        ""
    };
    diags.push(Diagnostic::warning(
        "W_OBS_CMT_UNREAD",
        format!(
            "W_OBS_CMT_UNREAD: observations are recorded on compartments {}, but the model \
             has one output for all of them, so every one of these rows is predicted by the \
             same output.{defaulted} If the compartments hold different quantities (PK and \
             PD, parent and metabolite), {how}; if they do not, select one compartment with \
             `[data_selection]`.",
            listed.join(", "),
        ),
    ));
    diags
}

/// `W_OBS_CMT_NOT_PREDICTED` (#3621, folded in from #3622): Gaussian observations on a
/// compartment of a closed-form model (`pk` or `ode_template`, [`default_readout_layout`])
/// other than central, typically CMT 1 of an oral model, the depot. The closed form predicts the central concentration for every
/// observation whatever its `CMT`, while NONMEM reads an observation from the compartment
/// its `CMT` names: ADVAN2 at t = 1 after 100 into CMT 1 gives 36.787944 (the depot
/// amount) on a CMT-1 observation and 1.1932399 (the central concentration) on CMT 0 or
/// 2, so one dataset means two different fits. Fires on a single observed compartment.
///
/// Silent when:
/// - the model is not a closed form, or reads each compartment with its own `y[CMT=N]`: a
///   hand-written `[odes]` or algebraic model numbers its own compartments. A uniform
///   `y = …` readout still gives every row one prediction, so it warns, worded for it
///   (#3621 review round 6);
/// - the compartment is central, `0`, or not a compartment of the model at all (a PD
///   compartment past the end of the state vector is [`check_obs_cmt_unread`]'s case);
/// - a data column the model reads separates two or more observed compartments (the
///   gate in [`check_obs_cmt_unread`]).
///
/// A per-CMT `obs_scale[CMT=N]` does not silence it: scaling divides the central
/// prediction and does not make the model predict the depot.
///
/// CMT-1 rows the reader defaulted (a blank cell, or no `CMT` column) are not counted:
/// NONMEM reads those from the default observation compartment, which is central, as
/// ferx does. The reader stores them as 1 without a per-row flag, so their number is
/// taken from its `W_CMT_DEFAULTED` count ([`defaulted_obs_rows`]) and subtracted.
fn obs_cmt_not_predicted(
    model: &CompiledModel, population: &Population,
    counts: &std::collections::BTreeMap<usize, usize>,
) -> Option<Diagnostic> {
    let ReadoutLayout { spelling, names, central, uniform } = default_readout_layout(model)?;
    let defaulted = defaulted_obs_rows(population);
    let off: Vec<String> = counts
        .iter()
        .map(|(&c, &n)| (c, if c == 1 { n.saturating_sub(defaulted) } else { n }))
        .filter(|&(c, n)| n > 0 && c != central && c <= names.len())
        .map(|(c, n)| format!("{c} ({}, {n} rows)", names[c - 1]))
        .collect();
    if off.is_empty() {
        return None;
    }
    let (predicts, what) = if uniform {
        ("whose `y = …` readout gives one prediction", "what that readout predicts")
    } else {
        (
            &*format!("which predicts the central concentration (compartment {central})"),
            "central concentrations",
        )
    };
    Some(Diagnostic::warning(
        "W_OBS_CMT_NOT_PREDICTED",
        format!(
            "W_OBS_CMT_NOT_PREDICTED: observations are recorded on compartment(s) {} of \
             `{spelling}`, {predicts} for every observation, whatever its CMT. NONMEM reads \
             an observation from the compartment its CMT names, so it would fit these rows \
             to that compartment's amount instead. If they are {what}, record them on CMT \
             {central} (or 0); if they measure that compartment, write a `y[CMT=N]` \
             readout or an `[odes]` model.",
            off.join(", "),
        ),
    ))
}

/// The compartments of a closed-form model, as [`obs_cmt_not_predicted`] reports them.
struct ReadoutLayout<'a> {
    /// How the model was written: `pk one_cpt_oral`, `ode_template one_cpt_oral`.
    spelling: String,
    /// Compartment names in CMT order.
    names: Vec<&'a str>,
    /// The central compartment's CMT.
    central: usize,
    /// Whether a uniform `y = …` readout, not the central concentration, is the prediction.
    uniform: bool,
}

/// For a model that gives every observation one prediction whatever its `CMT`, on a
/// compartment numbering it did not choose: a closed-form `pk` model, and an
/// `ode_template` model (#3621 review: the same closed form, same numbering, same
/// prediction). Either reads central by default or a uniform `y = …` readout. `None` for
/// an `[odes]` or algebraic model, which numbers its own compartments, and for a per-CMT
/// `y[CMT=N]` readout, which gives each compartment its own prediction.
fn default_readout_layout(model: &CompiledModel) -> Option<ReadoutLayout<'_>> {
    use crate::ode::OdeReadout;
    let central_of = |names: &[&str]| names.iter().position(|n| *n == "central").map(|i| i + 1);
    if let Some(name) = model.ode_template_name() {
        let spec = model.ode_spec.as_ref()?;
        let names: Vec<&str> = spec.state_names.iter().map(String::as_str).collect();
        let (central, uniform) = match &spec.readout {
            OdeReadout::ObsCmt(i) => (i + 1, false),
            OdeReadout::Single(_) => (central_of(&names)?, true),
            OdeReadout::PerCmt(_) => return None,
        };
        let spelling = format!("ode_template {name}");
        return Some(ReadoutLayout { spelling, names, central, uniform });
    }
    if !model.has_structural_model() || model.is_ode_based() || model.is_algebraic() {
        return None;
    }
    let uniform = match model.analytic_readout.as_ref().map(|r| &r.readout) {
        None | Some(OdeReadout::ObsCmt(_)) => false,
        Some(OdeReadout::Single(_)) => true,
        Some(OdeReadout::PerCmt(_)) => return None,
    };
    let topo = model.pk_model.topology();
    let spelling = format!("pk {}", model.pk_model.canonical_name());
    let names = topo.compartment_names.to_vec();
    Some(ReadoutLayout { spelling, names, central: topo.central_slot + 1, uniform })
}

/// How many observation rows the reader assigned to compartment 1 because their `CMT`
/// cell was blank, unreadable or absent: the observation count of its
/// `W_CMT_DEFAULTED` warning (`… and N observation row(s) were assigned compartment 1`).
/// Read off the message because `Population::warnings` is `Vec<String>`;
/// `the_reader_count_of_defaulted_observations_is_read_back` pins the format. 0 when the
/// reader defaulted nothing, or only dose rows.
pub(crate) fn defaulted_obs_rows(population: &Population) -> usize {
    const TAIL: &str = " observation row(s) were assigned compartment 1";
    population
        .warnings
        .iter()
        .filter(|w| w.starts_with("W_CMT_DEFAULTED"))
        .filter_map(|w| w[..w.find(TAIL)?].rsplit(' ').next()?.parse::<usize>().ok())
        .sum()
}

/// Whether some data column the model reads separates the observed compartments: on
/// every observation row it has one value per compartment, and the values differ
/// between compartments (#3621, maintainer decision a). This is how a model that
/// selects its output with `CMT` itself, or with a `DVID` / `TYPE` / `FLAG` column, gives
/// each compartment its own prediction without a per-CMT map. A time-varying `WT` is
/// not constant within a compartment and does not count.
///
/// A column whose every read cannot reach the Gaussian prediction does not count: one only
/// an endpoint block reads, or one read by an assignment a later one overwrites
/// (`V = CMT` before `V = TVV`).
///
/// A name `[data]` renames to `CMT` (`CMT = COMP`) is the compartment itself: the reader
/// keeps that column under its role only, so no row snapshot carries it.
fn output_selected_by_column(
    model: &CompiledModel, population: &Population, cmts: &[usize],
) -> bool {
    gaussian_columns(model).any(|name| {
        let is_cmt = name.eq_ignore_ascii_case("CMT");
        // One value per compartment, `None` once two rows disagree or a row lacks it. A
        // missing cell reads as NaN, which no comparison matches: dropped here, so a column
        // missing on every row of two compartments does not pass as separating them.
        let mut per_cmt: std::collections::BTreeMap<usize, Option<f64>> = Default::default();
        for subj in &population.subjects {
            for (k, &c) in subj.obs_cmts.iter().enumerate() {
                if c == 0 {
                    continue;
                }
                let snapshot = subj.obs_covariates.get(k).unwrap_or(&subj.covariates);
                let v = if is_cmt { Some(c as f64) } else { snapshot.get(name).copied() }
                    .filter(|x| x.is_finite());
                per_cmt.entry(c).and_modify(|e| *e = e.filter(|&x| Some(x) == v)).or_insert(v);
            }
        }
        let values: Vec<f64> =
            cmts.iter().filter_map(|c| per_cmt.get(c).copied().flatten()).collect();
        values.len() == cmts.len()
            && values.iter().enumerate().all(|(i, a)| values[..i].iter().all(|b| a != b))
    })
}

/// The data columns a live Gaussian read reaches, under their `[data]` names: only such a
/// column can give the Gaussian rows separate outputs (#3621 review rounds 3, 6 and 7).
fn gaussian_columns(model: &CompiledModel) -> impl Iterator<Item = &str> {
    let renames = model.indiv_param_partials.data_renames();
    let non_gaussian = model.non_gaussian_covariates();
    model.referenced_covariates.iter().filter(|c| !non_gaussian.contains(c)).map(|name| {
        renames
            .iter()
            .find(|(_, header)| header.eq_ignore_ascii_case(name))
            .map_or(name.as_str(), |(new, _)| new.as_str())
    })
}

/// Per-CMT (multi-endpoint) error models: every observed CMT must have a
/// matching `CMT=N:` entry in `[error_model]`.
fn check_per_cmt_error_model(model: &CompiledModel, population: &Population) -> Vec<Diagnostic> {
    let crate::types::ErrorSpec::PerCmt(map) = &model.error_spec else {
        return Vec::new();
    };
    use std::collections::BTreeSet;
    let mut missing = BTreeSet::new();
    for subj in &population.subjects {
        for &cmt in &subj.obs_cmts {
            if !map.contains_key(&cmt) {
                missing.insert(cmt);
            }
        }
    }
    if missing.is_empty() {
        return Vec::new();
    }
    vec![Diagnostic::error(
        "E_PER_CMT_ERROR_MODEL",
        format!(
            "[error_model] has no entry for observed compartment(s) {}; \
             add a `CMT=N: DV ~ ...` line for each observed CMT.",
            join_cmts(&missing.into_iter().collect::<Vec<_>>())
        ),
    )
    .with_block("error_model")]
}

/// Every per-observation residual-error magnitude (#484), including the one a
/// `weight = <expr>` modifier compiles to (#1029), must be strictly positive and
/// finite at the initial estimates.
///
/// The magnitude multiplies a sigma loading, so variance scales with its square: zero
/// collapses the variance onto the `1e-12` floor (one row dominates the objective), a
/// non-finite value poisons the OFV, a negative one squares to its absolute value.
/// Typical cause: a missing cell in the weight column (MBMA arm with no reported SE).
pub(crate) fn check_residual_magnitude(
    model: &CompiledModel, population: &Population,
) -> Vec<Diagnostic> {
    if !model.has_custom_ruv_magnitude() {
        return Vec::new();
    }
    // A magnitude may read `MIXNUM` (#2163 review), so it is checked under every class.
    under_each_mixture_class(model, |class| {
        let diags = residual_magnitude_at_class(model, population, class);
        (!diags.is_empty()).then_some(diags)
    })
    .unwrap_or_default()
}

/// The first `Some` of `check` run under each class of a `[mixture]` model, `MIXNUM` held at
/// that class (1-based, passed in so a message can name it); on any other model, `check(None)`
/// once at the default `MIXNUM` (#2163 review). For a precondition on anything that can read
/// `MIXNUM`: the fit scores every class, and a simulation runs each subject under the class
/// it draws, so a check at the class-1 default alone passes a class that then degenerates.
pub(crate) fn under_each_mixture_class<T>(
    model: &CompiledModel, mut check: impl FnMut(Option<usize>) -> Option<T>,
) -> Option<T> {
    match model.mixture.as_ref() {
        Some(spec) => (1..=spec.n_classes).find_map(|class| {
            let _mixnum = crate::parser::model_parser::MixtureClassGuard::enter(class);
            check(Some(class))
        }),
        None => check(None),
    }
}

/// `" under mixture class {c}"` for a class [`under_each_mixture_class`] ran under, `""`
/// otherwise: the suffix a message names the class with.
fn mixture_class_suffix(class: Option<usize>) -> String {
    class.map(|c| format!(" under mixture class {c}")).unwrap_or_default()
}

/// [`check_residual_magnitude`] under the `MIXNUM` the caller holds; `class` (1-based) is
/// named in the message when it is `Some`.
fn residual_magnitude_at_class(
    model: &CompiledModel, population: &Population, class: Option<usize>,
) -> Vec<Diagnostic> {
    let at_class = mixture_class_suffix(class);
    let theta = &model.default_params.theta;
    let n_sigma = model.default_params.sigma.values.len();
    for subj in &population.subjects {
        let Some(mult) = model.ruv_obs_mult(subj, theta) else {
            continue;
        };
        // A magnitude that reads `IPRED` (#3121) is checked at the population prediction
        // (η = 0) of the initial estimates, on the scale the residual is scored on.
        let preds = model.ruv_reads_prediction().then(|| {
            crate::pk::compute_predictions_with_tv(model, subj, theta, &vec![0.0; model.n_eta])
        });
        for (j, row) in mult.iter().enumerate() {
            // The tail of a prediction-reading row is its program, not values.
            for (k, &raw) in row[..row.len().min(2 * n_sigma)].iter().enumerate() {
                let fmag = preds.as_ref().filter(|_| k < n_sigma).and_then(|p| {
                    let prog = crate::stats::residual_error::slot_fmag(row, n_sigma, k)?;
                    Some((p[j], crate::stats::residual_error::eval_fmag(prog, |a| a, p[j])))
                });
                let m = fmag.map_or(raw, |(_, h)| h);
                if m.is_finite() && m > 0.0 {
                    continue;
                }
                // The written TIME, which the magnitude itself is evaluated at
                // (`ruv_obs_mult`) and the user can find in the data (#1959).
                let time = subj.readout_time(j);
                // `IPRED` is natural-scale, so under LTBS name `exp(f)`, the value the
                // magnitude read (#3125 review 5).
                let ipred = |f: f64| if model.log_transform { f.pexp() } else { f };
                let at_pred = fmag
                    .map(|(f, _)| format!(", at the η = 0 prediction IPRED = {}", ipred(f)))
                    .unwrap_or_default();
                let cause = if fmag.is_some() {
                    "This magnitude reads `IPRED`: check that its form stays positive over \
                     the range the prediction takes, and that no covariate it references has \
                     a missing or non-numeric cell."
                } else {
                    "The usual cause is a missing or non-numeric cell in a covariate the \
                     magnitude (or a `weight = ...` modifier) references."
                };
                // The upper half of a row is the `power(...)` exponent per slot
                // (#1182, `RuvMagnitude::eval_obs`); a non-positive exponent is
                // a different mistake from a vanishing multiplier.
                if n_sigma > 0 && row.len() >= 2 * n_sigma && k >= n_sigma {
                    return vec![Diagnostic::error(
                        "E_RUV_MAGNITUDE_NONPOSITIVE",
                        format!(
                            "[error_model] the power exponent for sigma slot {} evaluates to {m} \
                             at subject `{}`, TIME {time}{at_class} — it must be strictly \
                             positive and finite. `power(SIGMA, P)` raises the prediction to `P`; a zero or \
                             negative exponent turns the residual SD into a constant or a \
                             reciprocal of the prediction, which is not the model the form \
                             declares. Start `P` above zero (Pharmpy bounds it below at 0.01), \
                             or check the covariates its expression references.",
                            k - n_sigma,
                            subj.id
                        ),
                    )
                    .with_block("error_model")];
                }
                return vec![Diagnostic::error(
                    "E_RUV_MAGNITUDE_NONPOSITIVE",
                    format!(
                        "[error_model] residual-error magnitude for sigma slot {k} evaluates to \
                         {m} at subject `{}`, TIME {time}{at_class}{at_pred} — it must be strictly \
                         positive and finite. The variance is proportional to its square, so a zero magnitude \
                         collapses that observation's variance onto the floor and lets one row \
                         dominate the fit. {cause}",
                        subj.id
                    ),
                )
                .with_block("error_model")];
            }
        }
    }
    Vec::new()
}

/// A kappa's sample-size weight (#1031) must be strictly positive and finite at
/// every record, and constant within an occasion.
///
/// `κ_ik ~ N(0, Ω_IOV / W_ik)` is applied as `κ / sqrt(W)`, so a zero or missing
/// weight divides by zero and a negative one takes `sqrt` of a negative, landing as a
/// non-finite prediction deep in the inner loop (typically a blank arm-size cell).
///
/// This is the *error* half; the within-occasion-variation warning is
/// [`check_kappa_weight_variation`]. They are separate walks so neither caller pays
/// for the other's work.
///
/// A `theta NAME[...]` block that was never bound to data has no levels, so every
/// gather out of it is `NaN` (#1064). `fit()` refuses such a model up front with its
/// own message; this is the same guard for the simulate and predict paths, which do
/// not go through `fit()`. Binding happens in `levels::bind_theta_levels`, which
/// every file entry point calls, so the case caught here is an in-memory caller that
/// assembled the `CompiledModel` itself. `entry` picks the suggestion: the message is
/// shared, but only a simulation has a design population and a binding file entry
/// point to name.
pub(crate) fn check_unbound_theta_levels(
    model: &CompiledModel, entry: UnboundLevelsEntry,
) -> Vec<Diagnostic> {
    let unbound = model.theta_blocks().unbound_level_blocks();
    // `fit()`'s refusal names every unbound block in one message, with the way out
    // in the message itself (its historical text, #1772), so it is one diagnostic.
    if entry == UnboundLevelsEntry::Fit {
        return unbound
            .first()
            .map(|first| {
                Diagnostic::error(
                    "E_THETA_LEVELS_UNBOUND",
                    format!(
                        "`theta {}[...]` was never bound to data, so it has no levels. Call \
                         `bind_theta_levels(&mut parsed, &model_text, &mut population)` after \
                         reading the population (`read_population_for`) and before `fit`. \
                         `prepare_run` and the file entry points (`fit_from_files`, \
                         `run_model_with_data`, the CLI) bind for you. Or declare the block \
                         explicitly as `theta {}[N](...)` and index it with your own column.",
                        unbound.join("`, `theta "),
                        first,
                    ),
                )
                .with_block("parameters")
            })
            .into_iter()
            .collect();
    }
    model
        .theta_blocks()
        .unbound_level_blocks()
        .iter()
        .map(|name| {
            let suggestion = match entry {
                UnboundLevelsEntry::Simulate => format!(
                    "call `bind_theta_levels(&mut parsed, &model_text, &mut population)` on \
                     the simulation population (`read_population_for_simulation`) before \
                     simulating. `run_model_simulate` (`ferx --simulate`) binds for you, \
                     against the [simulation] design. Or declare the block explicitly as \
                     `theta {name}[N](...)` and index it with your own column"
                ),
                // `predict` is normally called with a fit's θ, so the binder to name is
                // the one that lays θ out as the fit did, from the fit's own bindings
                // (#1619: both halves, so a symbolic covariate centre is the fit's too).
                // `bind_theta_levels` re-discovers the levels from the population at
                // hand, and on new data reads a fit's θ at the wrong positions (#1644
                // review, row 1).
                // The entry is named as the one that refused (#1763): the same advice
                // reaches `predict_survival`, `predict_categorical` and `compute_npde_npd`.
                UnboundLevelsEntry::Predict(entry) => format!(
                    "with a fit's θ, call `bind_from_fit(&mut parsed, &model_text, &mut \
                     population, &fit.data_bindings)` on the population you pass to \
                     `{entry}`, with the `data_bindings` the fit (or its `.fitrx`) carries, \
                     and call `{entry}` with the model it re-parses into `parsed`. \
                     `bind_theta_levels` on that population fits only a θ laid out for the \
                     levels it discovers, such as the model's own `default_params`. Or \
                     declare the block explicitly as `theta {name}[N](...)` and index it \
                     with your own column"
                ),
                UnboundLevelsEntry::Fit => unreachable!("`fit()`'s diagnostic is returned above"),
            };
            Diagnostic::error(
                "E_THETA_LEVELS_UNBOUND",
                format!(
                    "`theta {name}[...]` was never bound to data, so it has no \
                     levels and every value gathered from it is NaN."
                ),
            )
            .with_block("parameters")
            .with_suggestion(suggestion)
        })
        .collect()
}

/// [`check_unbound_theta_levels`] as the `Err` of an entry that runs a fit's θ on a
/// population it is handed: the way out is in the `Err`'s text (its `Display`), as
/// `fit()`'s refusal puts it, while `message()` stays the diagnostic's message and the
/// advice is `suggestion()` only (#1746 review r1 #6). `entry` is the name the
/// suggestion gives the refusing entry (#1763).
pub(crate) fn unbound_level_refusal(
    model: &CompiledModel, entry: &'static str,
) -> Result<(), crate::diagnostics::EngineError> {
    match check_unbound_theta_levels(model, UnboundLevelsEntry::Predict(entry)).first() {
        Some(d) => Err(crate::diagnostics::EngineError::with_suggestion_in_display(d.clone())),
        None => Ok(()),
    }
}

/// Which entry point met an unbound level block — it decides
/// [`check_unbound_theta_levels`]'s suggestion, not its message.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum UnboundLevelsEntry {
    /// `simulate*` / `simulate_adaptive*`, through `check_simulation_data`.
    Simulate,
    /// An entry that runs a fit's θ on a population it is handed — `predict` /
    /// `predict_diag` (#1644), `predict_survival`, `predict_categorical`,
    /// `compute_npde_npd` (#1763) — carrying the name the suggestion gives it.
    Predict(&'static str),
    /// `fit()` (#1772): one diagnostic naming every unbound block, the advice in its
    /// message and no suggestion.
    Fit,
}

/// Every `NAME[COLUMN]` gather index the data carries must be an integer level the
/// block actually has (#1064).
///
/// The loud half of the gather's index policy; the evaluator's half is `NaN` (not
/// `0.0`, which would be indistinguishable from a legitimately estimated level), and
/// a NaN prediction reports as a failed fit rather than "your `PLA_IDX` column is
/// 1-based". Only gathers whose index is a bare data column are checked; a computed
/// index (`PLACEBO[2 * K]`) falls back to the NaN guard. At most one diagnostic per
/// (block, subject).
pub(crate) fn check_theta_gather_indices(
    model: &CompiledModel, population: &Population,
) -> Vec<Diagnostic> {
    if model.theta_blocks().is_empty() {
        return Vec::new();
    }
    let mut diags = Vec::new();
    for (block, column, n_levels) in model.theta_blocks().index_columns() {
        for subj in &population.subjects {
            // Observation rows first — a level is a property of an observation —
            // then dose rows, which read the individual parameters too.
            // Each row's TIME as written (#1959, #1969): a dose in a reset period that
            // restarts TIME runs at a shifted engine time the file does not hold.
            // Discrete-state and count records too: a `[binary_model]` predictor, a DTMM or a
            // `[count_model]` mean reads the index from each record's own snapshot (#2562,
            // #2877).
            let snaps = subj.record_covariate_snapshots();
            let records = subj.obs_records.iter().enumerate().filter_map(|(r, rec)| match rec {
                crate::types::ObsRecord::DiscreteState { raw_time, .. }
                | crate::types::ObsRecord::Count { raw_time, .. } => {
                    Some((*raw_time, subj.record_cov(snaps, r)))
                }
                #[cfg(feature = "survival")]
                crate::types::ObsRecord::Event { .. } => None,
            });
            let rows = (0..subj.obs_times.len())
                .map(|j| (subj.readout_time(j), subj.obs_cov(j)))
                .chain((0..subj.doses.len()).map(|d| (subj.dose_param_time(d), subj.dose_cov(d))))
                .chain(records);
            for (time, cov) in rows {
                let Some(&raw) = cov.get(column) else {
                    diags.push(
                        Diagnostic::error(
                            "E_THETA_GATHER_INDEX_MISSING",
                            format!(
                                "theta `{block}` is indexed by `{column}`, but subject `{}` \
                                 carries no `{column}` value at TIME {time}. Every record that \
                                 reads the block needs one.",
                                subj.id
                            ),
                        )
                        .with_block("individual_parameters"),
                    );
                    break;
                };
                let level = raw.round();
                let ok = raw.is_finite()
                    && (level - raw).abs() <= 1e-6
                    && level >= 1.0
                    && level as usize <= n_levels;
                if !ok {
                    diags.push(
                        Diagnostic::error(
                            "E_THETA_GATHER_INDEX_RANGE",
                            format!(
                                "theta `{block}` has {n_levels} levels, but its index column \
                                 `{column}` is {raw} on subject `{}` at TIME {time}. The index \
                                 is 1-based and must be a whole number in 1..={n_levels}.",
                                subj.id
                            ),
                        )
                        .with_block("individual_parameters")
                        .with_suggestion(format!(
                            "check that `{column}` is 1-based (not 0-based) and that \
                             `theta {block}[N]` declares enough levels"
                        )),
                    );
                    break;
                }
            }
        }
    }
    diags
}

pub(crate) fn check_kappa_weights(
    model: &CompiledModel, population: &Population,
) -> Vec<Diagnostic> {
    if !model.has_weighted_kappa() {
        return Vec::new();
    }
    let theta = &model.default_params.theta;
    for (k, weight) in model.kappa_weights.iter().enumerate() {
        let Some(weight) = weight else { continue };
        let name = model.kappa_names.get(k).map(String::as_str).unwrap_or("<kappa>");
        for subj in &population.subjects {
            for j in 0..subj.obs_times.len() {
                // Evaluated and reported at the TIME as written, as the individual
                // parameters it is desugared into read it (#1959, #1969).
                let time = subj.param_time_obs(j);
                let w = (weight.eval)(theta, subj.obs_cov(j), time);
                if !(w.is_finite() && w > 0.0) {
                    return vec![Diagnostic::error(
                        "E_KAPPA_WEIGHT_NONPOSITIVE",
                        format!(
                            "[parameters] kappa `{name}` weight `{}` evaluates to {w} at \
                             subject `{}`, TIME {time} — it must be strictly positive and \
                             finite. The weight declares κ ~ N(0, Ω_IOV / W) and is applied \
                             as κ/√W, so a zero or missing one divides an individual \
                             parameter by zero. The usual cause is a missing or non-numeric \
                             cell in the covariate it references.",
                            weight.expr, subj.id
                        ),
                    )
                    .with_block("parameters")];
                }
            }
            // Dose records read the weight too (the individual parameters are
            // rebuilt at every dose event), and a dose-only occasion has no
            // observation to have caught it above.
            for d in 0..subj.doses.len() {
                let time = subj.dose_param_time(d);
                let w = (weight.eval)(theta, subj.dose_cov(d), time);
                if !(w.is_finite() && w > 0.0) {
                    return vec![Diagnostic::error(
                        "E_KAPPA_WEIGHT_NONPOSITIVE",
                        format!(
                            "[parameters] kappa `{name}` weight `{}` evaluates to {w} at the dose \
                             record of subject `{}`, TIME {time} — it must be strictly positive \
                             and finite. The weight declares κ ~ N(0, Ω_IOV / W) and is applied \
                             as κ/√W, so a zero or missing one divides an individual parameter by \
                             zero. The usual cause is a missing or non-numeric cell in the \
                             covariate it references.",
                            weight.expr, subj.id
                        ),
                    )
                    .with_block("parameters")];
                }
            }
        }
    }
    Vec::new()
}

/// Warning half of the kappa-weight check (#1031): a sample-size weight that is
/// not constant *within* an occasion.
///
/// A warning rather than an error: κ is drawn once per occasion, so a weight
/// that changes underneath it makes the arm's effective variance ambiguous —
/// but the model still evaluates, and a dataset whose arm size legitimately
/// changes mid-occasion (a dropout-adjusted N) may be exactly what the author
/// intends. Observations only; a dose-only occasion has no within-occasion
/// sequence to vary over.
fn check_kappa_weight_variation(model: &CompiledModel, population: &Population) -> Vec<Diagnostic> {
    if !model.has_weighted_kappa() {
        return Vec::new();
    }
    let theta = &model.default_params.theta;
    let mut diags = Vec::new();
    for (k, weight) in model.kappa_weights.iter().enumerate() {
        let Some(weight) = weight else { continue };
        let name = model.kappa_names.get(k).map(String::as_str).unwrap_or("<kappa>");
        // One variation warning per kappa — the condition is a property of the
        // dataset's shape, so repeating it per subject-occasion is noise.
        'kappa: for subj in &population.subjects {
            // Under nested levels (#1082) κ is drawn once per group of its own level, so
            // the weight must be constant there; otherwise once per occasion.
            let groups: Vec<(String, Vec<usize>)> = match model.nested_levels() {
                Some(levels) => {
                    crate::stats::nested_levels::obs_groups_at(levels, subj, levels.kappa_level[k])
                        .into_iter()
                        .map(|(label, idx)| (format!("group `{label}`"), idx))
                        .collect()
                }
                None => crate::stats::likelihood::iov_occasion_groups(subj)
                    .into_iter()
                    .map(|(occ, idx)| (format!("occasion {occ}"), idx))
                    .collect(),
            };
            let drawn_per =
                if model.has_nested_levels() { "group of its level" } else { "occasion" };
            for (occ, obs_idx) in groups {
                let mut seen: Option<f64> = None;
                for &j in &obs_idx {
                    let w = (weight.eval)(theta, subj.obs_cov(j), subj.param_time_obs(j));
                    match seen {
                        None => seen = Some(w),
                        Some(prev) if (prev - w).abs() > 1e-9 * prev.abs().max(1.0) => {
                            diags.push(
                                Diagnostic::warning(
                                    "W_KAPPA_WEIGHT_VARIES_WITHIN_OCCASION",
                                    format!(
                                        "[parameters] kappa `{name}` weight `{}` is not constant \
                                         within {occ} of subject `{}` ({prev} then {w}). \
                                         κ is drawn once per {drawn_per}, so the {} \
                                         effective variance Ω_IOV/W is ambiguous; the records are \
                                         each scaled by their own weight.",
                                        weight.expr,
                                        subj.id,
                                        if model.has_nested_levels() {
                                            "group's"
                                        } else {
                                            "occasion's"
                                        }
                                    ),
                                )
                                .with_block("parameters"),
                            );
                            break 'kappa;
                        }
                        Some(_) => {}
                    }
                }
            }
        }
    }
    diags
}

/// Whether a data-reader warning is inapplicable to this model and should not be
/// surfaced. The reader is model-blind, so some findings are about a shape the model
/// cannot have. Shared by `fit()` and `ferx check`.
///
/// - `W_NO_DOSES` on a compartment-free model (#811): every model-based
///   meta-analysis dataset is dose-free, so the "check the AMT column" advice is
///   wrong, not merely noisy.
/// - `W_CMT_DEFAULTED` on a model for which `CMT` addresses nothing (#1009); see
///   [`cmt_defaulting_is_ambiguous`].
///
/// `options` is read only by the `W_CMT_DEFAULTED` arm, for
/// [`CmtConsumer::DataSelectionFilter`]: a `[data_selection]` clause comparing `CMT`
/// consumes the resolved compartment that lives on [`FitOptions`] (#1409). Callers
/// pass the options the read will use.
pub(crate) fn reader_warning_suppressed(
    model: &CompiledModel, options: &FitOptions, warning: &str,
) -> bool {
    if warning.starts_with("W_CMT_DEFAULTED") {
        // A summary that reports rows a `CMT`-reading `[data_selection]` rule DELETED
        // is never suppressed, whatever `options` say. The reader only counts such a
        // row when the rule that removed it actually read `CMT`, so the finding
        // carries its own proof that the channel is live — and that is the only way
        // the entry points with no `&FitOptions` (`predict`, `simulate`, the adaptive
        // driver, and any caller that filtered its population before handing it over)
        // can report it at all (#1409 review). Keyed on the reader's own constant, so
        // the two cannot drift.
        if warning.contains(crate::io::datareader::CMT_FILTER_DELETED_MARKER) {
            return false;
        }
        return !cmt_defaulting_is_ambiguous(model, options);
    }
    model.is_algebraic() && warning.starts_with("W_NO_DOSES")
}

/// The data reader's warnings on `population` that `fit()` reports: those
/// [`reader_warning_suppressed`] does not withhold. A fit's `warnings` carry them, and
/// so does a refused fit's error (#3209).
pub(crate) fn reported_reader_warnings(
    model: &CompiledModel, options: &FitOptions, population: &Population,
) -> Vec<String> {
    population
        .warnings
        .iter()
        .filter(|w| !reader_warning_suppressed(model, options, w))
        .cloned()
        .collect()
}

/// Whether this model reads a row's `CMT` for anything, so that a `CMT` the reader
/// had to invent could change a number (#1009).
///
/// **Derived from an enumeration, not a list of model classes.** Three review rounds
/// on PR #1404 broke a hand-written class list the same way; #1409 replaced it with
/// [`CmtConsumer`]: every channel that reads a row's `CMT` is a variant, each
/// answers off the engine's own routing table, and this is their OR. A new consumer
/// is a compile error in [`CmtConsumer::is_live`] and a red
/// `every_cmt_consumer_has_a_fixture_where_it_is_the_only_live_one` until classified.
///
/// The state count behind [`CmtConsumer::DoseCompartment`] deliberately includes the
/// injected joint-PK-TTE `__chz_*` accumulators: they exist only with an
/// `[event_model]`, which routes rows *by CMT*, so a dataset with no `CMT` column
/// starves the endpoint. Counting them cannot give a false positive; excluding them
/// would give a false negative.
fn cmt_defaulting_is_ambiguous(model: &CompiledModel, options: &FitOptions) -> bool {
    CmtConsumer::iter().any(|c| c.is_live(model, options))
}

/// Declares [`CmtConsumer`] and its complete list from **one** token sequence, so a
/// variant cannot exist without being in [`CmtConsumer::ALL`]. A hand-written array
/// beside the enum went stale (#1423: a 7th variant had `match` arms but no array
/// entry; all 22 unit tests stayed green), and a `next()` chain left variants
/// unreachable. Stable Rust cannot otherwise enumerate a type's variants.
macro_rules! cmt_consumers {
    ($( $(#[$meta:meta])* $name:ident ),+ $(,)?) => {
        /// Every channel that reads a row's `CMT`, so the compartment the reader had to
        /// invent could change a number (#1409). This enum *is* the scope of
        /// `W_CMT_DEFAULTED`. A new variant goes in the `cmt_consumers!` list (so it is in
        /// [`Self::ALL`]) and is a compile error in [`Self::is_live`] until classified.
        ///
        /// Each arm asks the **consumer's own** routing table rather than restating it:
        /// `OdeSpec::n_states` / `PkTopology::channels` for the dose channel,
        /// `api::run::obs_routing_for` for the endpoint channel, and `SelectionFilter` for
        /// the filter channel.
        #[derive(Debug, Clone, Copy, PartialEq, Eq)]
        pub(crate) enum CmtConsumer {
            $( $(#[$meta])* $name, )+
        }

        impl CmtConsumer {
            /// Every variant, in declaration order — expanded from the same list as
            /// the enum itself, so it cannot omit one.
            pub(crate) const ALL: &'static [CmtConsumer] = &[ $( CmtConsumer::$name ),+ ];
        }
    };
}

cmt_consumers! {
    /// Which compartment a **dose** row lands in — `[odes]` states, or an
    /// analytical topology's `channels` (an oral model's `CMT=2` is a real
    /// depot-bypassing central bolus, a 2-cpt model's `CMT=2` the peripheral).
    DoseCompartment,
    /// Which **scale** an observation uses — `[scaling] obs_scale[CMT=N]`.
    ///
    /// Parses on an analytical model, where the dose channel may be inert, and
    /// `pk::validate_per_cmt_scaling` only checks that the *observed* CMTs have
    /// entries — so a `CMT`-less dataset keys every row to 1, `{1} ⊆ {1, 2}`, and
    /// validation passes. Measured on `pk one_cpt_iv` with `obs_scale[CMT=1] = 1000`
    /// / `obs_scale[CMT=2] = 1`: the same data spelled `CMT=2` gives OFV **0.0357**,
    /// with the column dropped **6097015712.1246**.
    PerCmtScaling,
    /// Which **error model** an observation uses — `CMT=N: DV ~ ...`.
    PerCmtErrorModel,
    /// Which **readout** an observation reads — `y[CMT=N]`, on either engine.
    ///
    /// Measured on a one-state `[odes]` model `d/dt(central) = -CL/V*central` with
    /// `y[CMT=1] = central/V` and `y[CMT=2] = central/V*1000`: OFV **10028.0940**
    /// with the column, **0.0357** without, and `ferx check` silent both ways before
    /// #1404.
    PerCmtReadout,
    /// Which **endpoint** a row routes to — `[event_model] cmt`, or a binary /
    /// categorical / CTMM endpoint's CMT.
    EndpointRouting,
    /// Which rows are **kept at all** — a `[data_selection]` clause comparing `CMT`.
    DataSelectionFilter,
}

impl CmtConsumer {
    /// Every channel, in declaration order.
    pub(crate) fn iter() -> impl Iterator<Item = CmtConsumer> {
        CmtConsumer::ALL.iter().copied()
    }

    /// Whether this channel actually reads `CMT` on this model + options.
    ///
    /// The arms are deliberately **disjoint in what they accept**: `PerCmtErrorModel`
    /// requires a non-empty map and `EndpointRouting` covers the empty one, so each arm is
    /// the only reason some model reports and deleting either reddens a test. (Before
    /// #1409 the empty map was the only thing that reported an endpoint model; a
    /// `!m.is_empty()` gate silenced a measured mis-routing: competing risks at
    /// `cmt = 1` / `cmt = 2`, one cell spelled `x`, OFV 27.8497 against 28.3610.)
    /// `ErrorSpec::Selected` is correctly absent: it resolves its branch from the
    /// covariate selector, never from `obs_cmts`.
    pub(crate) fn is_live(self, model: &CompiledModel, options: &FitOptions) -> bool {
        let per_cmt = |r: &crate::ode::OdeReadout| matches!(r, crate::ode::OdeReadout::PerCmt(_));
        match self {
            CmtConsumer::DoseCompartment => addressable_dose_compartments(model) > 1,
            CmtConsumer::PerCmtScaling => matches!(model.scaling, ScalingSpec::PerCmt(_)),
            // Non-empty only. An empty map dispatches no error model at all; it is
            // what the parser hands every endpoint-only model, and that model is
            // reported by `EndpointRouting` below on its own merits.
            CmtConsumer::PerCmtErrorModel => {
                matches!(&model.error_spec, ErrorSpec::PerCmt(m) if !m.is_empty())
            }
            // Both readout structs. `OdeReadout::PerCmt` is dispatched on
            // `subject.obs_cmts` from `OdeSpec::readout` for an `[odes]` model
            // (`ode::predictions::read_observable`, and `sens::ode_provider` for the
            // `Dual2` twin) and from `AnalyticReadout::readout` for an analytical
            // one. #1404 round 2 inspected only the second.
            CmtConsumer::PerCmtReadout => {
                model.ode_spec.as_ref().is_some_and(|s| per_cmt(&s.readout))
                    || model.analytic_readout.as_ref().is_some_and(|ar| per_cmt(&ar.readout))
            }
            CmtConsumer::EndpointRouting => crate::api::run::model_routes_rows_by_cmt(model),
            CmtConsumer::DataSelectionFilter => data_selection_reads_cmt(options),
        }
    }

    /// The compartments this channel's **declared-side** map names, plus the syntax that
    /// spells one entry and the `[block]` it is written in; `None` for a channel with no
    /// such map (#1405).
    ///
    /// The mirror of [`Self::is_live`]: that asks whether the channel reads `CMT`, this
    /// asks *which* compartments it was told about, so `declared − observed` can be
    /// reported. Exhaustive over the enum on purpose, so a new `cmt_consumers!` entry is
    /// a compile error until classified; a `None` is a decision, not an omission.
    ///
    /// **The set is the gate.** `check_per_cmt_unmatched` reaches this through
    /// [`check_model_data_warnings`], which has no `&FitOptions` for [`Self::is_live`]
    /// (widening that `pub` signature would be an API change). The two agree by
    /// construction (each arm reads the field its `is_live` arm matches; an empty map
    /// gives an empty difference), pinned by
    /// `declared_cmts_is_some_only_when_the_channel_is_live`.
    pub(crate) fn declared_cmts(
        self, model: &CompiledModel,
    ) -> Option<(&'static str, &'static str, std::collections::BTreeSet<usize>)> {
        use std::collections::BTreeSet;
        // The `[block]` the entry is written in travels with the syntax rather than
        // being re-derived by the caller. `check_per_cmt_unmatched` first picked it
        // with a `match consumer { PerCmtErrorModel => .., _ => "scaling" }`, and that
        // `_` is the hand-written list this accessor exists to delete: a new
        // `cmt_consumers!` variant would have inherited `"scaling"` in silence instead
        // of failing to compile here (#1456 review r1).
        let keys = |set: BTreeSet<usize>, syntax: &'static str, block: &'static str| {
            (!set.is_empty()).then_some((syntax, block, set))
        };
        match self {
            // A dose row names its own compartment in the data; the model declares no
            // list of dose targets that could go unmatched. The opposite direction — a
            // dose to a compartment the model does not have — is `check_dose_compartments`.
            CmtConsumer::DoseCompartment => None,
            CmtConsumer::PerCmtScaling => match &model.scaling {
                ScalingSpec::PerCmt(map) => {
                    keys(map.keys().copied().collect(), "[scaling] obs_scale[CMT=N]", "scaling")
                }
                _ => None,
            },
            CmtConsumer::PerCmtErrorModel => match &model.error_spec {
                ErrorSpec::PerCmt(map) => {
                    keys(map.keys().copied().collect(), "[error_model] CMT=N:", "error_model")
                }
                _ => None,
            },
            // Both readout structs, unioned — `OdeReadout::PerCmt` is dispatched from
            // `OdeSpec::readout` on an `[odes]` model and from `AnalyticReadout::readout`
            // on an analytical one, and a model carries at most one of the two.
            CmtConsumer::PerCmtReadout => {
                let per_cmt = |r: &crate::ode::OdeReadout| match r {
                    crate::ode::OdeReadout::PerCmt(map) => {
                        map.keys().copied().collect::<BTreeSet<usize>>()
                    }
                    _ => BTreeSet::new(),
                };
                let mut set = BTreeSet::new();
                if let Some(s) = model.ode_spec.as_ref() {
                    set.extend(per_cmt(&s.readout));
                }
                if let Some(ar) = model.analytic_readout.as_ref() {
                    set.extend(per_cmt(&ar.readout));
                }
                // A compartment-free model writes its `y[CMT=N]` entries in
                // `[structural_model]`; it has no `[scaling]` block (#1827).
                if model.is_algebraic() {
                    keys(set, "[structural_model] y[CMT=N]", "structural_model")
                } else {
                    keys(set, "[scaling] y[CMT=N]", "scaling")
                }
            }
            // Already an *error*, not a warning: `E_ENDPOINT_NO_RECORDS` reports a
            // declared endpoint with no row routed to it, so reporting it here would
            // duplicate it at a lower severity.
            CmtConsumer::EndpointRouting => None,
            // Lives on `FitOptions` rather than on the model, and declares a predicate
            // over rows, not a set of compartments. `W_FILTER_COLUMN_ABSENT` is the
            // reader's own report for a clause that can never fire.
            CmtConsumer::DataSelectionFilter => None,
        }
    }
}

/// Whether a `[data_selection]` clause compares the `CMT` column (#1409).
///
/// `resolve_row_cmt`'s own doc says it is shared by "the dose row, the observation
/// row **and the `[data]` selection filter's `RowContext`**" — the filter is fed the
/// *defaulted* value, so a clause naming `CMT` decides which rows are scored on a
/// compartment the reader invented. Measured on `pk one_cpt_iv` with
/// `[data_selection] ignore = CMT == 2`, one observation cell spelled `2` against
/// `x` and nothing else changed: 3 records scored at −5.7650 against 4 at −5.2516,
/// with `ferx check` reporting `ok — 0 warning(s)` both ways. The row the filter was
/// told to drop is silently kept and scored. (Those are the realised numbers of
/// `tests/cmt_data_selection_scope.rs`, printed by it on every run. #1409's own
/// reprex reports −4.6162 / −6.9517 — the same defect on its own dataset, not this
/// fixture; quoting those here described a measurement nothing in the tree makes.)
///
/// Asked of the compiled clauses rather than of the raw strings, so the answer
/// tracks what the filter actually parses (`CMT`/`cmt` case-folding, `&&`-joined
/// sub-expressions, the bare-identifier `IGNORE=C` shorthand) instead of a second
/// spelling of it here. A clause that does not parse answers **true**: the read is
/// about to fail on it anyway, so an extra warning can mask nothing, while `false`
/// would silently narrow the predicate on an expression nobody has inspected.
fn data_selection_reads_cmt(options: &FitOptions) -> bool {
    match crate::io::datareader::SelectionFilter::from_opts(
        &options.ignore_exprs,
        &options.accept_exprs,
        // `ignore_subjects` compares `Subject::id` and never reads a row's CMT.
        &[],
    ) {
        Ok(filter) => filter.references_column("cmt"),
        Err(_) => true,
    }
}

/// How many compartments a *dose* row's `CMT` can route to on whichever engine
/// serves this model.
///
/// Read off each engine's own routing table: `OdeSpec::n_states` for an `[odes]`
/// model, `PkTopology::addressable_dose_compartments` (the live entries of the table
/// `dose_needs_event_walk` dispatches on) for an analytical `pk` model.
///
/// The analytical arm is **not** a formality: `ONE_CPT_ORAL` is
/// `channels: [Some(Depot), Some(Central)]`, so `CMT=2` on an oral model is the
/// depot-bypass central bolus (#350) and `TWO_CPT_IV` routes `CMT=2` to the
/// peripheral. A dataset that meant one of those and lost its `CMT` column silently
/// gets a compartment-1 bolus (the #1009 defect on the other engine).
///
/// `0` for a model no closed form serves (see [`analytical_closed_form_dispatched`])
/// and for the transit / inverse-Gaussian closed forms (`dose.cmt` is never read).
fn addressable_dose_compartments(model: &CompiledModel) -> usize {
    if let Some(spec) = model.ode_spec.as_ref() {
        return spec.n_states;
    }
    if !analytical_closed_form_dispatched(model) {
        return 0;
    }
    model.pk_model.topology().addressable_dose_compartments()
}

/// Whether an analytical closed form is what actually serves this model's
/// predictions, the condition for [`CompiledModel::pk_model`] to mean anything.
///
/// The *positive* question rather than `!is_algebraic()` (#1409): `is_algebraic()`
/// marks a compartment-free `$PRED`-equivalent model (#811), but an endpoint-only
/// model (TTE, binary, categorical) has no `[structural_model]` and the parser gives
/// it a **placeholder** `PkModel::OneCptIv` that must never be dispatched on (#1356).
///
/// The three conditions mirror `pk::predict_subject`'s dispatch order:
/// `is_algebraic()`, then `ode_spec`, then the closed form. The third is the one that
/// dispatch cannot see: it never runs on an endpoint-only model because that model
/// scores no Gaussian observation (an empty `ErrorSpec` dispatch table).
fn analytical_closed_form_dispatched(model: &CompiledModel) -> bool {
    if model.is_algebraic() || model.ode_spec.is_some() {
        return false;
    }
    model_scores_gaussian_observations(model)
}

/// The *fatal* model-vs-population checks every `simulate()` entry point owes its
/// caller (#1083).
///
/// `fit()` runs these through [`check_model_data`]; the simulation paths used to pick
/// different subsets. A weight is the one covariate whose failure is silent both ways:
/// `BinOp::Div` returns `0.0` rather than `inf` for an underflowing divisor, so a
/// missing arm size collapses `κ/√W` to *zero* and a missing standard error collapses
/// the `weight = <expr>` loading so the simulated observation *is* its own IPRED. Both
/// produce plots. Ordered covariates-first so the first error reported by existing
/// callers is unchanged.
pub(crate) fn check_simulation_data(
    model: &CompiledModel, population: &Population,
) -> Vec<Diagnostic> {
    // Alone, as `fit()` has it (#3190): the checks below would report symptoms of it.
    if let Some(d) = emptied_by_selection(population) {
        return vec![d];
    }
    let mut diags = check_unbound_theta_levels(model, UnboundLevelsEntry::Simulate);
    diags.extend(check_covariate_model_bound(model));
    diags.extend(check_covariate_levels(model, population));
    diags.extend(check_level_index_columns(model, population, LevelDataEntry::Run));
    diags.extend(check_covariates(model, population));
    diags.extend(check_derived_names(model, population));
    // An unknown or ambiguous `[output]` name, refused as `fit()` refuses it (#3476);
    // the callers read errors only, so `W_OUTPUT_DUPLICATE` is dropped here.
    diags.extend(validate_output_columns(model, population));
    // Unrouted half only: a design template has no event rows by construction. An
    // unrouted template would otherwise simulate *no* events (the TTE draw is keyed
    // on `obs_records`) and emit a concentration for every event-CMT design row.
    diags.extend(check_endpoint_routing(model, population, false));
    diags.extend(check_kappa_weights(model, population));
    diags.extend(check_theta_gather_indices(model, population));
    diags.extend(check_residual_magnitude(model, population));
    diags
}

/// A data selection that leaves no subject: a simulation of it is an empty result that looks
/// like an answer (#948). A population from which the
/// selection removed no subject is the caller's own.
fn emptied_by_selection(population: &Population) -> Option<Diagnostic> {
    let x = population.exclusions.as_ref()?;
    (population.subjects.is_empty() && !x.excluded_subject_ids.is_empty()).then(|| {
        let message = format!(
            "the data selection leaves no subject to simulate: it removed {} subject(s). Check its \
             `ignore` / `accept` / `ignore_subjects` rules.",
            x.excluded_subject_ids.len()
        );
        Diagnostic::error("E_NO_SCORED_OBSERVATIONS", message).with_block("data_selection")
    })
}

/// All data-dependent *fatal* compatibility checks between a compiled model and
/// a dataset, collected into one diagnostic list. Shared by `fit()` (which
/// stops at the first error via
/// [`first_error`](crate::diagnostics::first_error)) and `ferx check` (which
/// reports every finding). Check order matches the historical inline order in
/// `fit()` so the first error is unchanged: covariates, endpoint routing (#1199,
/// ahead of the per-CMT checks so it names the cause), scaling, error model,
/// iov occasions.
///
/// It is also the validation a caller of the public low-level entries
/// (`stats::likelihood::individual_nll*`) must run itself, once per model and dataset:
/// those entries check nothing, and its frozen-snapshot refusals (#741, #1918) are
/// the ones whose silent alternative is a wrong likelihood (#1926).
pub fn check_model_data(model: &CompiledModel, population: &Population) -> Vec<Diagnostic> {
    // Default (no model-side occasion rule): occasions, if any, come from the data.
    check_model_data_rule(model, population, &IovOccasionRule::Column)
}

/// A `FREMTYPE` that `frem_predictions` does not name would be scored as a PK
/// observation.
fn check_frem_types(model: &CompiledModel, population: &Population) -> Option<Diagnostic> {
    let frem = model.frem_config.as_ref()?;
    let unnamed: std::collections::BTreeSet<u16> = population
        .subjects
        .iter()
        .flat_map(|s| s.fremtype.iter().copied())
        .filter(|t| *t > 0 && !frem.fremtype_to_indices.contains_key(t))
        .collect();
    (!unnamed.is_empty()).then(|| {
        Diagnostic::error(
            "E_FREM_UNNAMED_FREMTYPE",
            format!(
                "the data has FREMTYPE value(s) {unnamed:?} that `frem_predictions` does not \
                 name; add them there or remove the rows."
            ),
        )
        .with_block("fit_options")
    })
}

/// [`check_model_data`] variant aware of the model-side IOV occasion rule, so the
/// `E_IOV_MISSING_OCC` check can be skipped when `iov_occasion` will derive the
/// labels at fit time. Used by `fit()` and the `ferx check` path.
pub fn check_model_data_rule(
    model: &CompiledModel, population: &Population, iov_rule: &IovOccasionRule,
) -> Vec<Diagnostic> {
    check_model_data_rule_at(model, population, iov_rule, &model.default_params)
}

/// [`check_model_data_rule`] at the parameter set a fit starts from. The one check
/// that reads parameters, a `correlation` line's admissible ρ (#1081), reads
/// `params`' θ bounds and `FIX` flags: `fit()` passes its `init_params`, which a
/// caller (ferx-r, `--inits-from-nca`) may have replaced — the reason
/// `check_variance_init_rails` reads them too (#1229).
pub(crate) fn check_model_data_rule_at(
    model: &CompiledModel, population: &Population, iov_rule: &IovOccasionRule,
    params: &ModelParameters,
) -> Vec<Diagnostic> {
    let mut diags = model_data_errors(model, population, iov_rule, params);
    diags.extend(residual_correlation_confounded_eta(model, population, iov_rule, params));
    diags
}

/// Every check of [`check_model_data_rule_at`] but the #2928 eta probe, which evaluates the
/// predictor and so runs only on data these pass ([`subject_partition_match`]).
fn model_data_errors(
    model: &CompiledModel, population: &Population, iov_rule: &IovOccasionRule,
    params: &ModelParameters,
) -> Vec<Diagnostic> {
    let mut diags = check_finite_observations(population);
    diags.extend(check_covariate_model_bound(model));
    // No subject (a `[data_selection]` that removed every row, or an empty in-memory
    // population): every data check below reports a symptom of that, e.g. a covariate
    // "not read" because no subject carries it (#3190), so refuse with the count alone.
    if population.subjects.is_empty() {
        diags.extend(check_scored_observations(population));
        return diags;
    }
    diags.extend(check_covariate_levels(model, population));
    diags.extend(check_level_index_columns(model, population, LevelDataEntry::Fit));
    diags.extend(check_covariates(model, population));
    diags.extend(check_derived_names(model, population));
    // Before the per-CMT checks: an unrouted endpoint CMT would otherwise surface as
    // `E_PER_CMT_ERROR_MODEL` ("CMT 3 has no error model") and name the wrong cause.
    diags.extend(check_endpoint_routing(model, population, true));
    diags.extend(check_per_cmt_scaling(model, population));
    diags.extend(check_per_cmt_error_model(model, population));
    diags.extend(check_residual_magnitude(model, population));
    diags.extend(check_frem_types(model, population));
    diags.extend(check_residual_correlation(model, population, params));
    diags.extend(check_censored_correlation(model, population, params));
    diags.extend(residual_correlation_confounded(model, population, iov_rule));
    // Errors only; the within-occasion-variation *warning* is a separate walk,
    // surfaced by `check_model_data_warnings` so `fit()` reports it too (this
    // list is consumed error-first by `first_error`).
    diags.extend(check_kappa_weights(model, population));
    diags.extend(check_theta_gather_indices(model, population));
    diags.extend(check_iov_occasions(model, population, iov_rule));
    diags.extend(check_nested_levels(model, population));
    diags.extend(check_absorption_dosing(model, population));
    diags.extend(check_modeled_dose_rates(model, population));
    diags.extend(check_dose_compartments(model, population));
    diags.extend(check_dose_attr_finiteness(model, population));
    diags.extend(check_negative_lagtime(model, population, &params.theta));
    diags.extend(validate_output_columns(model, population));
    // `fit()` refuses both of these inline, ahead of this list, so they change no first
    // error of `fit()`'s; listed here so `ferx check` reports what `fit()` refuses (#1774).
    diags.extend(check_analytic_readout_support(model, population));
    #[cfg(feature = "survival")]
    diags.extend(check_survival_tv_covariates(model, population));
    // A TIME-dependent disposition on a drug-driven CTMM generator (#1918). A function of
    // the model alone, but listed here too so this public list is the one call that guards
    // the public low-level entries (`stats::likelihood::individual_nll*`), which validate
    // nothing (#1926). `ferx check` also reports it without `--data`, and drops this copy.
    // An ODE-accumulated hazard reads `$PK` per record and is not refused (#1920).
    #[cfg(feature = "markov")]
    diags.extend(check_ctmm_time_dependent_pk_diags(model));
    // The same for the endpoint records `fit()` refuses inline: RTTE records out of order
    // or interval-censored, a binary state outside {0, 1}, CTMM states and times (#1788).
    #[cfg(feature = "survival")]
    diags.extend(check_rtte_records_diags(model, population));
    #[cfg(feature = "survival")]
    diags.extend(crate::model_checks::check_tte_records(model, population));
    #[cfg(feature = "survival")]
    diags.extend(check_binary_states(model, population));
    #[cfg(feature = "markov")]
    diags.extend(check_ctmm_records(model, population));
    // Last, so every more specific data code — `E_NONFINITE_DV`, `E_ENDPOINT_NO_RECORDS`,
    // `E_ENDPOINT_UNROUTED` — still wins `first_error` in `fit()` with its old text (#1491).
    diags.extend(check_scored_observations(population));
    // After every other data check: `fit()` refused this after all of them, on the
    // population its derived rule had labelled (#757). Shared since #1788, so `ferx check
    // --data` reports it too.
    diags.extend(check_single_derived_occasion(model, population, iov_rule));
    diags
}

/// The `[odes]` RHS-route note (#2681) as an informational `ferx check` row: the text
/// `fit()` reports, under the code that opens it.
///
/// Each code is spelled as a literal at its `Diagnostic::info` call, not passed through
/// `code`: the registry test finds an informational code by the literal there, and checks
/// the docs' `info` severity column against it (#2387).
pub(crate) fn check_ode_rhs_route(model: &CompiledModel) -> Option<Diagnostic> {
    let (code, msg, _) = model.ode_spec.as_ref()?.rhs_program.as_ref()?.route_note()?;
    let d = if code == "W_ODE_RHS_NOT_NATIVE" {
        Diagnostic::info("W_ODE_RHS_NOT_NATIVE", msg)
    } else {
        debug_assert_eq!(code, "W_ODE_RHS_INTERPRETED");
        Diagnostic::info("W_ODE_RHS_INTERPRETED", msg)
    };
    Some(d.with_block("odes"))
}

/// `E_IOV_SINGLE_OCCASION` when a derived `iov_occasion` rule (`dose` / `time(...)`) gives
/// every subject at most one occasion (#757, #1788): the per-occasion κ is then added once
/// per subject, exactly like an η, so it is confounded with between-subject variability
/// and unidentifiable. The dataset-column path is guarded by `E_IOV_MISSING_OCC`, which a
/// derived rule suppresses, so this re-establishes the invariant on the derived labels.
///
/// The labels are derived here as `fit()` derives them ([`with_derived_occasions`]), so a
/// population passed in unlabelled, or with column labels the rule replaces, is counted
/// as the fit would count it. A model with nested levels is left alone: its groups are
/// its level cells, and `check_nested_levels` refuses a derived rule on one.
fn check_single_derived_occasion(
    model: &CompiledModel, population: &Population, iov_rule: &IovOccasionRule,
) -> Vec<Diagnostic> {
    if model.n_kappa == 0 || *iov_rule == IovOccasionRule::Column || model.has_nested_levels() {
        return Vec::new();
    }
    let derived = with_derived_occasions(model, population, Some(iov_rule));
    if max_obs_dose_occasions(&derived) > 1 {
        return Vec::new();
    }
    vec![iov_single_occasion(
        "The `iov_occasion` rule produced only a single occasion for every subject, so the \
         per-occasion kappa (IOV) cannot be separated from between-subject variability (it \
         is unidentifiable). Use `iov_occasion = time(...)` with breakpoints inside the \
         sampling window, `iov_occasion = dose` on a multiple-dose design, or supply an \
         `iov_column`.",
    )]
}

/// A population must carry at least one record the likelihood scores (#1491).
///
/// "Scored" is what the objective reads: `observations` (the reader has dropped
/// `DV = .`, `MDV = 1` and filtered rows; CENS rows are in it under both
/// `bloq_method`s) plus `obs_records` (TTE incl. censoring-only, binary, categorical,
/// CTMM). With none the data term is identically 0 and `fit()` used to return OFV 0 at
/// the initial estimates while `ferx check` called the pair valid (only a `[priors]` /
/// NN-regularization penalty could move an estimate, #1829).
///
/// One population-level finding; the reader's per-subject "all observation records
/// were excluded" warnings stay. The second sentence of the message is gated on whether
/// `[data_selection]` removed a row classed as an observation (the filter's own
/// classification: `ExclusionSummary::n_obs_excluded` counts a `DV = .` row too,
/// #1405), so it says what the filter removed, not that it removed every *scored*
/// observation.
fn check_scored_observations(population: &Population) -> Vec<Diagnostic> {
    if population.n_scored_records() > 0 {
        return Vec::new();
    }
    let count = format!(
        "The population has {} subject(s) but nothing the likelihood can score: 0 Gaussian \
         observations and 0 endpoint (TTE / binary / categorical / Markov) records. The data \
         would contribute nothing to the objective, so no estimate could move off its initial \
         value except under a prior or a regularization penalty.",
        population.subjects.len()
    );
    let cause = match population.exclusions.as_ref().filter(|x| x.n_obs_excluded > 0) {
        Some(x) => format!(
            "`[data_selection]` removed {} row(s) classed as observations and {} subject(s) \
             entirely; check its `ignore` / `accept` clauses.",
            x.n_obs_excluded,
            x.excluded_subject_ids.len()
        ),
        None => "A row is scored when it has `EVID = 0`, `MDV = 0` and a `DV` (a `DV = .` \
                 row is skipped), or when it is routed to a declared endpoint."
            .to_string(),
    };
    vec![Diagnostic::error("E_NO_SCORED_OBSERVATIONS", format!("{count} {cause}"))]
}

/// Every scored observation must be a finite number.
///
/// Nothing else on the fit path tests `observations` for finiteness (TIME is checked,
/// DV was not), so a `NaN` reached the likelihood as a silent `NaN` objective or was
/// laundered into a finite value (LTBS case 2 floors `NaN.max(LTBS_FLOOR)`, since
/// `f64::max` returns the non-NaN operand).
///
/// Typical cause: misuse of
/// [`read_population_for_simulation`](crate::api::read_population_for_simulation)
/// (#957), which keeps a missing `DV` as a `NaN` design point. A hand-built
/// `Population` with a `NaN` DV is caught the same way.
fn check_finite_observations(population: &Population) -> Vec<Diagnostic> {
    let Some(subject) =
        population.subjects.iter().find(|s| s.observations.iter().any(|v| !v.is_finite()))
    else {
        return Vec::new();
    };
    let n_bad = subject.observations.iter().filter(|v| !v.is_finite()).count();
    vec![Diagnostic::error(
        "E_NONFINITE_DV",
        format!(
            "Subject '{}' has {} non-finite observation(s) (NaN/Inf). A DV must be a finite \
             number to be scored.",
            subject.id, n_bad
        ),
    )
    .with_suggestion(
        "If this population came from `read_population_for_simulation` (a `DV = .` design \
         template), it is a simulation input, not a fit input — its missing DVs are NaN \
         placeholders for values that have not been generated yet. Read the dataset with \
         `read_population_for` to fit it.",
    )]
}

/// The gate of `E_IOV_MISSING_OCC`, shared by the dataset check
/// (`check_iov_occasions`) and the `[simulation]` one
/// (`check_simulation_iov_occasions`), which differ only in their advice (#2005).
/// When `n_kappa > 0` but every subject has an empty `occasions` vector the kappa
/// random effects are silently ignored.
fn iov_occasions_missing(
    model: &CompiledModel, population: &Population, iov_rule: &IovOccasionRule,
) -> bool {
    // A model-side occasion rule (`iov_occasion = dose | time(...)`) populates the
    // occasion labels at fit time from each subject's timeline, so the dataset need
    // not carry them — the empty-occasions check does not apply.
    // `all()` on an empty iterator is vacuously true; an empty population is not
    // a missing-OCC problem so skip the check when there are no subjects.
    // Nested levels (#1082) name their groups from the level columns when the population
    // is prepared, so neither a dataset nor a simulated template carries occasion labels;
    // `check_nested_levels` checks the columns instead.
    model.n_kappa > 0
        && !model.has_nested_levels()
        && *iov_rule == IovOccasionRule::Column
        && !population.subjects.is_empty()
        && population.subjects.iter().all(|s| s.occasions.is_empty())
}

/// IOV models require occasion labels in the dataset — catch their absence early
/// instead of silently ignoring the kappas.
fn check_iov_occasions(
    model: &CompiledModel, population: &Population, iov_rule: &IovOccasionRule,
) -> Vec<Diagnostic> {
    if !iov_occasions_missing(model, population, iov_rule) {
        return Vec::new();
    }
    vec![Diagnostic::error(
        "E_IOV_MISSING_OCC",
        "Model declares kappa (IOV) parameters but no occasion labels were found. Either set \
         `iov_column = \"OCC\"` (or the relevant column name) to read occasions from the dataset, \
         or set `iov_occasion = dose` / `iov_occasion = time(...)` to derive them in the model — \
         both in [fit_options] — so that per-occasion kappas can be estimated.",
    )
    .with_block("fit_options")]
}

/// The data checks of a model with nested levels (#1082), in this order:
///
/// - `E_LEVEL_MISSING_LABEL`: a record with no value (absent or `NaN`) in a level
///   column, or with a blank level cell the reader filled from another record
///   (`Subject::filled_cells`, #2036). Every record needs its full label path.
/// - `E_LEVEL_SINGLE_MEMBER`: a level with at most one group inside every group of
///   its parent, with a κ that has the same readers as a random effect of the parent
///   level; that κ is the parent's random effect by another name. A level where some
///   parents have several members is identified and not refused.
///
/// A `theta NAME[COL, …]` level block nested in the groups of a κ's level is not
/// refused here: the level-block binder measures the κ on those groups (#2034).
fn check_nested_levels(model: &CompiledModel, population: &Population) -> Vec<Diagnostic> {
    use crate::stats::nested_levels::label_path;
    let Some(levels) = model.nested_levels() else {
        return Vec::new();
    };
    let missing = check_level_labels(model, population);
    if !missing.is_empty() {
        return missing;
    }

    // Per level, whether every parent group holds at most one of its groups, on the
    // observation rows. A group's key is its label path, so the parent's key is the
    // path one level shorter (the subject itself at level 0).
    let n_eta = model.n_eta;
    for (l, level) in levels.levels.iter().enumerate() {
        let mut child_of: std::collections::HashMap<(usize, Vec<u64>), Vec<u64>> =
            std::collections::HashMap::new();
        let mut single = true;
        'subjects: for (s, subj) in population.subjects.iter().enumerate() {
            for j in 0..subj.obs_times.len() {
                let Some(path) = label_path(levels, subj.obs_cov(j)) else {
                    continue;
                };
                let parent = (s, path[..l].to_vec());
                let me = path[..=l].to_vec();
                if *child_of.entry(parent).or_insert_with(|| me.clone()) != me {
                    single = false;
                    break 'subjects;
                }
            }
        }
        if !single {
            continue;
        }
        let parent_res: Vec<usize> = if l == 0 {
            (0..n_eta).collect()
        } else {
            (0..model.n_kappa)
                .filter(|&k| levels.kappa_level[k] == l - 1)
                .map(|k| n_eta + k)
                .collect()
        };
        for k in (0..model.n_kappa).filter(|&k| levels.kappa_level[k] == l) {
            let readers = &levels.readers[n_eta + k];
            if readers.is_empty() {
                continue;
            }
            let Some(&twin) = parent_res.iter().find(|&&r| levels.readers[r] == *readers) else {
                continue;
            };
            let twin_name = if twin < n_eta {
                model.eta_names[twin].clone()
            } else {
                model.kappa_names[twin - n_eta].clone()
            };
            let parent = if l == 0 {
                "subject".to_string()
            } else {
                format!("`{}` group", levels.levels[l - 1].name)
            };
            return vec![Diagnostic::error(
                "E_LEVEL_SINGLE_MEMBER",
                format!(
                    "level `{}` has a single group inside every {parent}, so kappa `{}` moves \
                     the same records as `{twin_name}` does, through the same parameters ({}): \
                     the two variances cannot be told apart. Drop one of the two random \
                     effects, or drop the level.",
                    level.name,
                    model.kappa_names[k],
                    readers.join(", ")
                ),
            )
            .with_block("parameters")];
        }
    }

    Vec::new()
}

/// `W_LEVEL_SUMMARY` (#2035): one informational row per level of a model with nested
/// levels, outermost first: group count, groups per parent (min / median / max), how
/// many parents hold a single group, and the kappas at the level. It shows the partial
/// singletons that `E_LEVEL_SINGLE_MEMBER` (every parent single, a κ twin) does not
/// refuse.
///
/// Counted on the observation records, as `check_nested_levels` counts them. Nothing
/// is reported while a label is missing (`E_LEVEL_MISSING_LABEL`). `ferx check --data`
/// only: `fit()` does not record it.
pub(crate) fn check_level_summary(
    model: &CompiledModel, population: &Population,
) -> Vec<Diagnostic> {
    use crate::stats::nested_levels::label_path;
    use std::collections::{HashMap, HashSet};
    let Some(levels) = model.nested_levels() else {
        return Vec::new();
    };
    if !check_level_labels(model, population).is_empty() {
        return Vec::new();
    }
    let count = |n: usize, one: &str, many: &str| {
        if n == 1 {
            format!("1 {one}")
        } else {
            format!("{n} {many}")
        }
    };
    let mut diags = Vec::new();
    for (l, level) in levels.levels.iter().enumerate() {
        // A group's key is its label path, the parent's the path one level shorter
        // (the subject itself at level 0).
        let mut children: HashMap<(usize, Vec<u64>), HashSet<Vec<u64>>> = HashMap::new();
        for (s, subj) in population.subjects.iter().enumerate() {
            for j in 0..subj.obs_times.len() {
                if let Some(path) = label_path(levels, subj.obs_cov(j)) {
                    children
                        .entry((s, path[..l].to_vec()))
                        .or_default()
                        .insert(path[..=l].to_vec());
                }
            }
        }
        let mut per_parent: Vec<usize> = children.values().map(HashSet::len).collect();
        if per_parent.is_empty() {
            continue;
        }
        per_parent.sort_unstable();
        let n_parents = per_parent.len();
        let n_groups: usize = per_parent.iter().sum();
        let median = if n_parents % 2 == 1 {
            per_parent[n_parents / 2] as f64
        } else {
            (per_parent[n_parents / 2 - 1] + per_parent[n_parents / 2]) as f64 / 2.0
        };
        let singles = per_parent.iter().filter(|&&n| n == 1).count();

        let (parent_one, parent_many) = if l == 0 {
            ("subject".to_string(), "subjects".to_string())
        } else {
            let p = &levels.levels[l - 1].name;
            (format!("`{p}` group"), format!("`{p}` groups"))
        };
        let single = if singles == 0 {
            format!("no {parent_one} holds a single `{}` group", level.name)
        } else if singles == n_parents {
            format!("every {parent_one} holds a single `{}` group", level.name)
        } else {
            let verb = if singles == 1 { "holds" } else { "hold" };
            format!("{singles} of {n_parents} {parent_many} {verb} a single `{}` group", level.name)
        };
        let kappas: Vec<&str> = (0..model.n_kappa)
            .filter(|&k| levels.kappa_level[k] == l)
            .map(|k| model.kappa_names[k].as_str())
            .collect();
        let kappa = if kappas.is_empty() {
            format!("no kappa at `{}`", level.name)
        } else {
            format!(
                "{} at `{}` ({})",
                count(kappas.len(), "kappa", "kappas"),
                level.name,
                kappas.join(", ")
            )
        };
        diags.push(
            Diagnostic::info(
                "W_LEVEL_SUMMARY",
                format!(
                    "level `{}`: {} in {} (per {parent_one}: min {}, median {median}, max {}); \
                     {single}; {kappa}. Counted on the observation records.",
                    level.name,
                    count(n_groups, "group", "groups"),
                    count(n_parents, &parent_one, &parent_many),
                    per_parent[0],
                    per_parent[n_parents - 1],
                ),
            )
            .with_block("parameters"),
        );
    }
    diags
}

/// `E_IOV_MISSING_OCC` for the template population `run_model_simulate` builds from
/// the `[simulation]` block (#2005), checked before anything is simulated.
///
/// The gate is the dataset check's, but the advice cannot be: `[simulation]` has no
/// dataset and no occasion field, so every template subject is unlabelled and no
/// `iov_column` can change that. Nor can `iov_occasion = dose`: every template
/// subject gets the block's one dose, so it derives a single occasion, which `fit()`
/// then refuses as unidentifiable. Only `iov_occasion = time(...)` with a breakpoint
/// inside the `times` grid labels a simulated population, so it is the one remedy
/// named. An `iov_column` the model already sets is called out as having no effect
/// rather than asked for.
pub(crate) fn check_simulation_iov_occasions(
    model: &CompiledModel, template: &Population, iov_rule: &IovOccasionRule,
    iov_column: Option<&str>,
) -> Option<Diagnostic> {
    if !iov_occasions_missing(model, template, iov_rule) {
        return None;
    }
    let mut message = String::from(
        "Model declares kappa (IOV) parameters, but a population simulated from the \
         [simulation] block has no dataset to read occasion labels from, so every record \
         is unlabelled. Set `iov_occasion = time(...)` in [fit_options], with a breakpoint \
         between the first and last of the [simulation] `times`, to derive the occasions in \
         the model, so that per-occasion kappas can be estimated. `iov_occasion = dose` \
         cannot label it: each simulated subject receives a single dose, so that rule \
         derives one occasion.",
    );
    if let Some(col) = iov_column {
        message.push_str(&format!(
            " The model's `iov_column = {col}` names a dataset column, so it has no effect \
             on a simulated population."
        ));
    }
    Some(Diagnostic::error("E_IOV_MISSING_OCC", message).with_block("fit_options"))
}

/// The most distinct occasion labels any one subject carries over its observations and
/// doses: the count `fit()`'s single-occasion refusal reads after a derived
/// `iov_occasion` rule has labelled the population, and the `--simulate` pre-check
/// ([`check_simulation_iov_single_occasion`]) reads on the template (#2052).
///
/// Not `iov_occasion_groups`, which also counts an occasion only pk-only rows (#1876)
/// or reset rows (#1153) carry: a derived rule is monotone in time, so such a row lies
/// before or after all observations and doses, and its κ is at most weakly informed.
/// Counting it would let the unidentifiable case through, so this errs conservative.
pub(crate) fn max_obs_dose_occasions(population: &Population) -> usize {
    let distinct_occ = |s: &Subject| -> usize {
        let mut occs: Vec<u32> = s.occasions.clone();
        occs.extend_from_slice(&s.dose_occasions);
        occs.sort_unstable();
        occs.dedup();
        occs.len()
    };
    population.subjects.iter().map(distinct_occ).max().unwrap_or(0)
}

/// `fit()`'s single-occasion refusal (`E_IOV_SINGLE_OCCASION`), checked on the template
/// population `run_model_simulate` builds from the `[simulation]` block before anything
/// is simulated (#2052). `fit()` refuses a derived `iov_occasion` rule that leaves every
/// subject with at most one occasion, but only after the simulation and with advice
/// written for a dataset. The template carries the `times` grid and the block's one
/// dose, so the occasions derived on it are the ones `fit()` would count; the message
/// names only `iov_occasion = time(...)` with a breakpoint inside `times`.
///
/// The gate is `fit()`'s: kappa declared and a derived rule active. A model with nested
/// levels is left to `fit()` (records labelled from the level columns).
pub(crate) fn check_simulation_iov_single_occasion(
    model: &CompiledModel, template: &Population, iov_rule: &IovOccasionRule,
) -> Option<Diagnostic> {
    if model.n_kappa == 0 || *iov_rule == IovOccasionRule::Column || model.has_nested_levels() {
        return None;
    }
    let mut derived = template.clone();
    apply_iov_occasion_rule(&mut derived, iov_rule, false, &mut Vec::new());
    if max_obs_dose_occasions(&derived) > 1 {
        return None;
    }
    let why = match iov_rule {
        IovOccasionRule::PerDose => {
            "`iov_occasion = dose` derives one occasion here: each simulated subject receives \
             the [simulation] block's single dose."
        }
        _ => {
            "No `time(...)` breakpoint lies after the simulated dose at time 0 and at or \
             before the last of the [simulation] `times`, so every record falls in one window."
        }
    };
    Some(iov_single_occasion(format!(
        "The `iov_occasion` rule derives only a single occasion for every subject simulated \
         from the [simulation] block, so the per-occasion kappa (IOV) cannot be separated \
         from between-subject variability (it is unidentifiable). {why} Set \
         `iov_occasion = time(...)` in [fit_options], with a breakpoint between the first \
         and last of the [simulation] `times`, to derive more than one occasion."
    )))
}

/// `population` with the occasion labels a model-side `iov_occasion` rule derives, as
/// `fit()` derives them on its own copy (`fitted_population`). The one derivation for every
/// entry point that is handed the rule rather than fitting: simulation (#1955) and post-hoc
/// NPDE (#1980). Borrowed unchanged for `None`, a `Column` rule, or a model with no κ, which
/// reads no labels.
///
/// `had_column = false` and a throwaway sink: the override warning is about a fit's
/// `[fit_options]`, which these entry points either do not have or have already fitted under.
pub(crate) fn with_derived_occasions<'a>(
    model: &CompiledModel, population: &'a Population, rule: Option<&IovOccasionRule>,
) -> std::borrow::Cow<'a, Population> {
    // A nested model's groups are its level cells (#1082 PR4), which no rule regroups:
    // `fit()` refuses a derived rule on one, and `simulate_with_options_diag` too.
    if model.has_nested_levels() {
        return crate::stats::nested_levels::with_level_cells(model, population);
    }
    match rule {
        Some(rule) if model.n_kappa > 0 && *rule != IovOccasionRule::Column => {
            let mut derived = population.clone();
            apply_iov_occasion_rule(&mut derived, rule, false, &mut Vec::new());
            std::borrow::Cow::Owned(derived)
        }
        _ => std::borrow::Cow::Borrowed(population),
    }
}

/// `W_IOV_NO_OCCASIONS` when an IOV model is about to draw κ for a subject that carries
/// no occasion label once [`with_derived_occasions`] has run (#1955, #1980). The κ draw
/// is one per occasion group, so such a subject gets none and every record runs at
/// κ = 0. That is deliberate for a population with no occasions (NONMEM `$SIM` reads
/// `OCC = 0` as `KAPPA = 0`, #723), so it is a warning.
///
/// Silent when `has_omega_iov` is false (the κ = 0 fallback on an absent Ω_IOV draws no
/// κ for any subject). That one gate also covers a model with no κ: every caller refuses
/// an Ω_IOV handed to one (`check_param_shape`).
///
/// A subject with no record [`crate::stats::likelihood::iov_occasion_groups`] reads (only
/// non-Gaussian `obs_records`: counts, discrete states, events) is not counted: those rows
/// never carry an occasion label, and κ cannot reach them (the parser refuses κ in every
/// endpoint predictor, through `[individual_parameters]` too), so the warning's "label the
/// occasions" would be wrong for them (an undosed placebo arm with counts).
///
/// `effect` completes "so …" with what ran at κ = 0 and `remedy` is the closing
/// sentence: only the caller knows where its rule comes from and whether its population
/// has a data column to label.
pub(crate) fn no_occasion_warning(
    has_omega_iov: bool, population: &Population, effect: &str, remedy: &str,
) -> Option<String> {
    if !has_omega_iov {
        return None;
    }
    let n_unlabelled = population
        .subjects
        .iter()
        .filter(|s| {
            crate::stats::stacked_layout::group_count(s) == 0
                && crate::stats::likelihood::has_iov_group_record(s)
        })
        .count();
    (n_unlabelled > 0).then(|| {
        format!(
            "W_IOV_NO_OCCASIONS: the model declares kappa (IOV) parameters, but {n_unlabelled} \
             of {} subject(s) carry no occasion labels, so {effect} at kappa = 0, with no \
             inter-occasion variability. {remedy}",
            population.subjects.len()
        )
    })
}

/// `W_FREM_DRAWN_ETA` when a FREM model is simulated with η drawn from Ω for some
/// subjects (#2245). A FREM model carries its covariates only through the extended Ω, so
/// an unconditional draw `η = L·z` gives every subject a fresh covariate η and its PK
/// follows that draw instead of the covariate value in its own data rows.
///
/// `drawn` holds the subjects whose η was drawn (every subject on `simulate()`, those
/// without a supplied η on the adaptive path). Silent when empty and on a non-FREM
/// model. The `FREMTYPE` sentence is gated on a drawn subject carrying a `FREMTYPE > 0`
/// row. `remedy` is the closing sentence because the sound routes differ by entry point
/// (`SimulateOptions::match_method` only on `simulate_with_options`, supplied η only on
/// the adaptive path).
pub(crate) fn frem_drawn_eta_warning<'a>(
    model: &CompiledModel, n_subjects: usize, drawn: impl IntoIterator<Item = &'a Subject>,
    remedy: &str,
) -> Option<String> {
    model.frem_config.as_ref()?;
    let (mut n_drawn, mut any_frem_row) = (0usize, false);
    for s in drawn {
        n_drawn += 1;
        any_frem_row |= s.fremtype.iter().any(|&t| t > 0);
    }
    if n_drawn == 0 {
        return None;
    }
    let rows = if any_frem_row {
        " Their FREMTYPE rows report the drawn covariate values, not the ones in the data."
    } else {
        ""
    };
    Some(format!(
        "W_FREM_DRAWN_ETA: {n_drawn} of {n_subjects} subject(s) of this FREM model were \
         simulated with an eta drawn from Omega, covariate etas included. A FREM model links \
         its covariates to the PK only through the correlations in Omega, so the PK of each of \
         these subjects follows its drawn covariate etas, not its own covariate values.{rows} \
         {remedy}"
    ))
}

/// Built-in absorption input-rate models (e.g. `transit()`) are integrated
/// through the standard ODE prediction paths. Two combinations are not yet
/// supported and are rejected here — loudly — rather than silently mis-modeled:
///   - a steady-state dose (`SS=1`) into an input-rate compartment: periodic
///     steady state with an unfinished `R_in` tail needs dedicated treatment
///     (a later phase of `plans/absorption-models.md`);
///   - an input-rate model combined with a `[diffusion]` block (the SDE/EKF
///     path), whose Kalman propagation does not carry the `R_in` forcing.
pub(crate) fn check_absorption_dosing(
    model: &CompiledModel, population: &Population,
) -> Vec<Diagnostic> {
    let Some(ode) = &model.ode_spec else {
        return Vec::new();
    };
    if ode.input_rate.is_empty() {
        return Vec::new();
    }
    let mut diags = Vec::new();

    // input-rate + [diffusion]/EKF (model-level): the EKF propagator does not
    // apply the R_in forcing, so the absorption term would be silently dropped.
    if !ode.diffusion_var.is_empty() {
        diags.push(
            Diagnostic::error(
                "E_ABSORPTION_DIFFUSION",
                "A built-in absorption input-rate model (e.g. transit() or igd()) cannot yet \
                 be combined with a [diffusion] block (the SDE/EKF path): the EKF \
                 propagation does not carry the input-rate forcing. Remove the \
                 [diffusion] block or the absorption term.",
            )
            .with_block("odes"),
        );
    }

    // SS=1 dose into a built-in absorption input-rate compartment (#719, gap 1).
    // Supported for the smooth-density kernels (transit / igd / weibull / first_order):
    // the dose is equilibrated *through* the kernel (a pulse-train trough) and its infinite
    // periodic train is superposed as `R_in` on the forward walk, so predictions match an
    // explicit run-in exactly (`ode::predictions::equilibrate_ss_state` +
    // `add_prepared_input_rate_forcing`), with or without a lag (compartment
    // `lagtime`/`ALAG` or per-route `lag=`, #2786).
    //
    // An SS dose into a compartment fed by a single `zero_order()` window is supported too
    // (#2786): lowered to a duration-modeled SS infusion (`dosing::lower_zero_order_ss`).
    // Rejected here rather than mis-served:
    //   * `zero_order()` mixed with another absorption function on the same compartment
    //     (the periodic window train and density sum would both need seeding);
    //   * `zero_order()` with a per-route `lag=` on a compartment that also declares its
    //     own `ALAG{c}`/`lagtime` (the lags add; the infusion carries one).
    use std::collections::BTreeSet;
    let cmts: BTreeSet<usize> = ode.input_rate.iter().map(|f| f.cmt + 1).collect();
    let zero_order_cmts: BTreeSet<usize> = ode
        .input_rate
        .iter()
        .filter(|f| f.kind == crate::pk::absorption::InputRateKind::ZeroOrder)
        .map(|f| f.cmt + 1)
        .collect();
    // `cmt_1based()` throughout so a `CMT=0` dose (the default dose compartment == compartment 1)
    // is scoped like `CMT=1` against these 1-based `f.cmt + 1` sets (#899, #913 review).
    let lowerable = |c: usize| ode.dose_attr_map.zero_order_slot(c).is_some();
    let route_lagged_zero_order = |c: usize| {
        ode.input_rate.iter().any(|f| {
            f.cmt + 1 == c
                && f.kind == crate::pk::absorption::InputRateKind::ZeroOrder
                && f.lag_slot.is_some()
        })
    };
    let ss_zero_order_mixed = population.subjects.iter().any(|s| {
        s.doses.iter().any(|d| {
            d.ss && d.ii > 0.0
                && zero_order_cmts.contains(&d.cmt_1based())
                && !lowerable(d.cmt_1based())
        })
    });
    let ss_zero_order_two_lags = population.subjects.iter().any(|s| {
        s.doses.iter().any(|d| {
            d.ss && d.ii > 0.0
                && lowerable(d.cmt_1based())
                && route_lagged_zero_order(d.cmt_1based())
                && ode.dose_attr_map.lowered_route_lag_slot(d.cmt_1based()).is_none()
        })
    });
    if ss_zero_order_mixed {
        diags.push(
            Diagnostic::error(
                "E_ABSORPTION_SS_ZERO_ORDER_MIXED",
                "Steady-state dosing (SS=1) into a compartment fed by a zero_order() window \
                 together with another absorption function (a `mixed` model) is not supported: \
                 the zero-order window train and the density's periodic tail would both have to \
                 be seeded from one dose. A compartment fed by zero_order() alone is supported, \
                 with or without a lag. Use a single absorption function on that compartment, \
                 or expand the run-in with explicit dosing records.",
            )
            .with_block("odes"),
        );
    } else if ss_zero_order_two_lags {
        diags.push(
            Diagnostic::error(
                "E_ABSORPTION_SS_ZERO_ORDER_LAG",
                "Steady-state dosing (SS=1) into a zero_order() compartment that carries both a \
                 per-route `lag=` and a compartment `lagtime`/`ALAG` is not supported: the two \
                 lags add and the steady-state infusion it is served as carries one. Declare the \
                 delay once, either as `zero_order(dur=..., lag=...)` or as `ALAG{c}`.",
            )
            .with_block("odes"),
        );
    }

    // Infusion (RATE>0) into a built-in absorption input-rate compartment (#719 gap 2).
    // Supported for the smooth-density kernels: the dose is a *zero-order source feeding the
    // kernel*, so `R_in` becomes the convolution `(F·amt/T)·[G(tad) − G(tad − T)]`
    // (`R_in_inf`, `PreparedInputRate::rate_infused`) and the plain `+rate` injection is
    // suppressed (`active_infusions` skips the compartment). Rejected here rather than
    // mis-served:
    //   * an infusion into a zero_order() window (window-with-window convolution);
    //   * a steady-state infusion (SS=1 + RATE>0) into an absorption compartment (neither
    //     the SS equilibration nor the infusion convolution handles it yet).
    //
    // Unlike the SS-*bolus* gates above this reject is **`II`-independent** (`d.ss &&
    // d.is_infusion()`, no `d.ii > 0.0`): an SS bolus with `II ≤ 0` legitimately degrades
    // to a single non-SS bolus (`W_STEADY_STATE_II`), but an SS infusion skipping the gate
    // would be silently served as a single non-SS infusion. It also matches the closed-form
    // gate (`check_absorption_closed_form_support`), so both paths error alike.
    //
    // `cmt_raw()` here (not `cmt_1based()`): a `CMT=0` would miss these 1-based
    // `f.cmt + 1` sets, so the accessor choice is load-bearing. It is safe because both
    // checks are `is_infusion()`-gated and an `AMT>0` `CMT=0` infusion is already a hard
    // error from `check_dose_compartments` (`E_DOSE_CMT_NOT_INFUSABLE`); an `AMT=0` one is
    // inert. (Behaviour-preserving: the pre-#912 raw `d.cmt`.)
    let has_ss_infusion = population
        .subjects
        .iter()
        .any(|s| s.doses.iter().any(|d| d.ss && d.is_infusion() && cmts.contains(&d.cmt_raw())));
    let has_infusion_zero_order = population
        .subjects
        .iter()
        .any(|s| s.doses.iter().any(|d| d.is_infusion() && zero_order_cmts.contains(&d.cmt_raw())));
    if has_ss_infusion {
        diags.push(
            Diagnostic::error(
                "E_ABSORPTION_SS_INFUSION",
                "A steady-state infusion (SS=1 with RATE>0) into a built-in absorption \
                 compartment is not yet supported: steady-state dosing and infusion-into-kernel \
                 are each supported alone, but their combination (a periodic zero-order source \
                 feeding the absorption kernel) is not. Use a non-SS infusion, or an SS \
                 bolus.",
            )
            .with_block("odes"),
        );
    } else if has_infusion_zero_order {
        diags.push(
            Diagnostic::error(
                "E_ABSORPTION_RATE_ZERO_ORDER",
                "An infusion (RATE>0) into a zero_order() absorption compartment is not yet \
                 supported: unlike the pointwise density kernels (transit/igd/weibull/\
                 first_order), a zero-order input is itself a spanning window, so infusing it is a \
                 window-with-window convolution. Use a plain bolus into the \
                 zero_order compartment, or a density absorption kernel.",
            )
            .with_block("odes"),
        );
    }

    // Parameter-domain validation (data-level): an out-of-domain or non-finite input-rate
    // parameter (transit `mtt ≤ 0` / `n < 0`, igd `mat`/`cv2 ≤ 0`) would propagate as a NaN
    // through the ODE RHS and surface only as an opaque fit failure. Evaluated at typical
    // values (η = κ = 0) at the snapshot of each dose record into the forcing's
    // compartment (#1235, #1569, #1574), so a covariate or `TIME`-reading expression that
    // pushes a typical parameter out of range at *any* such dose is caught. Reported once (a
    // fatal error halts the fit).
    //
    // Pathway-fraction **value** checks (below): each fraction in (0, 1] and the fractions
    // on a compartment sum to ≈ 1. The **structural** rules (every term on a ≥2-pathway
    // compartment carries a fraction; a *lone* fractioned term is rejected) are enforced
    // earlier in the parser's `build_ode_spec` (#505, #388, #588), also guarding the
    // `simulate()` / `predict()` paths, so the Σ ≈ 1 check runs unconditionally on any
    // dosed compartment that carries a fraction.

    let mut scratch = TypicalSnapshotScratch::default();
    'subjects: for subject in &population.subjects {
        // Dose records only: every forcing — kernel, pathway fraction and route lag — is
        // read at the dose's own record (`ode::predictions::PreparedForcings`, #1569), by
        // every pass that integrates it (#1575), so a value out of domain only at an
        // observation, an EVID=2 row or a reset is never applied, and rejecting it is a
        // false positive. Likewise a forcing is applied only to doses into its own
        // compartment (`d.cmt_idx() == forcing.cmt`, the engine's predicate), so a dose into
        // another compartment never reads it (#1574).
        for snap in
            typical_dose_snapshots(model, subject, &model.default_params.theta, &mut scratch)
        {
            let fed = subject.doses[snap.index].cmt_idx();
            for forcing in ode.input_rate.iter().filter(|f| f.cmt == fed) {
                if let Err(msg) = forcing.validate(snap.values) {
                    diags.push(
                        Diagnostic::error(
                            "E_ABSORPTION_DOMAIN",
                            format!(
                                "Built-in absorption input-rate parameter out of domain at \
                                 typical values (subject {}, {}): {msg}. Constrain the \
                                 parameter so it stays positive (e.g. a log-normal \
                                 `P = TVP * exp(ETA_P)` parameterisation).",
                                subject.id,
                                snap.record_label(),
                            ),
                        )
                        .with_block("odes"),
                    );
                    break 'subjects;
                }
            }

            // Pathway-fraction value checks (#388, η = 0, per dose so a covariate on a
            // fraction is caught too): each fraction in (0, 1], and the fractions on the
            // dosed compartment sum to ≈ 1. Reported once — a single fatal error halts the fit.
            let mut frac_sum: Option<f64> = None;
            for forcing in ode.input_rate.iter().filter(|f| f.cmt == fed) {
                let Some(slot) = forcing.frac_slot else {
                    continue;
                };
                let fr = snap.values.get(slot).copied().unwrap_or(1.0);
                if !(fr > 0.0 && fr <= 1.0) {
                    diags.push(
                        Diagnostic::error(
                            "E_ABSORPTION_FRACTION",
                            format!(
                                "Pathway fraction out of range at typical values (subject {}, \
                                 {}): {fr} is not in (0, 1]. A `FR*fn(...)` multiplier is a \
                                 dose-splitting fraction — constrain it to (0, 1] (e.g. a logit \
                                 `FR = 1/(1+exp(-X))` parameterisation).",
                                subject.id,
                                snap.record_label(),
                            ),
                        )
                        .with_block("odes"),
                    );
                    break 'subjects;
                }
                *frac_sum.get_or_insert(0.0) += fr;
            }
            if let Some(sum) = frac_sum {
                // A lone fractioned term is rejected at parse (`build_ode_spec`), so every
                // compartment reaching `frac_sum` has ≥2 partitioning terms — the Σ ≈ 1
                // check needs no ≥2-pathway gate here (avoids the misleading "sum to <FR>,
                // not 1" a lone term would otherwise trigger; #388 review #1, #588).
                if (sum - 1.0).abs() > 1e-4 {
                    diags.push(
                        Diagnostic::error(
                            "E_ABSORPTION_FRACTION",
                            format!(
                                "Pathway fractions on compartment {} sum to {sum} at typical \
                                 values (subject {}, {}), not 1. Declare fractions that \
                                 partition the dose — e.g. a parameter `FR` and a \
                                 complementary `FR2 = 1 - FR`.",
                                fed + 1,
                                subject.id,
                                snap.record_label(),
                            ),
                        )
                        .with_block("odes"),
                    );
                    break 'subjects;
                }
            }
        }
    }

    diags
}

/// One dose record's typical-value `$PK` snapshot, with the context a diagnostic needs to
/// name *which* dose went bad. Borrows `values` from the caller's
/// [`EventPkParams`](crate::pk::EventPkParams) buffer, so a population sweep costs no
/// per-record allocation.
pub(crate) struct DoseSnapshot<'a> {
    /// The `$PK` values the engine resolves at this dose record — a `PkParams::values`.
    pub values: &'a [f64],
    /// The dose record's TIME as written, which is also the TIME its `$PK` reads (#1969).
    /// Differs from the engine's `DoseEvent::time` in a reset period that restarts TIME.
    pub time: f64,
    /// 0-based index of the dose.
    pub index: usize,
}

impl DoseSnapshot<'_> {
    /// "Which record", for a diagnostic: `dose 2 at TIME=1000`. 1-based, the way a data
    /// file reads.
    pub(crate) fn record_label(&self) -> String {
        format!("dose {} at TIME={}", self.index + 1, self.time)
    }
}

/// Caller-owned scratch for a population sweep of [`typical_dose_snapshots`]: the `$PK`
/// buffer *and* the η = κ = 0 vector, so a population loop allocates once instead of once
/// per subject (#1286 review, finding 8).
///
/// `zero_eta` lives here rather than in the signature on purpose — an `eta` parameter
/// that must be all-zero to make the function's name true is a footgun; this way the
/// "typical" in `typical_dose_snapshots` stays a property of the function.
#[derive(Default)]
pub(crate) struct TypicalSnapshotScratch {
    dose: Vec<crate::types::PkParams>,
    zero_eta: Vec<f64>,
}

/// Materialize the typical-value (η = κ = 0) `$PK` snapshot at each of a subject's **dose
/// records**, through the **engine's own** materializer
/// ([`compute_dose_pk_params_into`](crate::pk::compute_dose_pk_params_into), which shares
/// the full event builder's gate and per-dose body) so a check cannot drift from what the
/// engine resolves.
///
/// **Why dose records only.** The per-event engines read every quantity checked here at
/// the dose record and nowhere else (#1235): lag / `F` / modeled `D{n}`/`R{n}` from
/// `pk_at_dose[k]` and, since #1569, every built-in absorption forcing parameter (kernel,
/// pathway fraction, route lag) via `ode::predictions::PreparedForcings`. Before #1569
/// the smooth kernels were rebuilt per segment, so a value driven out of domain only at an
/// observation or EVID=2 record is never applied and rejecting it would be a false
/// positive. That holds for every pass, the one-snapshot ones included (#1575).
///
/// Going through the engine's builder rather than re-spelling `(pk_param_fn)(θ, 0, cov, t)`
/// carries its per-event/static decision (`pk::subject_needs_per_event_pk`), which fires on
/// a time-varying covariate, an EVID=2-only covariate move, a reset row's snapshot, **or a
/// model that reads the `TIME` built-in**: the last is what a `has_tv_covariates()`
/// paraphrase silently drops (`ALAG1 = TVLAG*exp(TIME)`). A parameter-static subject takes
/// the constant arm, costing one `$PK` evaluation.
///
/// `theta` is the caller's typical-value point (`model.default_params.theta` for the
/// fit-init data checks, `init_params.theta` for the warning pass). `scratch` is
/// caller-owned so a population loop allocates once. The dose-only materializer skips the
/// observation snapshots no check reads: for 1000 subjects × (2 doses + 100 observations)
/// 102,000 `$PK` evaluations against 2,000 (111.7 ms of `check_model_data` against 9.9 ms).
pub(crate) fn typical_dose_snapshots<'a>(
    model: &CompiledModel, subject: &Subject, theta: &[f64],
    scratch: &'a mut TypicalSnapshotScratch,
) -> Vec<DoseSnapshot<'a>> {
    let n_zero = model.n_eta + model.n_kappa;
    if scratch.zero_eta.len() != n_zero {
        scratch.zero_eta.clear();
        scratch.zero_eta.resize(n_zero, 0.0);
    }
    crate::pk::compute_dose_pk_params_into(
        model,
        subject,
        theta,
        &scratch.zero_eta,
        &mut scratch.dose,
    );
    // Downgrade to a shared borrow so the returned snapshots can hold `'a` references
    // into the buffer the call above just filled.
    let dose: &'a [crate::types::PkParams] = &scratch.dose;
    dose.iter()
        .enumerate()
        .map(|(k, p)| DoseSnapshot {
            values: &p.values[..],
            time: subject.dose_param_time(k),
            index: k,
        })
        .collect()
}

/// Every dose attribute the **engine** applies at a dose event (bioavailability `F`, lag
/// `ALAG`/`LAGTIME`, modeled infusion duration `D{n}` / rate `R{n}` from #324's coded
/// `RATE`), per dose compartment, must be finite at typical values at **every dose
/// record** of every subject (#1189, widened by #1235).
///
/// A `NaN` lag makes `dose.time + lag` and every derived break non-finite, so the
/// timeline cannot be ordered. That used to *panic* the objective path and both dense
/// builders (`partial_cmp(..).unwrap()`); it now yields a typed non-finite subject
/// ([`times_have_non_finite`](crate::ode::predictions::times_have_non_finite)) that the
/// estimation guards absorb as a diverged solve. Right for a *mid-fit* excursion, opaque
/// when the model is broken at its start (a covariate relation dividing by a zero `WT`):
/// this is the front door, naming the subject.
///
/// Evaluated at η = κ = 0 at **each dose record's own snapshot** (covariates and `TIME`
/// there) via [`typical_dose_snapshots`]. The original single evaluation at
/// `(subject.covariates, TIME = 0)` missed two measured cases, each giving `[]` from
/// `check_model_data` and all-`NaN` from `predict()` (#1235):
/// * `ALAG1 = TVLAG*exp(WT)` with `WT` benign at dose 1 and large at dose 2 (covariate axis);
/// * `ALAG1 = TVLAG*exp(TIME)` with no covariates and a late dose (time axis:
///   `pk::subject_needs_per_event_pk` fires on the `TIME` built-in alone).
///
/// It is a **separate** check from the
/// [`InputRateForcing::validate`](crate::pk::absorption::InputRateForcing::validate) loop in
/// [`check_absorption_dosing`], which returns early unless the model has a built-in
/// absorption forcing.
///
/// A non-finite modeled `D{n}`/`R{n}` used to be the quiet exception (`resolve_rate`
/// divided and clamped, serving an instantaneous bolus with finite, wrong numbers). Since
/// #1284 [`DoseEvent::resolve_rate`](crate::types::DoseEvent) maps it to a non-finite dose
/// whose `NaN` time reaches the timeline guard (#2151). The value check still lives here,
/// not only in [`check_modeled_dose_rates`] (which validates that the *slot exists*): this
/// is the fit-init front door that names the subject.
///
/// Only compartments the data doses into are examined; with neither `F` nor a lag the
/// `PkParams` defaults (1.0 / 0.0) apply, so this is a no-op, and `D{n}`/`R{n}` is read only
/// for a dose that codes `RATE`. Reported once.
///
/// **No per-compartment de-dup, by design.** The original skipped a repeat compartment, which
/// was harmless with one snapshot per subject but, with a per-dose snapshot, let an *early*
/// finite dose claim the key and skip a later bad one on the commonest shape (repeat dosing
/// into one compartment).
///
/// **What can make one non-finite, measured.** The DSL's arithmetic is domain-guarded (`/`
/// returns `0.0` below `1e-30`; `ln`/`sqrt` floor their argument), but `exp` is not clamped:
/// an exponential covariate model on an unscaled covariate (`ALAG1 = TVLAG*exp(WT)`, `WT`
/// in the hundreds) overflows to `+inf`. A covariate missing at the record is `NaN`, which
/// passes through arithmetic, `^` and `exp`, and `^` is a bare `powf`, so `(WT/70)^0.75`
/// with `WT < 0` is `NaN`. The message names all three.
pub(crate) fn check_dose_attr_finiteness(
    model: &CompiledModel, population: &Population,
) -> Vec<Diagnostic> {
    use crate::types::{DoseAttr, RateMode};
    // NOT gated on `DoseAttrMap::is_empty()`: that reports only whether a
    // *compartment-indexed* attribute (`F1`/`ALAG2`/…) is declared, and the common
    // model spells a bare `lagtime` / `F`, which resolves through `PK_IDX_LAGTIME` /
    // `PK_IDX_F` with an empty indexed map. Gating there would skip exactly the
    // everyday case this exists for.
    let map = model.active_dose_attr_map();
    // What a non-finite value *does* — the same for every attribute. A lag / `F` puts it
    // in `dose.time + lag` directly; a modeled duration / rate reaches the same place
    // through `DoseEvent::resolve_rate`, which returns a dose with a `NaN` time (#1284).
    const TIMELINE: &str = "The engine applies this at the dose event, so a non-finite \
         value makes the subject's whole integration timeline non-finite and every \
         prediction NaN: the subject is repelled as a diverged solve.";
    // One scratch for the population: `typical_dose_snapshots` resizes and refills it per
    // subject, reusing the allocation.
    let mut scratch = TypicalSnapshotScratch::default();
    for subject in &population.subjects {
        // A **cost** gate, not a correctness one — `typical_dose_snapshots` already yields
        // nothing for a doseless subject, so removing this changes no verdict. It earns
        // its place by skipping the snapshot build entirely: that build is the engine's
        // own materializer, which resolves `$PK` at every *observation* too, and a
        // TTE-only subject can carry hundreds of them and not one dose.
        if subject.doses.is_empty() {
            continue;
        }
        // Dose snapshots only: the engine reads a lag / `F` / modeled `D`/`R` at
        // `pk_at_dose[k]` only, so an observation snapshot driving one non-finite is a
        // value the engine never applies — a false positive.
        for snap in
            typical_dose_snapshots(model, subject, &model.default_params.theta, &mut scratch)
        {
            let dose = &subject.doses[snap.index];
            let cmt = dose.cmt_1based();
            // The modeled infusion parameter, when this dose codes `RATE` (#324). Read
            // exactly as `resolve_rate` reads it: `indexed_slot` with the **raw** `CMT`
            // (it maps `0` → `1` itself) and `.get(slot).unwrap_or(0.0)` for a slot past
            // the end. An *absent* slot is `check_modeled_dose_rates`'s error
            // (`E_MODELED_{DURATION,RATE}_NO_PARAM`), not this one's, so it is skipped
            // here rather than reported twice.
            let modeled = match dose.rate_mode {
                RateMode::Fixed => None,
                RateMode::ModeledDuration => {
                    Some((DoseAttr::Duration, "modeled infusion duration (`D`)"))
                }
                RateMode::ModeledRate => Some((DoseAttr::Rate, "modeled infusion rate (`R`)")),
            }
            .and_then(|(attr, what)| {
                let slot = map.indexed_slot(attr, dose.cmt_raw())?;
                Some((what, snap.values.get(slot).copied().unwrap_or(0.0)))
            });
            for (what, value) in [
                Some(("lag time (`lagtime` / `ALAG`)", map.lagtime(cmt, snap.values))),
                Some(("bioavailability (`F`)", map.f_bio(cmt, snap.values))),
                modeled,
            ]
            .into_iter()
            .flatten()
            {
                if !value.is_finite() {
                    return vec![Diagnostic::error(
                        "E_DOSE_ATTR_NONFINITE",
                        format!(
                            "Dose {what} for compartment {cmt} is {value} at typical values \
                             (subject {}, {}). {TIMELINE} The usual cause is a covariate \
                             relationship that is undefined for this subject: a covariate \
                             missing at that record (a missing value is NaN, and NaN passes \
                             through arithmetic, `^` and `exp`), a fractional power of a \
                             negative value (`(WT/70)^0.75` with a negative `WT`), or an \
                             overflowing `exp(...)` — an exponential covariate model on an \
                             unscaled covariate, since `exp` has no domain guard (`/` by ~0 \
                             returns 0, and `ln`/`sqrt` floor their argument). Check this \
                             subject's covariate values at that record, and any `TIME` the \
                             expression reads.",
                            subject.id,
                            snap.record_label(),
                        ),
                    )
                    .with_block("individual_parameters")];
                }
            }
        }
    }
    Vec::new()
}

/// The first dose record whose applied lag is negative at typical values (η = κ = 0), at
/// `theta`. One predicate behind two severities: `E_NEGATIVE_LAGTIME` on `fit()` and
/// `ferx check` ([`check_negative_lagtime`]), `W_NEGATIVE_LAGTIME` on `predict()` /
/// `simulate()` ([`negative_lagtime_warning`]), which run no data errors.
///
/// Two lags reach a dose: the compartment lag (`lagtime` / `ALAG{n}`, via the dose-attribute
/// map) and, on an `[odes]` model, the per-route `fn(..., lag=L)` of each forcing feeding the
/// dose's compartment. Read per dose record from that record's snapshot (#1235, #1569).
/// `-0.0` is not negative; a `NaN` is `E_DOSE_ATTR_NONFINITE`'s (or, for a route lag,
/// `E_ABSORPTION_DOMAIN`'s).
struct NegativeLag {
    subject: String,
    record: String,
    what: String,
    cmt: usize,
    value: f64,
}

fn first_negative_lag(
    model: &CompiledModel, population: &Population, theta: &[f64],
) -> Option<NegativeLag> {
    let map = model.active_dose_attr_map();
    let route_lagged: Vec<&crate::pk::absorption::InputRateForcing> = model
        .ode_spec
        .as_ref()
        .map(|ode| ode.input_rate.iter().filter(|f| f.lag_slot.is_some()).collect())
        .unwrap_or_default();
    // Cost gate: a model with neither lag kind reads the `PkParams` default `0.0`, so no
    // snapshot is built for it.
    if !model.has_lagtime() && route_lagged.is_empty() {
        return None;
    }
    let mut scratch = TypicalSnapshotScratch::default();
    for subject in &population.subjects {
        for snap in typical_dose_snapshots(model, subject, theta, &mut scratch) {
            let cmt = subject.doses[snap.index].cmt_1based();
            let cmt_lag = map.lagtime(cmt, snap.values);
            let found = if cmt_lag < 0.0 {
                Some(("lag time (`lagtime` / `ALAG`)".to_string(), cmt_lag))
            } else {
                route_lagged
                    .iter()
                    .filter(|f| f.cmt + 1 == cmt)
                    .map(|f| (f, f.route_lag(snap.values)))
                    .find(|(_, lag)| *lag < 0.0)
                    .map(|(f, lag)| {
                        (format!("per-route absorption lag (a `{:?}` route)", f.kind), lag)
                    })
            };
            if let Some((what, value)) = found {
                return Some(NegativeLag {
                    subject: subject.id.clone(),
                    record: snap.record_label(),
                    what,
                    cmt,
                    value,
                });
            }
        }
    }
    None
}

/// A dose lag must not be negative at the initial estimates (#1189). NONMEM refuses the
/// run (`PK PARAMETER FOR ABSORPTION LAG IS NEGATIVE`, `PROGRAM TERMINATED BY OBJ`), and
/// `fit()` / `ferx check` refuse it the same way rather than starting the dose's input
/// before its record time. Evaluated at `theta` — the fit's own initial estimates, which a
/// caller may have replaced — per subject and per dose record ([`first_negative_lag`]).
/// Reported once: a single fatal error already halts the fit.
///
/// Typical values only, like every fit-init dose-attribute check: a lag driven negative
/// mid-fit by an η or θ excursion is still integrated from the earlier onset, identically
/// on every engine (pinned by `negative_route_lag_engines_agree_from_earlier_onset`).
pub(crate) fn check_negative_lagtime(
    model: &CompiledModel, population: &Population, theta: &[f64],
) -> Vec<Diagnostic> {
    let Some(neg) = first_negative_lag(model, population, theta) else {
        return Vec::new();
    };
    vec![Diagnostic::error(
        "E_NEGATIVE_LAGTIME",
        format!(
            "Dose {} for compartment {} is {:.4} (< 0) at the initial typical-value point \
             (subject {}, {}). A negative lag would start the dose's input before its \
             record time; NONMEM rejects it (PK PARAMETER FOR ABSORPTION LAG IS \
             NEGATIVE) and so does ferx. Use a positive-link parameterisation \
             (e.g. `ALAG1 = TVLAG * exp(ETA_LAG)`) or a lower bound of 0 on the lag's theta.",
            neg.what, neg.cmt, neg.value, neg.subject, neg.record,
        ),
    )
    .with_block("individual_parameters")]
}

/// The `predict()` / `simulate()` counterpart of [`check_negative_lagtime`]: those entry
/// points run no data errors, so a negative lag is served — the dose's input starts at the
/// earlier onset — and reported as `W_NEGATIVE_LAGTIME` instead.
pub(crate) fn negative_lagtime_warning(
    model: &CompiledModel, population: &Population, theta: &[f64],
) -> Option<Diagnostic> {
    let neg = first_negative_lag(model, population, theta)?;
    Some(Diagnostic::warning(
        "W_NEGATIVE_LAGTIME",
        format!(
            "Dose {} for compartment {} is {:.4} (< 0) at the typical-value point \
             (subject {}, {}). It is applied as written, so the dose's input starts before \
             its record time. fit() and `ferx check` reject this as E_NEGATIVE_LAGTIME, as \
             NONMEM does.",
            neg.what, neg.cmt, neg.value, neg.subject, neg.record,
        ),
    ))
}

/// The short parenthetical naming *why* a closed-form absorption model has no ODE twin, for the
/// twin-less rejection messages below.
///
/// Two shapes reach those messages. The desugar can decline by name before reconstructing a
/// source (a user `[odes]` / `[scaling]` / `[initial_conditions]` block, a reserved-slot shadow
/// or collision, a dose-attribute parameter in a disposition role) — "an unrecognised closed
/// form" describes that. Or the twin *was* reconstructed and its own parse rejected it (#1008),
/// which the model records as a `W_ABSORPTION_TWIN_DECLINED` parse warning. Both land on
/// `absorption_ode_equivalent.is_none()`, so without this the second case is told it is an
/// unrecognised form and pointed at a rewrite it does not need.
fn twin_less_cause(model: &CompiledModel) -> &'static str {
    if crate::types::absorption_twin_decline_reason(model).is_some() {
        "(its twin was built and declined, #1008)"
    } else {
        "(an unrecognised closed form)"
    }
}

/// The clause appended to a twin-less rejection when the twin was declined at parse time
/// (#1008), quoting the twin parser's own reason; empty otherwise. Pairs with
/// [`twin_less_cause`], which names the cause — this one carries only the reason, so the two
/// do not repeat each other.
///
/// This is the only place the reason reaches a user on the reject path. `fit()` copies
/// `model.parse_warnings` into the result at `api::fit`, but every call site of
/// [`check_absorption_closed_form_support`] / [`check_absorption_flip_flop_no_twin`] returns
/// `Err` (or panics, on `predict`/`simulate`) *before* that — so the warning that names the
/// colliding parameter is otherwise visible only through `ferx check`.
fn twin_decline_clause(model: &CompiledModel) -> String {
    match crate::types::absorption_twin_decline_reason(model) {
        Some(reason) => format!(
            " Note: this model is not outside the rewrite's scope — its twin was built and then \
             rejected by its own parse: {reason} Fixing that restores the twin and this feature, \
             and is usually easier than the rewrite suggested above."
        ),
        None => String::new(),
    }
}

/// The code an absorption closed-form refusal carries: `E_IG_*` for an inverse-Gaussian
/// model, `E_TRANSIT_*` otherwise.
fn absorption_family_code(
    model: &CompiledModel, ig: &'static str, transit: &'static str,
) -> &'static str {
    if matches!(model.pk_model, PkModel::OneCptIg | PkModel::TwoCptIg) {
        ig
    } else {
        transit
    }
}

/// [`check_absorption_closed_form_support`] as the diagnostic `ferx check` reports
/// (`E_TRANSIT_UNSUPPORTED` / `E_IG_UNSUPPORTED`). The one place that code is assigned:
/// `ferx check` and every predict / simulate entry point read it from here, so the
/// entry point's `Err` carries the same code (#1746).
pub(crate) fn check_absorption_closed_form_support_diags(
    model: &CompiledModel, population: &Population,
) -> Vec<Diagnostic> {
    check_absorption_closed_form_support(model, population)
        .map(|e| {
            let code = absorption_family_code(model, "E_IG_UNSUPPORTED", "E_TRANSIT_UNSUPPORTED");
            vec![Diagnostic::error(code, e)]
        })
        .unwrap_or_default()
}

/// [`check_absorption_flip_flop_no_twin`] as the diagnostic `ferx check` reports
/// (`E_IG_FLIP_FLOP`); see
/// [`check_absorption_closed_form_support_diags`].
pub(crate) fn check_absorption_flip_flop_no_twin_diags(
    model: &CompiledModel, population: &Population, theta: &[f64],
) -> Vec<Diagnostic> {
    check_absorption_flip_flop_no_twin(model, population, theta)
        .map(|e| {
            let code = "E_IG_FLIP_FLOP"; // the one family with a flip-flop regime (#3258)
            vec![Diagnostic::error(code, e)]
        })
        .unwrap_or_default()
}

/// Features the analytic closed-form absorption models (transit `one_cpt_transit` /
/// `two_cpt_transit`, #386; inverse-Gaussian `one_cpt_ig` / `two_cpt_ig`, #790) do not
/// support: the exponential-tilting closed form is a constant-parameter depot-bolus
/// superposition, so steady-state doses, infusions, system resets and non-depot (`CMT≠1`)
/// doses are rejected up front (they would mis-predict or hit an `unreachable!`).
/// Time-varying covariates, a `TIME`-dependent parameter and IOV (`n_kappa > 0`, #719) are
/// instead rerouted to the plain form's ODE twin via [`CompiledModel::effective_for`] (which
/// integrates the cross-occasion carryover, #104/#663); only a form outside that twin's scope
/// rejects them. `fit()` and every predict / simulate entry point surface this as an `Err`
/// (#898). Returns the first offending feature's message, or `None`.
pub(crate) fn check_absorption_closed_form_support(
    model: &CompiledModel, population: &Population,
) -> Option<String> {
    if !matches!(
        model.pk_model,
        PkModel::OneCptTransit | PkModel::TwoCptTransit | PkModel::OneCptIg | PkModel::TwoCptIg
    ) {
        return None;
    }
    let name = model.pk_model.canonical_name();
    // Why this model has no twin, and (for a #1008 decline) the twin parser's own reason. Every
    // message below is reached under `absorption_ode_equivalent.is_none()`, which covers both
    // "the desugar declined by name" and "the twin was built and rejected" — see
    // `twin_decline_clause`.
    let no_twin_cause = twin_less_cause(model);
    let decline = twin_decline_clause(model);
    // IOV (n_kappa > 0): the closed-form superposition cannot express cross-occasion dose
    // carryover (#104) — a dose whose drug persists into a later occasion must decay with that
    // occasion's disposition. The plain form carries an `absorption_ode_equivalent` (the
    // `transit()`/`igd()` forcing twin) that `effective_for` routes IOV subjects to (it
    // integrates the carryover exactly, #663), so it is NOT rejected. Only a twin-less form is
    // rejected here rather than mis-fit — either one the desugar declines by name (a user
    // `[odes]`/`[scaling]`/`[initial_conditions]` block, a role shadowing a reserved F/lagtime
    // slot) or one whose twin was built and rejected by its own parse (#1008); the cause set is
    // open-ended, which is why `no_twin_cause`/`decline` name it instead of the message text.
    if model.n_kappa > 0 && model.absorption_ode_equivalent.is_none() {
        return Some(format!(
            "{name} does not support IOV (n_kappa > 0) in this form: the analytic absorption \
             closed form assumes constant disposition over each absorption window, and this \
             model has no ODE twin {no_twin_cause} to reroute to. Write the model as an ODE \
             transit()/igd() forcing in [odes] directly.{decline}"
        ));
    }
    // A `TIME`-built-in structural parameter makes the disposition switch mid-profile — the
    // closed form assumes constant parameters over each absorption window, so it cannot serve
    // it. The plain form carries an `absorption_ode_equivalent` (built at parse time), which
    // the runtime dispatch routes such subjects to, so it is NOT rejected. Only a twin-less form
    // is rejected here rather than mis-predict — outside the desugar's scope (a custom
    // `[scaling]`, a reserved-slot shadow), or declined because its twin failed to parse (#1008).
    if crate::parser::model_parser::compiled_model_uses_time_builtin(model)
        && model.absorption_ode_equivalent.is_none()
    {
        return Some(format!(
            "{name} does not support a TIME-dependent structural parameter in this form: \
             the analytic absorption closed form assumes constant parameters over each \
             absorption window, and this model has no ODE twin {no_twin_cause} to reroute to. \
             Write the model as an ODE transit()/igd() forcing in [odes] directly.{decline}"
        ));
    }
    for subject in &population.subjects {
        // Time-varying covariates make the disposition switch mid-absorption, which the
        // closed form cannot serve. The plain form's `absorption_ode_equivalent` handles it
        // (the runtime dispatch routes TV-cov subjects there), so reject only the forms that
        // carry no equivalent — out of the desugar's scope, or declined at parse time (#1008).
        if subject.has_tv_covariates() && model.absorption_ode_equivalent.is_none() {
            return Some(format!(
                "{name} does not support within-subject time-varying covariates \
                 (subject {}): the analytic absorption closed form assumes constant parameters \
                 over each absorption window, and this model has no ODE twin {no_twin_cause} to \
                 reroute to. Use an ODE absorption model.{decline}",
                subject.id
            ));
        }
        if subject.has_resets() {
            return Some(format!(
                "{name} does not support system resets (EVID=3/4) (subject {}): resets zero \
                 compartment amounts mid-profile, which the absorption superposition closed form \
                 cannot express (it silently ignores the reset while the sensitivity path washes \
                 out pre-reset doses, so fit() and predict() would disagree). Use an ODE \
                 absorption model.",
                subject.id
            ));
        }
        for dose in &subject.doses {
            if dose.cmt_1based() != 1 {
                // The closed form folds *every* dose through the absorption chain into central ignoring
                // `dose.cmt` (the `sens/provider.rs` superposition loop), while the ODE twin honours the
                // compartment (a `CMT>1` dose falls to the direct-bolus branch, bypassing the transit/IG
                // absorption). A subject on the closed form and one rerouted to the twin (TV-cov / `TIME` /
                // IOV `n_kappa > 0`, #719) would disagree, so only dosing the depot is supported and
                // anything else is rejected up front. `CMT=0` is NONMEM's default dose compartment
                // (compartment 1, the depot) and is accepted (`saturating_sub(1)` on both, #899); only
                // `CMT>=2` is a non-depot target. `cmt_1based()` maps `CMT=0 -> 1`.
                return Some(format!(
                    "{name} does not support dosing into a non-depot compartment (subject \
                     {}, CMT={}): the analytic absorption closed form routes every dose through \
                     the absorption process into central regardless of compartment, so a CMT≠1 \
                     dose would be silently mistreated — and its ODE twin would instead bolus it \
                     into a disposition compartment, so the two paths would disagree. Dose the \
                     depot (CMT=1), or use an ODE absorption model for direct central/peripheral \
                     dosing.",
                    subject.id,
                    dose.cmt_raw()
                ));
            }
            if dose.ss && dose.is_infusion() {
                // A steady-state *infusion* into a closed-form absorption model has no route:
                // the twin serves SS (bolus) and infusion each alone, but not their combination
                // (a periodic zero-order source feeding the kernel), so reject rather than reroute
                // into a case the twin mis-handles (same scope as the ODE-path
                // `E_ABSORPTION_SS_INFUSION`).
                return Some(format!(
                    "{name} does not support a steady-state infusion (SS=1 with RATE>0) into an \
                     absorption compartment (subject {}): steady-state dosing and infusion are \
                     each supported alone (rerouted to the ODE twin), but their combination is \
                     not. Use a non-SS infusion, or an SS bolus.",
                    subject.id
                ));
            }
            if dose.ss {
                // Steady-state on a closed-form absorption model reroutes to its ODE twin
                // (#719, like TV-cov/TIME/IOV above): the twin serves SS through the absorption
                // kernel (a pulse-train equilibration trough + periodic forward `R_in`), so the
                // closed form need not carry a periodic-sum SS form itself. Reject only what the
                // twin can't yet serve: a twin-less form, or a model with an absorption lagtime
                // (the twin's SS+lagtime pre-arrival seed is still bolus-only — same scope as the
                // ODE-path `E_ABSORPTION_SS_LAG`). `effective_for` performs the reroute.
                if model.absorption_ode_equivalent.is_none()
                    || model.has_lagtime_on_cmt(dose.cmt_raw())
                {
                    return Some(format!(
                        "{name} does not support steady-state (SS) doses in this form (subject \
                         {}): SS reroutes to the ODE absorption twin, but this model has no twin \
                         {}. Use a non-SS multiple-dose schedule, or write the model as an ODE \
                         transit()/igd() forcing in [odes].{decline}",
                        subject.id,
                        if model.has_lagtime_on_cmt(dose.cmt_raw()) {
                            // The lagtime case is a twin-*carrying* scope limit, so it names the
                            // combination rather than the twin-less cause.
                            "for the SS + lagtime combination"
                        } else {
                            no_twin_cause
                        }
                    ));
                }
            }
            if dose.is_infusion() {
                // Infusion on a closed-form absorption model reroutes to its ODE twin (#719 gap
                // 2): the twin delivers the dose as a zero-order source feeding the kernel (the
                // convolved `R_in_inf`), which the instantaneous-bolus closed form cannot express.
                // Reject only a twin-less form; `effective_for` performs the reroute.
                if model.absorption_ode_equivalent.is_none() {
                    return Some(format!(
                        "{name} does not support infusion doses in this form (subject {}): an \
                         infusion reroutes to the ODE absorption twin, but this model has no twin \
                         {no_twin_cause}. Write the model as an ODE transit()/igd() forcing in \
                         [odes] for a zero-order input into the kernel.{decline}",
                        subject.id
                    ));
                }
            }
        }
    }
    None
}

/// Fit-boundary validation for RTTE (repeated-event) endpoints, both `clock = forward`
/// (Andersen–Gill total time) and `clock = reset` (gap time). The parser enforces these for
/// `.ferx` models, but a hand-built `CompiledModel` / `Population` bypasses it, and each case
/// would otherwise fold into the RTTE NLL's `1e20` sentinel as a silent garbage fit. Rejects,
/// per RTTE cmt:
///
///   * **interval-censored records**: unsupported for RTTE and folded into `1e20` by
///     [`crate::survival::rtte_forward_nll_from_curves`] and
///     [`crate::survival::rtte_reset_nll_from_curves`]; a *data* property the parser cannot see.
///   * **non-finite `TIME`**: a `NaN`/`inf` slips past the `time < prev` check (every NaN
///     comparison is false) and poisons `prev`.
///   * **out-of-order rows**: forward telescopes the cumulative hazard across records, reset
///     measures `Δ = t − t_prev`; unsorted rows give a finite-but-wrong NLL (forward) or a
///     negative gap folded to `1e20` (reset).
///   * **`entry_time > TIME`**: a negative first gap (reset) or `H(entry) > H(TIME)` (forward).
///     The datareader skips such rows on load; a hand-built caller bypasses that.
///   * **an ODE-accumulated hazard with an EVID=3/4 reset in the risk window**: the reset
///     zeroes `H`, so a gap goes negative; with `clock = reset` the pairing itself (#3152).
///
/// For **`clock = reset`** only:
///
///   * **mid-stream right-censoring**: a censoring does not reset the renewal clock, so a
///     `RightCensored` row before a later record would measure the next gap from the censor
///     (diverging from the gap-time NONMEM anchor). A censor is supported only as the final
///     record.
///   * **tied event times**: a zero gap `Δ = 0`, which the gap-time hazard cannot represent.
///
/// Left truncation (`entry_time > 0`) is **accepted** for clock-reset (#740): the first sojourn
/// is conditioned on survival to `entry` in absolute time (`H(t₁) − H(entry)`, convention B), as
/// for single-event and clock-forward delayed entry; see
/// [`crate::survival::rtte_reset_nll_from_curves`].
///
/// Returns `None` when there is no RTTE endpoint or every subject's rows are valid.
#[cfg(feature = "survival")]
fn check_rtte_records(model: &CompiledModel, population: &Population) -> Option<String> {
    use crate::types::{EndpointLikelihood, EventType, ObsRecord, RtteClock, TteRecurrence};
    let mut rtte_cmts: Vec<usize> = Vec::new();
    // Clock-reset endpoints carry an extra data-shape contract (a censor may only be the
    // final record, gaps must be strictly positive); track them so those checks stay
    // scoped to reset and don't reject clock-forward data that telescopes fine.
    let mut reset_cmts: std::collections::HashSet<usize> = std::collections::HashSet::new();
    // ODE-accumulated hazards: an EVID=3/4 reset zeroes the cumulative-hazard state (#3152).
    let mut ode_cmts: std::collections::HashSet<usize> = std::collections::HashSet::new();
    for (cmt, ep) in &model.endpoints {
        if let EndpointLikelihood::Tte {
            recurrence: TteRecurrence::Repeated { clock },
            hazard,
            ..
        } = ep
        {
            rtte_cmts.push(*cmt);
            if matches!(hazard, crate::types::HazardSpec::OdeAccumulated { .. }) {
                ode_cmts.insert(*cmt);
            }
            if matches!(clock, RtteClock::Reset) {
                reset_cmts.insert(*cmt);
            }
        }
    }
    if rtte_cmts.is_empty() {
        return None;
    }
    for subject in &population.subjects {
        for &cmt in &rtte_cmts {
            let mut prev = f64::NEG_INFINITY;
            // Reset only: whether a right-censored row has already been seen for this
            // subject+cmt — any record after it is a mid-stream censor (rejected below).
            let mut seen_censor = false;
            for r in &subject.obs_records {
                let ObsRecord::Event { time, cmt: c, event_type, entry_time, .. } = r else {
                    // Non-TTE records are handled by their own endpoint; skip them.
                    continue;
                };
                if *c != cmt {
                    continue;
                }
                if matches!(event_type, EventType::IntervalCensored { .. }) {
                    return Some(format!(
                        "Subject '{}': RTTE endpoint CMT={cmt} has an interval-censored record, \
                         which is not supported for repeated events. Use exact (DV=1) event rows \
                         and a right-censoring (DV=0) row.",
                        subject.id
                    ));
                }
                if !time.is_finite() {
                    return Some(format!(
                        "Subject '{}': RTTE endpoint CMT={cmt} has a non-finite TIME ({time}). \
                         Repeated-event rows require finite, time-sorted TIME values.",
                        subject.id
                    ));
                }
                // A left-truncation entry after the record's own event/censoring time gives a
                // negative first gap (Δ = time − entry < 0 under clock-reset) or a decreasing
                // cumulative-hazard increment (H(entry) > H(time) under clock-forward), both of
                // which fold to the silent 1e20 sentinel. The datareader skips such rows on
                // load; a hand-built `Population` bypasses that, so reject it here — the same
                // up-front guarantee this function gives for interval/non-finite/out-of-order.
                if *entry_time > *time {
                    return Some(format!(
                        "Subject '{}': RTTE endpoint CMT={cmt} has entry_time={entry_time} after \
                         TIME={time}. The left-truncation entry must not exceed the record's \
                         event/censoring time.",
                        subject.id
                    ));
                }
                // An ODE hazard's gaps are `H(tₖ) − H(tₖ₋₁)` on one solve from the first record's
                // entry; an EVID=3/4 reset in that window zeroes `H`, so a gap would fold to the
                // silent 1e20 sentinel. A reset at a window end counts (which side of it `H` is
                // read on is not defined); one at TIME 0 cannot move `H` (#3152).
                let lo = if prev == f64::NEG_INFINITY { *entry_time } else { prev };
                let in_window = |&&t: &&f64| t > 0.0 && t >= lo && t <= *time;
                if let Some(t) =
                    subject.reset_times.iter().find(in_window).filter(|_| ode_cmts.contains(&cmt))
                {
                    return Some(format!(
                        "Subject '{}': RTTE endpoint CMT={cmt} has an ODE-accumulated `hazard = \
                         ...` and an EVID=3/4 reset at TIME={t}, inside its risk window. The \
                         reset zeroes the cumulative hazard, so the gaps across it cannot be \
                         scored. Drop the reset, or end the subject's records before it.",
                        subject.id
                    ));
                }
                if *time < prev {
                    return Some(format!(
                        "Subject '{}': RTTE endpoint CMT={cmt} has records out of time order \
                         (t={time} follows t={prev}). Repeated-event rows must be sorted by TIME \
                         per subject so the cumulative hazard accumulates correctly.",
                        subject.id
                    ));
                }
                // Clock-reset (gap-time) data-shape contract. The renewal clock resets only
                // at EVENTS and each gap is measured from the previous event, so two shapes
                // that pass every generic check above are still ill-posed under reset and
                // would silently fold to the 1e20 sentinel or diverge from the gap-time
                // definition. Reject them for reset endpoints only — clock-forward telescopes
                // absolute H across a subject's records and is unaffected by either.
                if reset_cmts.contains(&cmt) {
                    // A right-censored row before a later record is a mid-stream censor: a
                    // censoring does NOT reset the renewal clock, so the following gap would
                    // be measured from the censor instead of the last event (also diverging
                    // from the NONMEM gap-time anchor, which advances the clock only on
                    // events). Interrupted-observation renewal is not supported; fail loud.
                    if seen_censor {
                        return Some(format!(
                            "Subject '{}': RTTE endpoint CMT={cmt} (clock=reset) has a \
                             right-censored (DV=0) row before a later record. Gap-time RTTE \
                             supports right-censoring only as the final record per subject; a \
                             mid-stream censor would restart the renewal clock. Use \
                             clock=forward for interrupted-observation data.",
                            subject.id
                        ));
                    }
                    // Two events at the same TIME give a zero inter-event gap (Δ = 0), which
                    // the gap-time hazard cannot represent — h(0) folds to the sentinel.
                    if matches!(event_type, EventType::Exact) && *time == prev {
                        return Some(format!(
                            "Subject '{}': RTTE endpoint CMT={cmt} (clock=reset) has two events \
                             at the same TIME={time} (zero inter-event gap). Repeated events \
                             must have strictly increasing times so each gap Δ > 0.",
                            subject.id
                        ));
                    }
                    // Left truncation (delayed entry, entry_time > 0) IS supported for
                    // clock-reset (#740): the first sojourn is conditioned on survival to
                    // entry in absolute time (H(t₁) − H(entry), convention B), matching the
                    // single-event and clock-forward delayed-entry handling. No guard here —
                    // `rtte_reset_nll_from_curves` applies the conditioning. (An `entry > TIME`
                    // is still rejected above, shared with clock-forward.)
                    if matches!(event_type, EventType::RightCensored) {
                        seen_censor = true;
                    }
                }
                prev = *time;
            }
        }
    }
    None
}

/// `E_RTTE_RECORDS` on block `event_model`: [`check_rtte_records`]'s refusal as a
/// [`Diagnostic`], so `fit()` and `ferx check` give it one code (#1788).
#[cfg(feature = "survival")]
pub(crate) fn check_rtte_records_diags(
    model: &CompiledModel, population: &Population,
) -> Vec<Diagnostic> {
    check_rtte_records(model, population)
        .map(|m| Diagnostic::error("E_RTTE_RECORDS", m).with_block("event_model"))
        .into_iter()
        .collect()
}

/// `E_BINARY_STATE` on block `binary_model`: the first record of a `[binary_model]`
/// endpoint whose observed state is not 0 or 1 (#760, #1788). The datareader accepts any
/// non-negative integer DV on a discrete CMT, so the endpoint refuses `state ≥ 2` itself.
#[cfg(feature = "survival")]
pub(crate) fn check_binary_states(
    model: &CompiledModel, population: &Population,
) -> Vec<Diagnostic> {
    for cmt in model.binary_cmts() {
        for subject in &population.subjects {
            if let Err(m) = crate::categorical::validate_binary_states(cmt, &subject.obs_records) {
                return vec![Diagnostic::error("E_BINARY_STATE", m).with_block("binary_model")];
            }
        }
    }
    Vec::new()
}

/// The `[markov_model]` (CTMM, #759) records `fit()` cannot score (#1788): per endpoint,
/// its first subject with an observed DV that is not a declared state or with
/// observation times out of order (`E_CTMM_RECORDS`, block `markov_model`).
///
/// A time-inhomogeneous intensity on a model with no ODE system (a hand-built
/// `CompiledModel`) is not refused here: `check_ctmm_time_dependent_pk_diags` refuses it
/// first, fail-closed, as `E_ENDPOINT_TIME_DEPENDENT_PK` (#1918), in `fit()` and in
/// `ferx check` alike.
#[cfg(feature = "markov")]
pub(crate) fn check_ctmm_records(
    model: &CompiledModel, population: &Population,
) -> Vec<Diagnostic> {
    let mut diags = Vec::new();
    for (cmt, endpoint) in &model.endpoints {
        // DTMM (#2473): the same two checks, plus an observed change of state that no
        // `transition` declares — probability 0 for every parameter value.
        if let crate::types::EndpointLikelihood::Dtmm { state_codes, transitions, .. } = endpoint {
            let first_bad = population.subjects.iter().find_map(|subject| {
                crate::markov::dtmm::validate_dtmm_records(
                    *cmt,
                    state_codes,
                    transitions,
                    &subject.obs_records,
                )
                .err()
            });
            if let Some(m) = first_bad {
                diags.push(Diagnostic::error("E_CTMM_RECORDS", m).with_block("markov_model"));
            }
            continue;
        }
        let crate::types::EndpointLikelihood::Ctmm { state_codes, .. } = endpoint else {
            continue;
        };
        // An undeclared code would miss the code→index map, and out-of-order times
        // (the datareader sorts doses, not observations) would collapse the subject to
        // the 1e20 sentinel; both silently.
        let first_bad = population.subjects.iter().find_map(|subject| {
            crate::markov::endpoint::validate_ctmm_states(*cmt, state_codes, &subject.obs_records)
                .and_then(|()| {
                    crate::markov::endpoint::validate_ctmm_times(*cmt, &subject.obs_records)
                })
                .err()
        });
        if let Some(m) = first_bad {
            diags.push(Diagnostic::error("E_CTMM_RECORDS", m).with_block("markov_model"));
        }
    }
    diags
}

/// `E_LTBS_UNSUPPORTED` on block `error_model`: LTBS (`log_transform = true`) with an
/// error model the log-scale likelihood cannot represent — a proportional or (natural-scale)
/// combined error on any endpoint, a covariate-selected error spec, or an SDE (#1788) —
/// and the converse, a
/// `LogCombined` error without LTBS (#2729), whose `exp(−f)` loading reads `f` as a log
/// prediction. The parser refuses all of these for a `.ferx` model, so only a hand-built
/// `CompiledModel` reaches this; predictions would be log-wrapped while the variance still
/// expects natural-scale `f`, or the reverse.
pub(crate) fn check_ltbs_model(model: &CompiledModel) -> Vec<Diagnostic> {
    use crate::types::{ErrorModel, ErrorSpec};
    let mut diags = Vec::new();
    let mut refuse = |m: &str| {
        diags.push(Diagnostic::error("E_LTBS_UNSUPPORTED", m).with_block("error_model"));
    };
    if !model.log_transform {
        let log_combined = match &model.error_spec {
            ErrorSpec::Single(em) => *em == ErrorModel::LogCombined,
            ErrorSpec::PerCmt(m) | ErrorSpec::Selected { endpoints: m, .. } => {
                m.values().any(|e| e.error_model == ErrorModel::LogCombined)
            }
        };
        if log_combined || model.error_model == ErrorModel::LogCombined {
            refuse(
                "`error_model = LogCombined` requires LTBS (`log_transform = true`): its \
                 additive part loads `exp(−f)`, which reads the prediction on the log scale",
            );
        }
        return diags;
    }
    // Every endpoint is scored on the log scale (the log-wrap is model-wide), so each
    // one's error model must be a log-scale one; per-CMT is fine on those terms (#2729).
    let log_scale = |em: ErrorModel| matches!(em, ErrorModel::Additive | ErrorModel::LogCombined);
    let all_log_scale = match &model.error_spec {
        ErrorSpec::Single(em) => log_scale(*em) && log_scale(model.error_model),
        ErrorSpec::PerCmt(m) | ErrorSpec::Selected { endpoints: m, .. } => {
            m.values().all(|e| log_scale(e.error_model))
        }
    };
    if !all_log_scale {
        refuse(
            "LTBS (`log_transform = true`) requires `error_model = Additive` or \
             `LogCombined` on every endpoint; proportional/combined error on the log \
             scale is not supported",
        );
    }
    if matches!(model.error_spec, ErrorSpec::Selected { .. }) {
        refuse(
            "LTBS (`log_transform = true`) is not supported with covariate-selected \
             (`ErrorSpec::Selected`) error models",
        );
    }
    if model.diffusion_theta_start.is_some() {
        refuse(
            "LTBS (`log_transform = true`) is not supported with an SDE \
             model (`diffusion_theta_start = Some(_)`)",
        );
    }
    diags
}

/// IIV on residual error (`iiv_on_ruv`, #409) the fit cannot represent (#1788):
///
/// - `E_IIV_ON_RUV_SHARED_ETA` (block `error_model`): the residual-error η is also used in
///   `[individual_parameters]`. The FOCEI `c̃` column assumes its prediction-Jacobian
///   column is zero, so it must be a dedicated random effect;
/// - `E_IIV_ON_RUV_METHOD` (block `fit_options`): a non-interaction stage in the chain.
///   `Y = IPRED + EPS·EXP(ETA)` makes the residual variance η-dependent, and a
///   non-interaction marginal integrates the η out through a sensitivity column that is
///   identically zero. `options.non_interaction_stage()` is the one predicate `ruvsearch`
///   consults before proposing the feature.
pub(crate) fn check_iiv_on_ruv(model: &CompiledModel, options: &FitOptions) -> Vec<Diagnostic> {
    let Some(k) = model.residual_error_eta else {
        return Vec::new();
    };
    let mut diags = Vec::new();
    if let Some(name) = model.eta_names.get(k) {
        if model.eta_param_info.iter().any(|e| &e.eta_name == name) {
            diags.push(
                Diagnostic::error(
                    "E_IIV_ON_RUV_SHARED_ETA",
                    format!(
                        "[error_model] iiv_on_ruv = {name}: this eta is also used in \
                         [individual_parameters]; the residual-error random effect must be a \
                         dedicated omega not shared with a structural parameter"
                    ),
                )
                .with_block("error_model"),
            );
        }
    }
    if let Some(m) = options.non_interaction_stage() {
        diags.push(
            Diagnostic::error(
                "E_IIV_ON_RUV_METHOD",
                format!(
                    "IIV on residual error (iiv_on_ruv) requires an interaction or \
                     Monte-Carlo method: use method = focei, imp, impmap, or saem (got {m:?} \
                     with interaction = false). NONMEM `Y = IPRED + EPS*EXP(ETA)` is an \
                     INTERACTION model."
                ),
            )
            .with_block("fit_options"),
        );
    }
    diags
}

/// FREM covariate rows beside occasion effects (`kappa`) are scored under interaction only:
/// `E_IOV_FREM_METHOD` (block `fit_options`) on a stage without interaction. `laplace` has its
/// own quadrature objective and no interaction form to lose.
pub(crate) fn check_iov_frem(model: &CompiledModel, options: &FitOptions) -> Vec<Diagnostic> {
    if model.n_kappa == 0 || model.frem_config.is_none() {
        return Vec::new();
    }
    // Not `non_interaction_stage`: under `interaction = false` the Monte-Carlo and VI stages
    // score their final estimates with the refused marginal too.
    let Some(m) = options.method_chain().into_iter().find(|&m| {
        m != EstimationMethod::Laplace && !crate::types::interaction_for(m, options.interaction)
    }) else {
        return Vec::new();
    };
    vec![Diagnostic::error(
        "E_IOV_FREM_METHOD",
        format!(
            "FREM with inter-occasion variability (kappa) needs interaction: use method = focei, \
             laplace, saem or imp without interaction = false (got {m:?} with interaction = \
             false)."
        ),
    )
    .with_block("fit_options")]
}

/// The `[mixture]` (#977) refusals of a fit's options and starting parameters (#1788), in
/// `fit()`'s order:
///
/// - `E_PARAM_SHAPE`: `params` carry no per-class Ω/Σ (`mixture: None`), e.g. rebuilt from a
///   prior `FitResult`; the objective would silently run single-population with `MIXNUM`
///   pinned to class 1;
/// - `E_MIXTURE_METHOD` (block `fit_options`), per stage of the chain: an estimator other than
///   FOCE / FOCEI / Laplace / SAEM / Bayes / IMP / IMPMAP; and Bayes with per-class `omega(k)` /
///   `sigma(k)` overrides (its single conjugate Ω draw is shared across classes). Refused before
///   any stage runs (`bayes.rs` re-checks defensively).
///
/// `fit()` passes its `init_params`; `ferx check`, the model's parsed defaults.
pub(crate) fn check_mixture_options(
    model: &CompiledModel, options: &FitOptions, params: &ModelParameters,
) -> Vec<Diagnostic> {
    if model.mixture.is_none() {
        return Vec::new();
    }
    if params.mixture.is_none() {
        return vec![Diagnostic::error(
            "E_PARAM_SHAPE",
            "mixture model ([mixture] block, #977) requires per-class Omega/Sigma in \
             `init_params.mixture`; pass the parsed model's `default_params` (or rebuild \
             them from the model file) rather than params with `mixture: None`",
        )];
    }
    let mut diags = Vec::new();
    let mut refuse = |m: String| {
        diags.push(Diagnostic::error("E_MIXTURE_METHOD", m).with_block("fit_options"));
    };
    let chain = options.method_chain();
    for &m in &chain {
        if !matches!(
            m,
            EstimationMethod::Foce
                | EstimationMethod::FoceI
                // Laplace and FOCEI quadrature (`n_agq > 1`) score each class with the
                // single population's quadrature objective at the class mode (#3025).
                | EstimationMethod::Laplace
                | EstimationMethod::Saem
                | EstimationMethod::Bayes
                // IMP / IMPMAP run a class-partitioned MCEM (per-class IS E-step +
                // responsibility-weighted M-steps) when estimating, and form the
                // class-marginal `−2 Σ log Σ_k p_ik L_ik` on the objective-evaluation
                // (EONLY) path (#985). IOV, FREM, SDE and per-class Ω/Σ overrides are
                // refused inside `run_mcem_mixture`.
                | EstimationMethod::Imp
                | EstimationMethod::Impmap
        ) {
            refuse(format!(
                "mixture models (#977) currently support FOCE / FOCEI / Laplace / SAEM / Bayes / \
                 IMP / IMPMAP; the {} method is not yet wired for mixtures (#985)",
                m.label()
            ));
        }
    }
    if chain.contains(&EstimationMethod::Bayes) {
        if let Some(mp) = params.mixture.as_ref() {
            if !mp.omega_override_addr.is_empty() || !mp.sigma_override_addr.is_empty() {
                refuse(
                    "Bayesian estimation (method = bayes) does not yet support per-class \
                     Omega/Sigma overrides (omega(k)/sigma(k)) in a mixture; Omega/Sigma are \
                     shared across classes. Fit with FOCE/FOCEI, or drop the per-class \
                     overrides (#985)."
                        .to_string(),
                );
            }
        }
    }
    diags
}

/// `E_AGQ_GRID_TOO_LARGE` under IOV (#1788): the tensor grid is `n_agq^d` with
/// `d = n_eta + K·n_kappa` and `K`, the occasion count, is a property of the data, so
/// [`check_model_options`] (same code for the η-only grid) cannot see it. Checked against the
/// worst subject of `population` once `options.iov_occasion` has labelled it as the fit does
/// ([`with_derived_occasions`]).
///
/// `laplace` / `focei` at `n_agq = 1` is a single node regardless of `d`; only `n_agq > 1` can
/// trip this. A later stage can request quadrature while `options.method` names another
/// estimator, so the effective chain is inspected, as in `check_model_options` (#251).
pub(crate) fn check_agq_grid_iov(
    model: &CompiledModel, population: &Population, options: &FitOptions,
) -> Vec<Diagnostic> {
    if model.n_kappa == 0 {
        return Vec::new();
    }
    let Some((method, n_nodes)) = options
        .method_chain()
        .into_iter()
        .find_map(|method| FitOptions::agq_nodes_for(method, options.n_agq).map(|n| (method, n)))
    else {
        return Vec::new();
    };
    let prepared = with_derived_occasions(model, population, Some(&options.iov_occasion));
    let max_occ = prepared
        .subjects
        .iter()
        .map(|s| crate::stats::stacked_layout::group_count(s))
        .max()
        .unwrap_or(0);
    let d = crate::stats::stacked_layout::stacked_width(model.n_eta, model.n_kappa, max_occ);
    let grid = crate::estimation::agq::grid_size(n_nodes, d);
    if grid <= crate::estimation::agq::MAX_AGQ_GRID {
        return Vec::new();
    }
    let label = if matches!(method, EstimationMethod::Laplace) { "laplace" } else { "focei" };
    vec![Diagnostic::error(
        "E_AGQ_GRID_TOO_LARGE",
        format!(
            "method = {label} with n_agq = {n_nodes} needs a {n_nodes}^{d} = {grid}-node \
             tensor grid per subject per iteration — over the {} limit. Under IOV the \
             integral is over the stacked (η, κ₁..κ_{max_occ}), so the dimension is \
             n_eta ({}) + occasions ({max_occ}) × n_kappa ({}) = {d}. Lower n_agq \
             (n_agq = 1 is the single-node method — always tractable), or use \
             saem / imp, whose cost does not grow with the random-effect dimension.",
            crate::estimation::agq::MAX_AGQ_GRID,
            model.n_eta,
            model.n_kappa,
        ),
    )
    .with_block("fit_options")]
}

/// `E_IOV_SINGLE_OCCASION` on block `fit_options`: a derived `iov_occasion` rule left
/// every subject with at most one occasion, so the per-occasion κ is added once per
/// subject like an η and is unidentifiable (#757, #1788). `fit()` raises it on the
/// labelled population, and `run_model_simulate` on its template before simulating
/// (#2052), each with its own advice.
pub(crate) fn iov_single_occasion(message: impl Into<String>) -> Diagnostic {
    Diagnostic::error("E_IOV_SINGLE_OCCASION", message).with_block("fit_options")
}

/// Reject an analytic Form C readout (`[scaling] y = <expr>`, #650) that reads the oral **depot**
/// amount on a subject whose dose history superposition cannot reconstruct: an EVID=3/4 reset, or a
/// dose the superposition state helper cannot place (#375).
///
/// `apply_analytic_readout` reconstructs the depot amount with
/// [`crate::pk::analytical_state_at_times`], and both failure modes make it wrong in a way that
/// reaches `PRED` and the **OFV**:
///
///  - a **reset** zeroes the compartments mid-record, which is not a sum of independent dose
///    responses;
///  - a **non-default dose compartment** is invisible to `single_dose_states` (every bolus in
///    compartment 1, every infusion in central), so a `CMT=2` bolus on `one_cpt_oral` adds a phantom
///    depot amount. Measured on `[scaling] y = (central + depot)/V`: OFV 188.37 against an ODE
///    twin's 1761.47 (agreeing exactly at `CMT=1`).
///
/// The `ipred` path reroutes to the event-driven walk (`dose_needs_event_walk`), but that walk has no
/// states variant for the readout to read. So fail loudly and point at an ODE model. A
/// `central`-only readout is unaffected. Returns an empty list for the no-readout / IV / central-only
/// case, else one `E_READOUT_DEPOT_UNSUPPORTED` error on block `scaling`, reported by `fit()`,
/// `predict` / `predict_diag`, every `simulate*` but `simulate_adaptive*` (#1488) and `ferx check`
/// (through [`check_model_data_rule`], #1774).
pub(crate) fn check_analytic_readout_support(
    model: &CompiledModel, population: &Population,
) -> Vec<Diagnostic> {
    // One code for both texts: either way the depot amount the readout reads cannot be
    // reconstructed by dose superposition for this subject.
    let refuse = |message: String| {
        vec![Diagnostic::error("E_READOUT_DEPOT_UNSUPPORTED", message).with_block("scaling")]
    };
    let Some(ar) = model.analytic_readout.as_ref() else {
        return Vec::new();
    };
    if !ar.references_depot() {
        return Vec::new();
    }
    for subject in &population.subjects {
        if subject.has_resets() {
            return refuse(format!(
                "[scaling] y: an analytic Form C readout that references the oral `depot` \
                 amount is not supported on a subject with an EVID=3/4 reset (subject {}): \
                 the depot amount is reconstructed by dose superposition, which is invalid \
                 across a reset. Reference only the `central` amount, or use an ODE model \
                 (`ode(states=[depot, central])`) which integrates the depot across resets. \
                 See issue #650.",
                subject.id
            ));
        }
        if crate::pk::dose_needs_event_walk(model.pk_model, subject) {
            return refuse(format!(
                "[scaling] y: an analytic Form C readout that references the oral `depot` \
                 amount is not supported on a subject dosing a non-default compartment \
                 (subject {}): the depot amount is reconstructed by dose superposition, \
                 which places every bolus in compartment 1 and every infusion in central \
                 regardless of `CMT`, so a dose elsewhere would contribute a phantom depot \
                 amount to `PRED` (and to the objective). Reference only the `central` \
                 amount, dose the default compartment, or use an ODE model \
                 (`ode(states=[depot, central])`) which addresses compartments directly. \
                 See issue #375.",
                subject.id
            ));
        }
    }
    Vec::new()
}

/// Whether `model` is a transit / inverse-Gaussian **closed form carrying no ODE twin**: the one
/// family whose flip-flop regime has nothing to reroute to, so the only one that can silently return
/// an identically-zero **dose-driven contribution** (a baseline, readout or log transform layered on
/// afterwards survives the clamp; see [`SimulatedFlipFlopTally`]). Since #3258 only IG has such a
/// regime: the gates below find no transit subject in it, because
/// [`crate::pk::absorption_flip_flop_at`] is `false` for transit.
///
/// A twin-*carrying* model is rerouted per evaluation by [`crate::pk::effective_model_for_eval`] (only
/// *warned* about, #776); a non-absorption model has no flip-flop regime. One predicate for the three
/// gates that share it (the η = 0 refusal [`check_absorption_flip_flop_no_twin`], the fit-end EBE
/// warning [`crate::api::postfit::absorption_flip_flop_ebe_warning`], #785, and the simulated-η tally
/// [`SimulatedFlipFlopTally`], #1823), so a new family is added to all three.
pub(crate) fn twinless_absorption_closed_form(model: &CompiledModel) -> bool {
    matches!(
        model.pk_model,
        PkModel::OneCptTransit | PkModel::TwoCptTransit | PkModel::OneCptIg | PkModel::TwoCptIg
    ) && model.absorption_ode_equivalent.is_none()
}

/// The tilting abscissa and the ODE rewrite's forcing function for `model`'s absorption
/// family — the two strings every flip-flop message interpolates, in one place so a
/// re-worded domain cannot reach one message and not another.
fn absorption_flip_flop_wording() -> (&'static str, &'static str) {
    ("1/(2·MAT·CV²)", "igd()")
}

/// The clause naming the 2-cpt confluent-eigenvalue edge (`α = β`), empty for a
/// 1-cpt model, which has a single disposition exponential and so no such edge.
fn absorption_confluent_clause(model: &CompiledModel) -> &'static str {
    if matches!(model.pk_model, PkModel::TwoCptIg) {
        ", or with coincident disposition eigenvalues"
    } else {
        ""
    }
}

/// Reject an inverse-Gaussian closed form with **no ODE twin** whose η = 0 typical parameters fall
/// **outside the closed form's convergence domain**: the flip-flop regime (disposition rate
/// `≥ 1/(2·MAT·CV²)`) or the 2-cpt confluent-eigenvalue edge (`α = β`), where it returns an
/// identically-zero profile
/// that degenerates the objective (a proportional error model collapses `(σ·pred)²` to 0). A
/// twin-*carrying* model is auto-rerouted by [`crate::pk::effective_model_for_eval`]; a twin-less form
/// (one carrying a `lagtime`, bioavailability `f`, or a user `[odes]` / `[scaling]` /
/// `[initial_conditions]` block) has nothing to reroute to. The boundary is parameter-dependent, so it
/// is evaluated at the typical (η = 0) parameters via [`crate::pk::absorption_flip_flop_at`] rather
/// than by [`check_absorption_closed_form_support`]'s structural checks, matching the informational
/// `W_IG_FLIP_FLOP` for the twin-carrying case. Transit has no such regime (#3258). Returns the
/// first offending subject's message,
/// or `None`. `fit()` / `ferx check` and every predict / simulate entry point surface it (#898).
pub(crate) fn check_absorption_flip_flop_no_twin(
    model: &CompiledModel, population: &Population, theta: &[f64],
) -> Option<String> {
    // A twin-carrying model is auto-rerouted (correct) — only warned, not rejected.
    if !twinless_absorption_closed_form(model) {
        return None;
    }
    let (domain, ode_fn) = absorption_flip_flop_wording();
    let params = "MAT / CV² / CL";
    // The twin-less cause, and (for a #1008 decline) the twin parser's own reason — the
    // desugar's by-name declines and a rejected twin build both land on `is_none()` here.
    let cause = if crate::types::absorption_twin_decline_reason(model).is_some() {
        "its twin was built and declined, #1008"
    } else {
        "a user `[odes]` / `[scaling]` / `[initial_conditions]` block, or a parameter whose name \
         collides with a reserved `f`/`lagtime` slot, declines the desugar — a `lagtime=`/`f=` \
         mapping alone now auto-routes, #735"
    };
    let decline = twin_decline_clause(model);
    let zero_eta = vec![0.0_f64; model.n_eta + model.n_kappa];
    // The typical values can read `MIXNUM`, so a `[mixture]` model is checked under every
    // class (#2163 review): a class-2 subject is simulated under class 2's.
    under_each_mixture_class(model, |class| {
        let at_class = mixture_class_suffix(class);
        population.subjects.iter().find_map(|subject| {
            if !crate::pk::absorption_flip_flop_at(model, subject, theta, &zero_eta) {
                return None;
            }
            Some(format!(
                "{} starts outside the analytic absorption closed form's convergence domain at \
                 typical values (subject {}{at_class}) — the flip-flop regime (disposition rate ≥ {domain}), \
                 or (2-cpt) coincident disposition eigenvalues — so it returns an \
                 identically-zero concentration profile, which silently degenerates the objective \
                 (a proportional error model collapses `(σ·pred)²` to 0). This model has no ODE \
                 twin to fall back on ({cause}) — rewrite it as an explicit ODE `{ode_fn}` model, \
                 or check the {params} starting estimates.{decline}",
                model.pk_model.canonical_name(),
                subject.id
            ))
        })
    })
}

/// The one `W_UNCERTAINTY_DRAWS_SKIPPED` warning `simulate_with_uncertainty_diag` returns
/// when `skipped` (1-based, ascending) of its `n` parameter draws landed in the flip-flop
/// regime of a twin-less transit / IG closed form and were not simulated (#786, #1485).
/// The survivors are a sample of a *truncated* distribution, so the message says the
/// intervals built from them are biased — the reason a skip may not pass silently.
pub(crate) fn uncertainty_draws_skipped_warning(
    model: &CompiledModel, skipped: &[usize], n: usize,
) -> String {
    let (domain, ode_fn) = absorption_flip_flop_wording();
    let confluent = absorption_confluent_clause(model);
    let list = skipped.iter().map(|k| k.to_string()).collect::<Vec<_>>().join(", ");
    format!(
        "W_UNCERTAINTY_DRAWS_SKIPPED: {k} of {n} uncertainty draws were skipped (draws {list}). \
         Each drew typical values in the flip-flop regime (disposition rate ≥ {domain}){confluent}, \
         where the twin-less {model_name} closed form has no solution. \
         The remaining draws exclude the tail of the parameter uncertainty in which elimination is \
         at least as fast as absorption, so prediction intervals built from them are biased, not \
         just noisier. \
         Rewrite the model as an explicit ODE `{ode_fn}` model to simulate every draw.{decline}",
        k = skipped.len(),
        model_name = model.pk_model.canonical_name(),
        decline = twin_decline_clause(model),
    )
}

/// Per-run tally of **dosed** simulated individuals whose **sampled η** entered the flip-flop regime
/// of a twin-less transit / IG closed form, where the whole dose-driven concentration is clamped to
/// zero (#1823).
///
/// The earlier gates sample a *fixed* η: the entry-point refusal
/// ([`check_absorption_flip_flop_no_twin`]) at η = 0, the fit-end warning
/// ([`crate::api::postfit::absorption_flip_flop_ebe_warning`], #785) at the fitted EBEs, the uncertainty
/// skip ([`uncertainty_draws_skipped_warning`], #786 / #1485) at each draw's η = 0 θ. None sees
/// individuals `simulate()` draws from N(0, Ω) whose own η pushes `ke` to or past the tilting
/// abscissa: [`crate::pk::effective_model_for_eval`] returns the clamping closed form, so the rows
/// carry nothing from the subject's doses and every summary over them (VPC band, prediction interval)
/// describes an **undosed** subject. Counting them is the only channel that says so.
///
/// "Undosed", not "drug-free": an `[initial_conditions] init(central) = BASE` baseline survives the
/// clamp (it is layered on afterwards). What is zero is the **dose-driven** contribution.
///
/// The message does **not** say the clamp *moved* anything: for degenerate designs (an absorption
/// `lagtime` past the last observation, or `f = 0`) it did not, and excluding them needs the
/// predictor. The two structural halves that can be excluded (no positive dose; no dose strictly
/// before an observation) are in [`observe`](Self::observe), and the message names that eligibility.
///
/// **The count says nothing about what those rows contain.** Four things run on the closed form's
/// output *after* the clamp (`pk/mod.rs`): [`crate::pk::add_analytical_init`],
/// [`crate::pk::apply_analytic_readout`], [`crate::pk::apply_log_transform`] and
/// `apply_frem_prediction_override`. Whether any leaves a clamped row at `0.0` depends on the *value*
/// the model's expressions produce, not its structure (measured: Form-C readouts `y = central/V` and
/// `y = central/V + 2.5` are structurally indistinguishable and give 27 and 0 zero rows). A
/// structural predicate would be a second copy of the predictor, so the message states the clamp
/// (certain) and says searching for a zero row will not find these individuals.
///
/// [`observe`](Self::observe) is two cheap field tests for every model outside this family; the
/// `total` denominator is counted only for that family, and a tally that never observed one reports
/// nothing. Deliberately **not** `Copy` / `Clone`: an accumulator passed as `&mut` through the
/// simulate chokepoint, where an accidental copy would drop counts.
#[derive(Debug, Default)]
pub(crate) struct SimulatedFlipFlopTally {
    /// Individuals (subject × replicate × uncertainty draw) whose sampled η crossed.
    crossed: usize,
    /// Dosed individuals simulated in all — the denominator `crossed` is reported against.
    total: usize,
}

impl SimulatedFlipFlopTally {
    /// Record one simulated individual, evaluated at the `η` slice the row emitter is about
    /// to predict with (`n_eta + n_kappa` long, the κ tail zeroed by the caller).
    ///
    /// The predicate is [`crate::pk::absorption_flip_flop_at`] — the same one
    /// `effective_model_for_eval` routes on — not `ipred == 0.0`, in both directions: a
    /// zero prediction has other causes (an observation before the first dose), and a
    /// clamped individual is frequently not zero at all (see the type's own docs). The
    /// question here is specifically whether the closed form's domain was left.
    ///
    /// Returns without counting for a subject carrying no positive dose amount: there is no
    /// dose-driven term for the clamp to remove, so the individual is not affected.
    pub(crate) fn observe(
        &mut self, model: &CompiledModel, subject: &Subject, theta: &[f64], eta: &[f64],
    ) {
        if !twinless_absorption_closed_form(model) {
            return;
        }
        // A subject with no dose has no dose-driven term for the clamp to take away: counting it would
        // inflate *both* sides of the ratio and attach a lost-drug message to a placebo arm (#1823).
        // Measured: an `AMT = 0` second subject contributed its crossers to a count of 27 while all 900 of
        // its rows were already zero.
        //
        // The dose must also land **strictly before** an observation, or no returned row could have carried
        // the drug either way (measured: obs at t = 1, 2, 3 with the dose at t = 100 predicted `[0, 0, 0]`
        // with and without the dose, at a crossing η and at η = 0).
        //
        // `<`, not `<=`, for this family specifically: a transit or IG absorption contributes **exactly**
        // zero central concentration at elapsed time zero, so a dose on the last observation reaches it with
        // nothing. Measured: with the dose on the last observation the prediction is bit-identical to the
        // dose-free twin at η = 0 (last row exactly `0.0`) on both fixtures, while `1e-9` earlier gives
        // `1.67e-39`. (`<=` would be right for an IV bolus; this family is oral.)
        //
        // Both halves read dose and observation **times**, which are data, so this is still structural.
        // `obs_times` is the internal monotonic clock, which diverges from the raw TIME only across an
        // EVID=3/4 reset, and `check_absorption_closed_form_support` refuses a reset on any transit / IG
        // closed form, so a counted subject has no stacked occasions.
        //
        // Not covered: a `lagtime` past the last observation, or `f = 0`. Such an individual is still
        // counted and the message stays true for it (nothing from its doses reaches its rows; it names "the
        // dose never arrived" as the alternative cause; measured: lag = 50 against observations at t = 1, 2,
        // 3 predicts `[0, 0, 0]` at a crossing η and at η = 0). Open option: comparing `dose.time + lag`
        // (reachable from the `pk` snapshot below) would match the scope to the claim, but a per-compartment
        // `ALAGn` and the `dose_attr_map` layout make it more than a one-liner, and `f = 0` would need the
        // same. Deferred deliberately.
        let last_obs = subject.obs_times.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        if !subject.doses.iter().any(|d| d.amt > 0.0 && d.time < last_obs) {
            return;
        }
        // A twin-less transit / IG closed form takes no IOV (rejected by
        // `check_absorption_closed_form_support`), so `eta` is the BSV vector the
        // prediction uses. Guard the length anyway so an unexpected shape is skipped
        // rather than read past the end inside `pk_param_fn`.
        if eta.len() != model.n_eta + model.n_kappa {
            return;
        }
        self.total += 1;
        // An individual whose parameters are not finite is not a measurement of the closed form's domain
        // and must not be reported as a **crossing** (#1823).
        //
        // It stays in the *denominator* ("dosed before one of their observations"): dropping it from both
        // sides would make the share larger than the population it was measured over. Only `crossed` is
        // gated.
        //
        // [`crate::pk::absorption_flip_flop_at`] returns `false` "for invalid parameters" but enforces that
        // with positivity tests only (`cl > 0.0 && v1 > 0.0`), and `f64::INFINITY > 0.0` is `true`.
        // Measured: at η = 710 a lognormal `CL` is `inf` so `!(inf < KTR)` is `true`; with η on `V` too,
        // `cl / v1` is `NaN` and `!(NaN < KTR)` is `true`. The message would then attribute it to
        // "disposition rate ≥ {the abscissa}" and recommend an ODE that would receive the same non-finite
        // parameters.
        //
        // Enforced here rather than in the predicate, which also decides **routing** for twin-*carrying*
        // models ([`crate::pk::effective_model_for_eval`]), where sending a non-finite subject to the twin
        // is existing behaviour. The extra `pk_param_fn` call lands only on a twin-less transit / IG model
        // with an eligible dose.
        let pk = (model.pk_param_fn)(theta, eta, &subject.covariates, 0.0);
        if !pk.values.iter().all(|v| v.is_finite()) {
            return;
        }
        if crate::pk::absorption_flip_flop_at(model, subject, theta, eta) {
            self.crossed += 1;
        }
    }

    /// Fold another tally into this one — the per-subject tallies of a parallel walk
    /// (the NPDE reference, #1928), which cannot share one `&mut` accumulator.
    pub(crate) fn absorb(&mut self, other: SimulatedFlipFlopTally) {
        self.crossed += other.crossed;
        self.total += other.total;
    }

    /// The one `W_SIMULATED_FLIP_FLOP` warning this run owes its caller, or `None` when no
    /// simulated individual crossed (the common case, and every non-absorption model).
    pub(crate) fn warning(&self, model: &CompiledModel) -> Option<String> {
        self.message(
            model,
            "simulated individuals",
            "Those rows are still returned and still summarised, so every VPC band, \
             prediction interval or mean computed over them describes an undosed subject.",
        )
    }

    /// The `W_SIMULATED_FLIP_FLOP` warning for the NPDE / NPD reference distribution
    /// (#1928), or `None` when no reference replicate crossed. Same finding and code as
    /// [`warning`](Self::warning) — the replicates are simulated individuals drawn from
    /// N(0, Ω) — but what the clamped rows corrupt is the empirical CDF every observation
    /// is scored against, not a returned row set, so the consequence sentence says that.
    pub(crate) fn npde_reference_warning(&self, model: &CompiledModel) -> Option<String> {
        self.message(
            model,
            "NPDE/NPD reference replicates",
            "Those replicates are still part of the reference distribution every observation \
             is scored against, so the NPDE and NPD of every subject they belong to are \
             computed against a reference mixed with undosed profiles.",
        )
    }

    fn message(&self, model: &CompiledModel, who: &str, consequence: &str) -> Option<String> {
        if self.crossed == 0 {
            return None;
        }
        let (domain, ode_fn) = absorption_flip_flop_wording();
        let confluent = absorption_confluent_clause(model);
        Some(format!(
            "W_SIMULATED_FLIP_FLOP: {k} of {n} {who} dosed before one of \
             their observations were evaluated at an η inside the flip-flop regime \
             (disposition rate ≥ {domain}){confluent}, where the twin-less {model_name} \
             closed form has no solution and clamps its dose-driven concentration to zero. \
             None of their rows carries any contribution from the doses the subject was \
             given — by that clamp, or, for an individual whose absorption never reaches an \
             observation (a `lagtime` past it, or `f = 0`), because the dose never arrived. \
             {consequence} \
             Whether they read as a literal `ipred = 0` depends on what this model layers \
             on the closed form's output afterwards, so searching the output for a zero row \
             will not reliably find them. \
             Rewrite the model as an explicit ODE `{ode_fn}` model, which reroutes per \
             individual and is valid in both regimes.{decline}",
            k = self.crossed,
            n = self.total,
            model_name = model.pk_model.canonical_name(),
            decline = twin_decline_clause(model),
        ))
    }
}

/// The refusal `simulate_with_uncertainty_diag` returns when **every** one of its `n > 0`
/// draws was skipped (#1485): an empty `Ok` would read as a run that produced nothing to
/// report. Carries the IG flip-flop code (transit has none, #3258) and the first draw's own reason.
pub(crate) fn all_uncertainty_draws_skipped_diags(n: usize, first_reason: &str) -> Vec<Diagnostic> {
    let code = "E_IG_FLIP_FLOP";
    vec![Diagnostic::error(
        code,
        format!(
            "all {n} uncertainty draws landed in the flip-flop regime and none could be \
             simulated, although the point estimate is in-domain — the parameter uncertainty \
             reaches far past the closed form's convergence domain. First draw: {first_reason}"
        ),
    )]
}

/// The endpoint kind `check_profiled_levels` refuses, by name, or `None` when every
/// endpoint is one the profile solve scores (Gaussian, binary, #2111). An exhaustive match,
/// so a new endpoint likelihood must be placed here before it compiles: an `if` chain over
/// `has_*` predicates would let it through silently. Time-to-event is named first, then
/// DTMM, then CTMM, when a model has several. Without the `survival` feature no such
/// endpoint parses.
#[cfg(not(feature = "survival"))]
fn profile_refused_endpoint(_model: &CompiledModel) -> Option<&'static str> {
    None
}

#[cfg(feature = "survival")]
fn profile_refused_endpoint(model: &CompiledModel) -> Option<&'static str> {
    use crate::types::EndpointLikelihood as E;
    let rank = |e: &E| -> Option<(u8, &'static str)> {
        match e {
            E::Gaussian(_) | E::Binary { .. } => None,
            E::Tte { .. } => Some((0, "time-to-event")),
            E::Count { .. } => Some((1, "count")),
            #[cfg(feature = "markov")]
            E::Dtmm { .. } => Some((1, "Markov (DTMM)")),
            #[cfg(feature = "markov")]
            E::Ctmm { .. } => Some((2, "Markov (CTMM)")),
        }
    };
    model.endpoints.values().filter_map(rank).min_by_key(|&(r, _)| r).map(|(_, kind)| kind)
}

/// The estimation half of `E_PROFILE_SCOPE` (#1065): what a `profile`d θ level block
/// can be fitted with. The profile solve minimises the fit's own objective — FOCE, FOCEI,
/// or the quadrature marginal of a `laplace` / `focei` stage at any `n_agq` (#2107) — with
/// a Newton step, so it needs one of those, Gaussian or binary rows (#2111), and a
/// residual variance that does not read the prediction. A grid too large to evaluate is
/// `E_AGQ_GRID_TOO_LARGE`'s, raised for every quadrature fit, profiled or not. Each refusal names the block and what it saw; none
/// falls back to fitting the levels another way, since the user asked for `profile`.
///
/// The declaration half (bounds, `FIX`, a single θ) and the route
/// (`E_PROFILE_NOT_LINEAR`) are the parser's.
pub(crate) fn check_profiled_levels(
    model: &CompiledModel, options: &FitOptions,
) -> Vec<Diagnostic> {
    let blocks: Vec<&str> = model
        .indiv_param_partials
        .theta_blocks()
        .decls()
        .iter()
        .filter(|d| d.profiled)
        .map(|d| d.name.as_str())
        .collect();
    let subject = match blocks.as_slice() {
        [] => return Vec::new(),
        [one] => format!("theta {one}[...] is"),
        [init @ .., last] => format!(
            "theta {} and {last}[...] are",
            init.iter().map(|b| format!("{b}[...]")).collect::<Vec<_>>().join(", ")
        ),
    };
    const REMOVE: &str = "Remove `profile` to estimate the levels as ordinary θ.";
    let refuse = |what: String, fix: &str| {
        Diagnostic::error("E_PROFILE_SCOPE", format!("{subject} `profile`d, {what} {fix}"))
            .with_block("parameters")
    };
    let mut out = Vec::new();
    for m in options.method_chain() {
        if !matches!(
            m,
            EstimationMethod::Foce | EstimationMethod::FoceI | EstimationMethod::Laplace
        ) {
            out.push(refuse(
                format!(
                    "which only `foce`, `focei` and `laplace` estimate; this fit runs `{}`.",
                    m.label()
                ),
                REMOVE,
            ));
        }
    }
    // A binary endpoint is in scope (#2111): its rows are scored by the Laplace form under
    // every method here, the predictor reads the block through its implicit logit link,
    // and the linked solve takes the exact Newton matrix. `has_discrete` and
    // `has_non_gaussian` are true of a binary endpoint too, so each refused kind is named
    // by its own variant.
    if let Some(kind) = profile_refused_endpoint(model) {
        out.push(refuse(
            format!(
                "which scores Gaussian and binary rows only; this model has a {kind} endpoint."
            ),
            REMOVE,
        ));
    }
    let models: Vec<ErrorModel> = match &model.error_spec {
        ErrorSpec::Single(em) => vec![*em],
        ErrorSpec::PerCmt(m) | ErrorSpec::Selected { endpoints: m, .. } => {
            m.values().map(|e| e.error_model).collect()
        }
    };
    if let Some(em) = models.iter().find(|e| !matches!(e, ErrorModel::Additive)) {
        let name = match em {
            ErrorModel::Proportional => "proportional (or power)",
            ErrorModel::LogCombined => "log_combined",
            _ => "combined",
        };
        out.push(refuse(
            format!(
                "which needs an additive residual error; this model's is {name}, whose \
                 variance reads the prediction."
            ),
            REMOVE,
        ));
    }
    if model.log_transform {
        out.push(refuse(
            "which needs an additive residual error on the data's own scale; this model \
             transforms both sides by a log, so the levels enter through `log(...)`."
                .to_string(),
            REMOVE,
        ));
    }
    if model.bloq_in_force() == crate::types::BloqMethod::M3 {
        out.push(refuse(
            "which scores each Gaussian row by its density; this fit scores censored rows \
             by M3, a normal-tail probability."
                .to_string(),
            REMOVE,
        ));
    }
    // A `correlation … by` line is not refused (#2110): the solve differences
    // `subject_nll`, whose marginal builds `C̃ = HΣ_bHᵀ + R` with the line's dense `R`, so
    // its Newton matrix and gradient read the objective's own covariance. The line's own
    // refusals (`E_RESIDUAL_CORRELATION_CONFOUNDED_KAPPA`, the grouping codes) are data
    // checks, which `fit()` runs before this one.
    for (present, what) in [
        (model.mixture.is_some(), "a `[mixture]`"),
        (model.is_sde(), "a `[diffusion]` block"),
        (model.frem_config.is_some(), "a FREM covariate model"),
    ] {
        if present {
            out.push(refuse(format!("which does not yet combine with {what}."), REMOVE));
        }
    }
    // Every `covariance_method` is computed on a profiled fit (#2108): `r` as the profile
    // Schur complement, `s` and `rsr` from the unprofiled scores, so none is refused.
    // The profiled outer loop (`estimation::profile`) is an NLopt run over the structural
    // parameters. It has no trust-region or MMA arm, no global pre-search, and no prior
    // penalty, so each of those is refused rather than silently not applied.
    if matches!(options.optimizer, Optimizer::TrustRegion | Optimizer::Mma) {
        out.push(refuse(
            format!(
                "whose outer loop runs `auto`, `bobyqa`, `slsqp` or an L-BFGS; this fit asks \
                 for `optimizer = {}`.",
                options.optimizer.label()
            ),
            "Choose one of those, or remove `profile`.",
        ));
    }
    if options.global_search {
        out.push(refuse(
            "which does not yet run a `global_search` pre-search.".to_string(),
            "Set `global_search = false`, or remove `profile`.",
        ));
    }
    if !model.priors.is_empty() {
        out.push(refuse(
            "which does not yet combine with a parameter prior.".to_string(),
            "Remove the prior, or remove `profile`.",
        ));
    }
    out
}

/// `W_LIKELIHOOD_NOT_SMOOTH`: a random effect moves a jump or a kink of the likelihood
/// ([`CompiledModel::not_smooth`]) and the last stage that estimates assumes a smooth one. FOCE,
/// FOCEI, Laplace at any `n_agq`, Gauss-Newton and VI do; after SAEM, IMP or IMPMAP only the
/// standard errors do, and only a jump is reported there. Of a trailing `agq_eval_only` stage
/// only its OFV is in doubt. One warning per fit.
pub(crate) fn check_smooth_likelihood(
    model: &CompiledModel, population: &Population, options: &FitOptions,
) -> Option<Diagnostic> {
    use EstimationMethod::{Foce, FoceGn, FoceGnHybrid, FoceI, Imp, Impmap, Laplace, Saem, Vi};
    let found = model.not_smooth(&population.subjects)?;
    use crate::types::DoseAttr;
    let what = match &found.parameter {
        Some((d, DoseAttr::Duration)) => {
            format!("the duration {d} of an infusion or a zero-order input")
        }
        Some((r, DoseAttr::Rate)) => format!("the rate {r} of an infusion"),
        Some((lag, _)) if found.jumps => format!("the lag time {lag} of a bolus dose"),
        Some((lag, _)) => format!("the lag time {lag} of an absorbed or infused dose"),
        None => "a condition or a rounding".to_string(),
    };
    let others = if found.others { ", among others" } else { "" };
    let (does, off, advice) = if found.jumps {
        ("jumps", "far off", "Use method = saem, and score with imp.")
    } else {
        ("has a kink", "off", "Compare with method = saem, scored with imp.")
    };
    // The stage whose estimates are reported, and what it says of them.
    let last = options.method_chain().last().copied();
    let estimates = options.covariance_stage().filter(|_| !options.evaluation_only_chain());
    let mut rest = Vec::new();
    if let Some(m) = estimates {
        let method = m.label();
        match m {
            Foce | FoceI | FoceGn | FoceGnHybrid | Laplace | Vi => {
                let ofv = if last == estimates && m != Vi { ", the OFV" } else { "" };
                rest.push(format!(
                    "{method} assumes a smooth likelihood: the estimates{ofv} and the standard \
                     errors can be {off}. {advice}"
                ));
            }
            Saem | Imp | Impmap if found.jumps && options.run_covariance_step => {
                rest.push(format!(
                    "The estimates of {method} allow for that, its standard errors do not: they \
                     come from a FOCEI or Laplace objective, which assumes a smooth likelihood, \
                     and can be far off."
                ));
            }
            _ => {}
        }
    }
    if last == Some(Laplace) && options.agq_eval_only {
        rest.push(format!(
            "The OFV is evaluated by {}, which assumes a smooth likelihood, and can be {off}: \
             score with imp.",
            Laplace.label()
        ));
    }
    if rest.is_empty() {
        return None;
    }
    let verb = if found.effects.len() == 1 { "moves" } else { "move" };
    let message = format!(
        "W_LIKELIHOOD_NOT_SMOOTH: {} {verb} {what}{others}, so the likelihood {does}. {}",
        found.effects.join(", "),
        rest.join(" ")
    );
    Some(Diagnostic::warning("W_LIKELIHOOD_NOT_SMOOTH", message).with_block("fit_options"))
}

/// `W_FOCEI_M3_PREDICTION_DEPENDENT_VARIANCE` (#2647): a fit under `bloq_method = m3` and a
/// residual variance that depends on the prediction reports a number from the FOCEI `H̃`.
/// `H̃` weights a censored row by its observed curvature, which turns negative once the
/// prediction is above the LLOQ, so the FOCEI marginal is too wide. Two cases:
/// - the estimates come from it (`focei`, or `gn`/`gn_hybrid` with interaction): ω² is
///   biased up and the OFV down. `focei` with `n_agq > 1` counts: its grid is anchored on the
///   same `H̃` (`HessianAnchor::GaussNewton`), and its error there is unmeasured;
/// - SAEM's estimates do not use it, but under `saem_ofv = focei` with interaction its
///   reported OFV is that marginal (`api::fit`'s `saem_ofv` readout), so only the OFV is low.
///
/// Under additive error the censored curvature stays positive. Laplace and AGQ anchor on
/// the exact Hessian.
fn check_focei_m3_prediction_dependent_variance(
    model: &CompiledModel, options: &FitOptions,
) -> Option<Diagnostic> {
    if model.bloq_in_force() != crate::types::BloqMethod::M3 || !model.has_f_dependent_variance() {
        return None;
    }
    let stage = options.covariance_stage()?;
    // The flag that stage runs with, as the stage loop resolves it (#1710).
    let interaction = crate::types::interaction_for(stage, options.interaction);
    let message = match stage {
        EstimationMethod::FoceI => FOCEI_M3_ESTIMATES,
        EstimationMethod::FoceGn | EstimationMethod::FoceGnHybrid if interaction => {
            FOCEI_M3_ESTIMATES
        }
        // `saem_ofv` is read only when SAEM is the chain's last stage (no evaluator after it).
        EstimationMethod::Saem
            if options.method_chain().last() == Some(&EstimationMethod::Saem)
                && options.saem_ofv == crate::types::SaemOfv::Focei
                && interaction =>
        {
            FOCEI_M3_SAEM_OFV
        }
        _ => return None,
    };
    Some(
        Diagnostic::warning("W_FOCEI_M3_PREDICTION_DEPENDENT_VARIANCE", message)
            .with_block("fit_options"),
    )
}

const FOCEI_M3_ESTIMATES: &str = "bloq_method = m3 under the FOCEI objective with a residual \
     variance that depends on the prediction (proportional or combined error) biases omega \
     upward and the OFV downward: a censored row whose prediction is above the LLOQ \
     subtracts curvature from the inner Hessian (#2647). For M3 with this error model use \
     adaptive quadrature (method = laplace with n_agq > 1); plain method = laplace fixes \
     the OFV but can underestimate omega on sparse designs.";

const FOCEI_M3_SAEM_OFV: &str = "saem_ofv = focei under bloq_method = m3 with a residual \
     variance that depends on the prediction (proportional or combined error) reports an OFV \
     biased downward; the SAEM estimates are not affected: a censored row whose prediction \
     is above the LLOQ subtracts curvature from the inner Hessian (#2647). Use \
     saem_ofv = agq or saem_ofv = imp for an OFV to compare.";

/// Model + estimation-option *compatibility* checks that don't depend on data:
/// estimation method vs an SDE (`[diffusion]`) model, IMP chain placement, and
/// optimizer vs IOV. These mirror the guards at the top of `fit_inner`, so a
/// clean `ferx check` and a `fit()` agree on which method/model combinations are
/// rejected (rather than reporting `valid: true` and then failing at fit time).
/// `fit_inner` consumes these via [`first_error`](crate::diagnostics::first_error); message text is identical to
/// the historical inline guards. Check order matches `fit_inner` so the first
/// error is unchanged.
pub fn check_model_options(model: &CompiledModel, options: &FitOptions) -> Vec<Diagnostic> {
    // #1824: the M3 gates below ask `bloq_in_force`, which `fit()` arms for its own call. A
    // standalone caller of this `pub fn` arms nothing, so arm `options.bloq_method` here —
    // inside `fit()` it is the same value, re-armed and restored on return.
    let _bloq = crate::types::arm_bloq_override(options.bloq_method);
    let chain = options.method_chain();
    let mut diags = Vec::new();

    diags.extend(check_ode_method_linear(model, options));
    diags.extend(check_profiled_levels(model, options));
    // `fit()` refuses these two inline, before this list, so they change no first error of
    // its; listed here so `ferx check` reports what `fit()` refuses (#1788).
    diags.extend(check_ltbs_model(model));
    diags.extend(check_iiv_on_ruv(model, options));
    diags.extend(check_iov_frem(model, options));

    // A fixed-effects-only model (`n_eta = 0`, #989 / #1007) has no latent variable, so every
    // estimator whose objective *is* an integral over η degenerates. SAEM's E-step is empty: it runs,
    // reports `converged`, and lands slightly off the optimum (−269.5986 vs −269.6370 on the
    // `one_cpt_iv` zero-Ω anchor) because the SA gain sequence stops short; the other three collapse to
    // the observation likelihood FOCE/FOCEI already minimise exactly.
    //
    // Membership is `EstimationMethod::requires_random_effects`, the predicate the run-time guards ask
    // (#1050), applied to the chain itself (never a separate method list). Only the prose is per method:
    // `saem` keeps `E_SAEM_NO_RANDOM_EFFECTS` (stable since #1002, tooling may match it) and every other
    // member shares `E_METHOD_NO_RANDOM_EFFECTS`; the surrounding message is byte-identical to the
    // historical inline guards. Each method is reported once, at its first stage.
    //
    // The run-time guards (`importance_sampling.rs`, `impmap.rs`, `bayes.rs`, `saem.rs`) stay as the
    // backstop for callers that bypass this check; rejecting here also makes `ferx check` catch it and a
    // `method = [focei, imp]` chain fail before the FOCEI stage runs. It also fail-fasts an
    // `imp_eval_only` chain whose IMP failure was previously downgraded to a warning: an IMP objective at
    // n_eta = 0 is a spec contradiction.
    if model.n_eta == 0 {
        let mut seen: Vec<EstimationMethod> = Vec::new();
        for &method in &chain {
            if !method.requires_random_effects() || seen.contains(&method) {
                continue;
            }
            seen.push(method);
            let (code, why) = match method {
                EstimationMethod::Saem => (
                    "E_SAEM_NO_RANDOM_EFFECTS",
                    "SAEM is an EM over the random effects, so with none declared its \
                     E-step is empty and it only approaches the objective that FOCE/FOCEI \
                     minimise exactly.",
                ),
                _ => (
                    "E_METHOD_NO_RANDOM_EFFECTS",
                    "With no random effects the marginal likelihood is just the \
                     observation likelihood, which FOCE/FOCEI minimise exactly.",
                ),
            };
            let name = method.label().to_ascii_lowercase();
            // A model whose ηs were all `0 FIX` placeholders lost them at parse (#3381): say so.
            let placeholders = crate::types::dropped_zero_eta_note(model)
                .and_then(|note| note.split_once("omega ")?.1.split_once(" ~ 0 FIX"))
                .map(|(names, _)| {
                    format!(
                        " Its random effects were all `omega ... ~ 0 FIX` placeholders ({names}), \
                         removed from the model (W_ZERO_FIX_ETA_DROPPED): declare an estimated \
                         omega to use method = {name}."
                    )
                })
                .unwrap_or_default();
            diags.push(
                Diagnostic::error(
                    code,
                    format!(
                        "method = {name} requires at least one random effect \
                         (n_eta = 0). {why} Use method = foce, focei, or laplace \
                         for a fixed-effects-only (naive-pooled) model.{placeholders}"
                    ),
                )
                .with_block("fit_options"),
            );
        }
    }

    // Pure Gauss-Newton at n_eta = 0 (#1006) is start-sensitive rather than invalid: with no inner EBE
    // loop to absorb a poor `sigma` start, the BHHH outer-product Hessian over-estimates curvature far
    // from the optimum and the LM-damped step can collapse (on `one_cpt_iv_pooled` it stops 8940 OFV
    // units short, reporting only `Converged: NO`). A warning, not an error: `gn` does reach the optimum
    // from a good start. Exempt whenever a later stage re-optimises the GN result (`gn_hybrid`, or a
    // hand-written `method = [gn, focei]`), hence `is_last_estimating_stage` rather than a bare
    // `chain.contains`. An unconverged pure-GN run at n_eta = 0 also pushes a post-fit warning
    // (`gauss_newton.rs`) under the same rule. `eval_only` mirrors `fit()`'s construction: methods
    // running as pure likelihood evaluators cede "last estimating stage" to the estimator before them;
    // `laplace` joins `imp` because `agq_eval_only` makes it an evaluator the same way.
    let mut eval_only: Vec<EstimationMethod> = Vec::new();
    if options.imp_eval_only {
        eval_only.push(EstimationMethod::Imp);
    }
    if options.agq_eval_only {
        eval_only.push(EstimationMethod::Laplace);
    }
    if model.n_eta == 0
        && chain
            .iter()
            .rposition(|&m| m == EstimationMethod::FoceGn)
            .is_some_and(|idx| crate::types::is_last_estimating_stage(&chain, idx, &eval_only))
    {
        diags.push(
            Diagnostic::warning(
                "W_GN_NO_RANDOM_EFFECTS",
                "method = gn on a model with no random effects (n_eta = 0) is \
                 start-sensitive: without an inner EBE loop to absorb a poor start, \
                 the BHHH step can collapse far from the optimum and return a badly \
                 wrong result with no diagnostic beyond Converged: NO. Prefer \
                 method = gn_hybrid or focei for a fixed-effects-only model, or \
                 improve the sigma start.",
            )
            .with_block("fit_options"),
        );
    }

    if let Some(d) = check_focei_m3_prediction_dependent_variance(model, options) {
        diags.push(d);
    }

    // VI's scope limits are about the *objective*, not the gradient: its data term
    // is the fixed-η observation NLL, which omits non-Gaussian endpoint rows and
    // has no κ channel. Both would be silently wrong rather than merely slow, so
    // they are refused up front rather than caught at run time.
    if chain.iter().any(|&m| m == EstimationMethod::Vi) {
        if let Some(reason) = crate::estimation::vi::unsupported_data_term_reason(model) {
            diags.push(
                Diagnostic::error("E_VI_MODEL_UNSUPPORTED", &reason).with_block("fit_options"),
            );
        }
        if model.is_sde() {
            diags.push(
                Diagnostic::error(
                    "E_VI_MODEL_UNSUPPORTED",
                    "method = vi is not compatible with a [diffusion] block: the EKF \
                     likelihood is not the fixed-eta observation NLL that VI's data term \
                     evaluates. Use method = foce or method = focei.",
                )
                .with_block("fit_options"),
            );
        }
        // `n_agq` is a *chain* option, not a per-stage one, so a chain that pairs VI
        // with a quadrature stage — the documented `method = [vi, laplace]`,
        // `agq_eval_only = true` readout, which turns VI's ELBO lower bound into a real
        // −2 log L — legitimately carries `n_agq > 1`: the grid belongs to the Laplace
        // stage, and VI ignores it. Reject only when *no* stage consumes it, i.e. when
        // the user has set `n_agq` on a VI-only chain and would otherwise believe it did
        // something. `focei` consumes `n_agq > 1` as the Gauss-Newton-anchored quadrature;
        // `laplace` consumes it at any `n_agq`.
        let consumes_n_agq =
            chain.iter().any(|&m| matches!(m, EstimationMethod::Laplace | EstimationMethod::FoceI));
        if options.n_agq > 1 && !consumes_n_agq {
            diags.push(
                Diagnostic::error(
                    "E_VI_NAGQ_UNSUPPORTED",
                    "n_agq applies to method = laplace / focei quadrature, not to method = vi, \
                     which integrates over its variational posterior rather than a \
                     Gauss-Hermite grid. Remove n_agq, or chain `method = [vi, laplace]`.",
                )
                .with_block("fit_options"),
            );
        }
        // `vi_kl = mc` + `vi_omega_update = adam` is the *only* combination in which
        // nothing anchors Ω: the closed form is gone, and the gradient replacing it is
        // now sampled rather than exact. Each option alone is fine — with `adam` under
        // the analytic KL, ∂KL/∂Ω is exact; with `mc` under the closed form, Ω never
        // enters the stochastic optimization at all. Together they reproduce precisely
        // the setup whose Ω instability Janssen et al. report (their Fig. 3), so it is
        // worth saying so rather than letting a user rediscover it. A warning and not
        // an error: reproducing the published behaviour is a legitimate thing to ask
        // for, and it is the reason both options exist.
        if options.vi_kl == crate::types::ViKl::Mc
            && options.vi_omega_update == crate::types::ViOmegaUpdate::Adam
        {
            diags.push(
                Diagnostic::warning(
                    "W_VI_OMEGA_UNANCHORED",
                    "vi_kl = mc with vi_omega_update = adam leaves Omega driven entirely by a \
                     Monte-Carlo gradient: the closed-form maximizer is disabled and the \
                     gradient that replaces it is now sampled rather than exact. This is the \
                     configuration Janssen et al. (2024) report Omega fluctuating badly in. \
                     Expect a noisy Omega trace and possible non-convergence. Keep \
                     vi_omega_update = closed_form (still exact in expectation under a sampled \
                     KL), or raise vi_mc_samples substantially.",
                )
                .with_block("fit_options"),
            );
        }
    }

    // SDE ([diffusion]) is incompatible with SAEM, with the Gauss-Newton
    // methods, and with the analytic-sensitivity gradient path (EKF estimation
    // requires FD-FOCE/FOCEI).
    if model.is_sde() {
        if chain.iter().any(|&m| m == EstimationMethod::Saem) {
            diags.push(
                Diagnostic::error(
                    "E_SDE_INCOMPATIBLE",
                    "method = saem is not compatible with a [diffusion] block. \
                     SDE / EKF estimation requires FOCE or FOCEI. Use method = foce or method = focei.",
                )
                .with_block("fit_options"),
            );
        }
        if chain
            .iter()
            .any(|&m| matches!(m, EstimationMethod::FoceGn | EstimationMethod::FoceGnHybrid))
        {
            diags.push(
                Diagnostic::error(
                    "E_SDE_INCOMPATIBLE",
                    "SDE ([diffusion]) is not supported with method = gn or gn_hybrid. \
                     Use method = foce or method = focei.",
                )
                .with_block("fit_options"),
            );
        }
        if chain.iter().any(|&m| m == EstimationMethod::Impmap) {
            diags.push(
                Diagnostic::error(
                    "E_SDE_INCOMPATIBLE",
                    "method = impmap is not compatible with a [diffusion] block. \
                     The EKF process-noise variance is not threaded through the IMPMAP \
                     importance-sampling likelihood. Use method = foce or method = focei.",
                )
                .with_block("fit_options"),
            );
        }
        // The filter reads one parameter set per subject (#1285): an occasion's κ would reach
        // no prediction it scores.
        if model.n_kappa > 0 {
            diags.push(
                Diagnostic::error(
                    "E_SDE_INCOMPATIBLE",
                    "inter-occasion variability (`kappa` parameters) is not supported with a \
                     [diffusion] block: the extended Kalman filter reads one parameter set per \
                     subject, so a kappa would move no prediction it scores. Remove the kappa \
                     terms or the [diffusion] block.",
                )
                .with_block("parameters"),
            );
        }
        // The filter assimilates Gaussian records only (#1285): an M3 row is a censoring
        // event the state is not conditioned on, and a FREM pseudo-observation is scored
        // against its own `θ + η` prediction, not the filter's state. Either would make the
        // product of the rows something other than the state-space likelihood.
        if matches!(model.bloq_in_force(), crate::types::BloqMethod::M3) {
            diags.push(
                Diagnostic::error(
                    "E_SDE_INCOMPATIBLE",
                    "bloq_method = m3 is not supported with a [diffusion] block: the extended \
                     Kalman filter does not condition its state on a censored record, so the \
                     objective would not be the state-space likelihood. Use bloq_method = drop \
                     (or remove the [diffusion] block).",
                )
                .with_block("fit_options"),
            );
        }
        if model.frem_config.is_some() {
            diags.push(Diagnostic::error(
                "E_SDE_INCOMPATIBLE",
                "a FREM covariate model is not supported with a [diffusion] block: the \
                 extended Kalman filter's predictions replace the model's, and the FREM \
                 covariate rows are not states of the filter. Remove the FREM covariates or \
                 the [diffusion] block.",
            ));
        }
        // `gradient_method = ad` is rejected unconditionally below (E_AD_RETIRED),
        // so it needs no SDE-specific case here.
    }

    // Binary / categorical (#760) endpoint compatibility. FOCEI (default), SAEM, and IMP
    // are supported, with IOV too (the outer FOCE-IOV objective scores the term over its BSV
    // block, as the inner one does); the Gauss-Newton gradient is Gaussian-specific (plan
    // §13), so that one is rejected fail-loud rather than silently mis-fit.
    if model.has_binary() {
        if chain
            .iter()
            .any(|&m| matches!(m, EstimationMethod::FoceGn | EstimationMethod::FoceGnHybrid))
        {
            diags.push(
                Diagnostic::error(
                    "E_BINARY_GN_UNSUPPORTED",
                    "method = gn / gn_hybrid is not supported with a [binary_model] endpoint. \
                     The Gauss-Newton gradient is built from the Gaussian residual structure and \
                     ignores the logistic likelihood, so it would not move the parameters. Use \
                     method = focei (default), saem, or imp.",
                )
                .with_block("fit_options"),
            );
        }
    }

    // Count (#2877): the same Gauss-Newton gap as binary.
    if model.has_count()
        && chain
            .iter()
            .any(|&m| matches!(m, EstimationMethod::FoceGn | EstimationMethod::FoceGnHybrid))
    {
        diags.push(
            Diagnostic::error(
                "E_COUNT_GN_UNSUPPORTED",
                "method = gn / gn_hybrid is not supported with a [count_model] endpoint. The \
                 Gauss-Newton gradient is built from the Gaussian residual structure and ignores \
                 the count likelihood. Use method = focei (default), saem, or imp.",
            )
            .with_block("fit_options"),
        );
    }

    // CTMM (#759) endpoint compatibility — same shape as the binary case above. FOCEI
    // (default), SAEM, and IMP are supported; the Gauss-Newton gradient is Gaussian-
    // specific, and IOV is not folded into the outer FOCE-IOV objective (the generator
    // is built with BSV-only η). Reject both fail-loud rather than silently mis-fit.
    // DTMM (#2473) has the same two gaps, with the same codes.
    #[cfg(feature = "markov")]
    if model.has_dtmm() {
        if chain
            .iter()
            .any(|&m| matches!(m, EstimationMethod::FoceGn | EstimationMethod::FoceGnHybrid))
        {
            diags.push(
                Diagnostic::error(
                    "E_CTMM_GN_UNSUPPORTED",
                    "method = gn / gn_hybrid is not supported with a [markov_model] \
                     `type = dtmm` endpoint. The Gauss-Newton gradient is built from the Gaussian \
                     residual structure and ignores the Markov transition likelihood, so it would \
                     not move the parameters. Use method = focei (default), saem, or imp.",
                )
                .with_block("fit_options"),
            );
        }
        if model.n_kappa > 0 {
            diags.push(
                Diagnostic::error(
                    "E_CTMM_IOV_UNSUPPORTED",
                    "a [markov_model] `type = dtmm` endpoint is not yet supported together with \
                     inter-occasion variability ([iov] / κ): its transition probabilities are \
                     evaluated with per-subject (BSV) η only, so κ would be ignored. Fit the DTMM \
                     endpoint without [iov] for now.",
                )
                .with_block("fit_options"),
            );
        }
    }
    #[cfg(feature = "markov")]
    if model.has_ctmm() {
        if chain
            .iter()
            .any(|&m| matches!(m, EstimationMethod::FoceGn | EstimationMethod::FoceGnHybrid))
        {
            diags.push(
                Diagnostic::error(
                    "E_CTMM_GN_UNSUPPORTED",
                    "method = gn / gn_hybrid is not supported with a [markov_model] (CTMM) \
                     endpoint. The Gauss-Newton gradient is built from the Gaussian residual \
                     structure and ignores the Markov transition likelihood, so it would not move \
                     the parameters. Use method = focei (default), saem, or imp.",
                )
                .with_block("fit_options"),
            );
        }
        if model.n_kappa > 0 {
            diags.push(
                Diagnostic::error(
                    "E_CTMM_IOV_UNSUPPORTED",
                    "a [markov_model] (CTMM) endpoint is not yet supported together with \
                     inter-occasion variability ([iov] / κ): the generator is built with \
                     per-subject (BSV) η only, so κ would be ignored. Fit the CTMM endpoint \
                     without [iov] for now.",
                )
                .with_block("fit_options"),
            );
        }
    }

    // IMP / IMPMAP estimate IOV (#2301), but their mixture E-step (`run_mcem_mixture`)
    // does not: it refuses κ at runtime, possibly after an earlier chain stage has run.
    // Surface that here so `ferx check` rejects the model up front.
    if model.mixture.is_some()
        && model.n_kappa > 0
        && chain.iter().any(|&m| matches!(m, EstimationMethod::Imp | EstimationMethod::Impmap))
    {
        diags.push(
            Diagnostic::error(
                "E_IMP_MIXTURE_IOV_UNSUPPORTED",
                "method = imp / impmap does not yet support a [mixture] model with \
                 inter-occasion variability (κ / [iov]). Use method = saem or \
                 method = focei for this model.",
            )
            .with_block("fit_options"),
        );
    }

    // Nested levels (#1082) are integrated by the FOCE / FOCEI marginal, by Laplace and the
    // quadrature, and by SAEM, which draws the random effects; every other estimator is enabled
    // later, with its own anchor.
    if model.has_nested_levels() {
        let refused = chain
            .iter()
            .find(|&&m| {
                use EstimationMethod::{Foce, FoceI, Laplace, Saem};
                !matches!(m, Foce | FoceI | Laplace | Saem)
            })
            .map(|m| format!("method = {}", m.label().to_lowercase()))
            .or_else(|| {
                let other = beside_rows(&chain)?;
                let what = match (&model.mixture, &model.frem_config) {
                    (Some(_), _) => "a [mixture] block",
                    (_, Some(_)) => "FREM",
                    _ => return None,
                };
                Some(format!("{what} under method = {}", other.label().to_lowercase()))
            });
        if let Some(what) = refused {
            diags.push(
                Diagnostic::error(
                    "E_NESTED_LEVEL_METHOD_UNSUPPORTED",
                    format!(
                        "{what} is not yet supported on a model with nested levels (more than \
                         one `level`). Fit it with method = focei, laplace, foce or saem."
                    ),
                )
                .with_block("fit_options"),
            );
        }
        // A fit-time occasion rule (review r1 #1): `[fit_options]` is refused at parse
        // time, but `FitOptions::iov_occasion` reaches `fit()` without the file, and a
        // derived rule would overwrite the level cells.
        if options.iov_occasion != IovOccasionRule::Column {
            let first = model.nested_levels().map(|l| l.levels[0].name.clone()).unwrap_or_default();
            diags.push(
                Diagnostic::error(
                    "E_LEVEL_MIXED_WITH_IOV_COLUMN",
                    format!(
                        "the fit options set `iov_occasion` on a model that declares `level \
                         {first}`. The levels already define the groups; leave `iov_occasion` \
                         at its default (`column`)."
                    ),
                )
                .with_block("fit_options"),
            );
        }
    }

    // Rust callers bypass the parser's lower bound. Zero must not disable FOCEI
    // quadrature or be silently coerced to one-node Laplace by agq_nodes(). Refused under
    // every method, not only the two that read it: every fit records `n_agq` in its
    // `scoring_settings`, and a `.fitrx` holding a 0 there does not load (#1770).
    if options.n_agq == 0 {
        diags.push(
            Diagnostic::error(
                "E_AGQ_NODES_ZERO",
                "n_agq must be at least 1; use n_agq = 1 for plain FOCEI or one-node Laplace.",
            )
            .with_block("fit_options"),
        );
    }

    // `sir_df` below 1 runs (`ChiSquared` takes any `nu > 0`) and is recorded in a
    // `sir.settings` the `.fitrx` reader refuses (#1770). Refused here wherever SIR can
    // run, with the code and text `run_sir` refuses it with: the in-fit SIR would
    // otherwise only report it as a `SIR failed:` warning after the whole fit.
    if options.sir || options.covariance_fallback == crate::types::CovarianceFallback::Sir {
        if let Err(e) =
            crate::estimation::population_check::sir_df_in_domain("sir_df", options.sir_df)
        {
            diags.push(Diagnostic::error("E_SIR_OPTIONS", e.to_string()));
        }
    }

    // ── Quadrature: FOCEI + n_agq > 1 is the Gauss-Newton-anchored refinement (#251) ──────
    // The GN anchor's `H̃` comes from the adjoint (`exact_htilde`), so the
    // refinement is available only where the adjoint reaches — the same analytic scope
    // FOCEI's own outer gradient needs. Outside it (e.g. an ODE model without sensitivities,
    // or a pure-TTE endpoint), reject up front rather than fail deep in the objective.
    if chain.iter().any(|&m| matches!(m, EstimationMethod::FoceI))
        && options.n_agq > 1
        && !crate::estimation::gauss_hermite::analytic_score_supported(model)
    {
        diags.push(
            Diagnostic::error(
                "E_FOCEI_NAGQ_UNSUPPORTED",
                "method = focei with n_agq > 1 (the Gauss-Newton-anchored quadrature) needs a \
                 model in the analytic sensitivity scope. Use method = laplace with n_agq > 1 \
                 for the exact-anchor quadrature, which has no such restriction.",
            )
            .with_block("fit_options"),
        );
    }

    // ── AGQ / Laplace (#251) ──────────────────────────────────────────────────────────────
    // Laplace is the exact-anchor quadrature. At `n_agq = 1` its grid is a single point no
    // matter how many random effects there are, so the caps below never fire; at `n_agq > 1`
    // they bound the tensor grid.
    // Both quadrature methods hit these caps: `laplace` at any `n_agq`, and `focei` at
    // `n_agq > 1` (the Gauss-Newton-anchored quadrature — same `n_agq^d` tensor grid). The
    // block must fire for either, or a non-IOV FOCEI quadrature would skip the check-time
    // caps entirely (the runtime cap in `fit_inner` only fires under IOV) and build a
    // 100k+-node grid unchecked (#251 review #1).
    let laplace_stage = chain.iter().any(|&m| matches!(m, EstimationMethod::Laplace));
    let focei_quadrature =
        chain.iter().any(|&m| matches!(m, EstimationMethod::FoceI)) && options.n_agq > 1;
    // The per-dimension node cap below, for a chain no quadrature reads `n_agq` in: the
    // value goes unused but is recorded in `scoring_settings`, and a `.fitrx` holding one
    // past the cap does not load (#1770).
    if !(laplace_stage || focei_quadrature)
        && options.n_agq > crate::estimation::gauss_hermite::MAX_AGQ_NODES
    {
        diags.push(
            Diagnostic::error(
                "E_AGQ_NODES_TOO_LARGE",
                format!(
                    "n_agq = {} exceeds the {}-node per-dimension limit. No stage of this fit \
                     reads it; remove n_agq or set it within 1..={}.",
                    options.n_agq,
                    crate::estimation::gauss_hermite::MAX_AGQ_NODES,
                    crate::estimation::gauss_hermite::MAX_AGQ_NODES,
                ),
            )
            .with_block("fit_options"),
        );
    }
    if laplace_stage || focei_quadrature {
        // IOV is **supported**: the quadrature integrates over the stacked (η, κ₁..κ_K),
        // which is exactly what `individual_nll_iov` already scores. What IOV changes is the
        // *dimension* — and hence the tensor grid — not the method. The grid cap below is
        // what decides whether a given IOV model is tractable, and it is checked against the
        // stacked dimension in `fit_inner` (which, unlike this function, can see the
        // occasion count in the data).
        //
        // Name the quadrature method the user actually wrote.
        let label = if laplace_stage { "laplace" } else { "focei" };
        // The tensor rule costs `n_agq^d` full likelihood evaluations per subject per
        // outer iteration. Past the cap that is not "slow", it is a fit that will never
        // finish — so it is worth failing at check time, with the two levers spelled out.
        // Both quadrature methods use `n_agq` as the node count.
        let n_nodes = options.n_agq.max(1);
        // Per-dimension node cap. The parser (`apply_fit_option`) enforces this for
        // file-driven fits, but a `FitOptions` built directly against the Rust API
        // bypasses that path — so re-check here, alongside the grid cap, or an
        // out-of-range `n_agq` (e.g. 100 with a single η, which slips under the grid
        // cap) would reach `gauss_hermite` past the point Golub–Welsch stays accurate.
        if n_nodes > crate::estimation::gauss_hermite::MAX_AGQ_NODES {
            diags.push(
                Diagnostic::error(
                    "E_AGQ_NODES_TOO_LARGE",
                    format!(
                        "method = {label} with n_agq = {n_nodes} exceeds the {}-node per-dimension \
                         limit: beyond ~20 nodes the Golub–Welsch rule loses its extreme nodes to \
                         round-off and the marginal gains nothing. Lower n_agq (n_agq = 1 is the \
                         Laplace approximation, i.e. FOCEI-equivalent cost).",
                        crate::estimation::gauss_hermite::MAX_AGQ_NODES,
                    ),
                )
                .with_block("fit_options"),
            );
        }
        let grid = crate::estimation::agq::grid_size(n_nodes, model.n_eta);
        if grid > crate::estimation::agq::MAX_AGQ_GRID {
            diags.push(
                Diagnostic::error(
                    "E_AGQ_GRID_TOO_LARGE",
                    format!(
                        "method = {label} with n_agq = {n_nodes} and {} random effects needs a \
                         {n_nodes}^{} = {grid}-node tensor grid per subject per iteration, over \
                         the {} limit. Lower n_agq (n_agq = 1 is the Laplace approximation, i.e. \
                         FOCEI-equivalent cost), reduce the number of random effects, or use \
                         method = saem / imp, whose cost does not grow with the η dimension.",
                        model.n_eta,
                        model.n_eta,
                        crate::estimation::agq::MAX_AGQ_GRID,
                    ),
                )
                .with_block("fit_options"),
            );
        }
    }

    // ── Quadrature × trust_region: objective and gradient would disagree ──────────────────
    // A quadrature stage minimises the AGQ marginal. `optimize_nlopt` and `optimize_bfgs` go through
    // `population_gradient`, which branches on `agq_nodes()` to `agq::agq_population_gradient`; the
    // trust-region path has its own `Gradient` impl (`trust_region::FoceiProblem`) with no such branch
    // and returns the FOCE/Laplace closed form. That does not fail loudly: the outer loop would
    // converge, silently, to the wrong parameters (AGQ OFVs at the FOCE optimum; see
    // `FitOptions::agq_nodes`). Reject up front until the trust region routes the quadrature gradient
    // (and gets a BHHH Hessian from per-subject AGQ scores), #1047.
    if (laplace_stage || focei_quadrature) && options.optimizer == Optimizer::TrustRegion {
        let label = if laplace_stage { "laplace" } else { "focei" };
        diags.push(
            Diagnostic::error(
                "E_OPTIMIZER_AGQ",
                format!(
                    "optimizer = trust_region does not support the quadrature objective \
                     (method = {label}{}). Its gradient is the FOCE/Laplace closed form, so it \
                     would descend on a different function than the one being scored and \
                     converge silently to the FOCE optimum while reporting quadrature OFVs. \
                     Use optimizer = bobyqa, slsqp, lbfgs, nlopt_lbfgs, mma, or bfgs, which \
                     route the quadrature gradient.",
                    if focei_quadrature && !laplace_stage {
                        format!(" with n_agq = {}", options.n_agq)
                    } else {
                        String::new()
                    }
                ),
            )
            .with_block("fit_options"),
        );
    }

    // Explicit `gradient_method = ad`: the Enzyme autodiff path was retired; the exact
    // derivatives are the default. Reject it rather than silently running a different
    // method. `auto` and `fd` are unaffected.
    if options.gradient_method == crate::types::GradientMethod::Ad {
        diags.push(
            Diagnostic::error(
                "E_AD_RETIRED",
                "gradient_method = ad is no longer supported: the Enzyme automatic-differentiation \
                 path was retired, and exact derivatives are the default. Set \
                 gradient_method = auto (exact derivatives) or fd (finite differences).",
            )
            .with_block("fit_options"),
        );
    }

    // `gradient = fd` with `optimizer` left at `auto` moves **two** factors (#1381): `auto` resolves to
    // `nlopt_lbfgs` when the exact analytic outer gradient is available and `bobyqa` when only finite
    // differences are, so forcing the gradient also swaps the optimizer, the larger effect (on the
    // reporter's model the one-line change moved the OFV by 4.98, of which only 0.38 was the gradient
    // with BOBYQA pinned in both arms). The default is right (#490, ~10 FOCEI datasets); this says so
    // where the coupling bites. `FitResult.optimizer` records `"auto (bobyqa)"` and
    // `final_gradient_source` the effect (#1380), but only *afterwards*.
    //
    // Fires only when the coupling changed the pick. Both sides go through `resolve_outer_optimizer`
    // (what the outer loop resolves with), differing only in the analytic-gradient predicate: the live
    // one and the scope-only one `auto` would have used under `gradient = auto`. (Asking `resolve_auto`
    // directly missed the `outer_maxiter == 0` short-circuit.)
    //
    // Quiet on: a model out of the analytic scope anyway (ODE/PD, LTBS, TTE); a model above
    // `BOBYQA_MAX_DIM` (L-BFGS on an FD gradient either way); an evaluation-only (`maxiter = 0`) fit.
    // The gradient is read through `GradientMethod::effective`, not `model.gradient_method`, because
    // `validate_model_file` hands us the parser's model with `gradient = fd` still in the *options*.
    let effective_gradient = crate::types::GradientMethod::effective(model, options);
    if options.optimizer == Optimizer::Auto
        // The user's own `gradient = fd`, not an engine-forced one. An SDE model is
        // forced to `Fd` whatever was asked for; there is no user-side coupling to
        // report there, and this gate — read off `options`, where the counterfactual
        // below is read off the effective method — is what excludes it.
        && options.gradient_method == crate::types::GradientMethod::Fd
    {
        // The FOCE/FOCEI-family stages that actually reach the outer optimizer.
        // `laplace` is excluded because `fit()` overrides `auto` to `nlopt_lbfgs` for
        // it before the outer loop sees it (#317), so its optimizer does not move;
        // `saem`, `imp`/`impmap`, `bayes` and `vi` never run the outer optimizer at
        // all. `gn_hybrid` is included: its FOCEI polish routes through
        // `optimize_population_warm` → `optimize_population` with `auto` still live.
        let runs_outer = crate::estimation::outer_optimizer::runs_outer_optimizer(options)
            && chain.iter().any(|&m| {
                matches!(
                    m,
                    EstimationMethod::Foce
                        | EstimationMethod::FoceI
                        | EstimationMethod::FoceGnHybrid
                )
            });
        let has_mixture = model.default_params.mixture.is_some();
        let in_scope = crate::sens::provider::analytic_outer_gradient_in_scope(model);
        let resolve = |analytic: bool| {
            crate::estimation::outer_policy::resolve_outer_optimizer(
                Optimizer::Auto,
                model,
                has_mixture,
                analytic,
            )
            .0
        };
        let forced = resolve(in_scope && effective_gradient != crate::types::GradientMethod::Fd);
        let unforced = resolve(in_scope);
        if runs_outer && forced != unforced {
            diags.push(
                Diagnostic::warning(
                    "W_AUTO_OPTIMIZER_FOLLOWS_GRADIENT",
                    &format!(
                        "gradient = fd also changed the outer optimizer: with optimizer = auto \
                         left in place it resolved to {} rather than the {} this model would \
                         have used under gradient = auto, because auto picks the derivative-free \
                         optimizer when there is no exact analytic gradient to feed a \
                         gradient-based one. Two factors moved, not one — if you are comparing \
                         an fd arm against an auto arm, pin optimizer = {} in both so the \
                         difference you measure is the gradient.",
                        forced.label(),
                        unforced.label(),
                        forced.label(),
                    ),
                )
                .with_block("fit_options"),
            );
        }
    }

    diags.extend(residual_correlation_scope(model, &chain));

    // A `correlation` line is dense too, but it has its own scope check above and
    // the parser refuses it next to `block_sigma`, so what is left is block_sigma.
    if model.residual_is_dense() && model.residual_serial.is_none() {
        for &m in &chain {
            if !matches!(
                m,
                EstimationMethod::Foce
                    | EstimationMethod::FoceI
                    | EstimationMethod::Saem
                    | EstimationMethod::Imp
                    | EstimationMethod::Laplace
                    // VI's data term is `obs_nll_subject_grad`, whose non-IOV path already
                    // routes a dense `R` through the same full-FD fallback FOCE/SAEM use
                    // (`fixed_eta_gradient.rs`: `fd_all` when `residual_correlations` is
                    // non-empty), so the objective and its θ/σ gradient are correct here.
                    // Only the *closed-form* σ maximizer is unavailable, and
                    // `closed_form_sigma_support` already declines it with a recorded reason
                    // and falls back to Adam — which is what the option docs promise.
                    // block_sigma + IOV is refused for VI separately
                    // (`E_BLOCK_SIGMA_IOV_UNSUPPORTED`), so the IOV path is never reached.
                    | EstimationMethod::Vi
            ) {
                diags.push(
                    Diagnostic::error(
                        "E_BLOCK_SIGMA_METHOD_UNSUPPORTED",
                        "block_sigma correlated residual errors are currently supported for \
                         method = foce, focei, saem, imp, agq, laplace, and vi only. The gn / \
                         gn_hybrid Gauss-Newton paths still use diagonal residual-error \
                         derivatives.",
                    )
                    .with_block("fit_options"),
                );
                break;
            }
        }
        // #847: only FOCE/FOCEI estimate the `block_sigma` off-diagonal. A chain that runs one of those
        // *before* a stage that cannot (SAEM, IMP, IMPMAP, AGQ, Laplace, VI) hands that stage a rho it has
        // no channel to read: those estimators' data term (`obs_nll_subject_*`) sources rho from the frozen
        // `CompiledModel`, so they would score the *declared* correlation while reporting the estimated
        // one. Refuse rather than mis-score. `FIX` makes the two agree by construction; a non-estimating
        // stage placed *first* is fine (rho has not moved yet).
        // Which stages can move rho: packing is method-independent (rho is a free packed coordinate for
        // *every* outer-optimizer estimator), so this is the set that runs the outer optimizer at all.
        // `laplace` (and `focei` with `n_agq > 1`) reach it through AGQ's reconverged-FD fallback, which
        // differences every free coordinate including rho.
        let estimates_rho = |m: &EstimationMethod| {
            matches!(
                m,
                EstimationMethod::Foce | EstimationMethod::FoceI | EstimationMethod::Laplace
            )
        };
        // A correlation is free unless its FIX flag says otherwise. An empty flag
        // vector means the caller built `ModelParameters` by hand without them, in
        // which case `packed_fixed_mask`'s own `unwrap_or(false)` packs rho free —
        // so treat that as free here too rather than letting the two disagree.
        let rho_fixed = &model.default_params.residual_correlation_fixed;
        let free_rho = rho_fixed.iter().any(|&f| !f)
            || (rho_fixed.is_empty() && !model.residual_correlations.is_empty());
        if free_rho {
            if let Some(first) = chain.iter().position(estimates_rho) {
                if let Some(later) = chain.iter().skip(first + 1).find(|m| !estimates_rho(m)) {
                    diags.push(
                        Diagnostic::error(
                            "E_BLOCK_SIGMA_CHAIN_UNSUPPORTED",
                            format!(
                                "method = {:?} follows an estimator that estimates the \
                                 block_sigma off-diagonal, but it cannot read the estimated \
                                 correlation and would score the declared one instead. Add FIX \
                                 to the block_sigma declaration to hold the correlation for the \
                                 whole chain, put the non-estimating stage first, or drop it.",
                                later
                            ),
                        )
                        .with_block("fit_options"),
                    );
                }
            }
        }
        // FOCEI and Laplace score the rows `R` does not hold beside it; the other methods'
        // data terms do not.
        let beside_rows = beside_rows(&chain).is_none();
        if matches!(model.bloq_in_force(), BloqMethod::M3) && !beside_rows {
            diags.push(
                Diagnostic::error(
                    "E_BLOCK_SIGMA_M3_UNSUPPORTED",
                    "block_sigma correlated residual errors with M3 censored-observation \
                     likelihoods are fitted by method = focei and laplace only.",
                )
                .with_block("fit_options"),
            );
        }
        if model.frem_config.is_some() && !beside_rows {
            diags.push(
                Diagnostic::error(
                    "E_BLOCK_SIGMA_FREM_UNSUPPORTED",
                    "block_sigma correlated residual errors with FREM covariate \
                     pseudo-observations are fitted by method = focei and laplace only.",
                )
                .with_block("fit_options"),
            );
        }
        // #979: FOCE, FOCEI and Laplace score an IOV subject's dense `R` over the stacked
        // `[η, κ]` at the live ρ. SAEM's E- and M-step score it at the declared ρ, as without
        // occasions. The other estimators' IOV data terms (IMP's importance weights, VI's
        // ELBO) score `R` row-wise, so the combination stays refused there.
        if model.n_kappa > 0 {
            let refused = chain
                .iter()
                .find(|m| {
                    !matches!(
                        m,
                        EstimationMethod::Foce
                            | EstimationMethod::FoceI
                            | EstimationMethod::Laplace
                            | EstimationMethod::Saem
                    )
                })
                .map(|m| format!("method = {}", m.label().to_lowercase()));
            if let Some(what) = refused {
                diags.push(
                    Diagnostic::error(
                        "E_BLOCK_SIGMA_IOV_UNSUPPORTED",
                        format!(
                            "block_sigma correlated residual errors with inter-occasion \
                             variability (κ / [iov]) are fitted by method = foce, focei, \
                             laplace and saem only, and this fit uses {what}."
                        ),
                    )
                    .with_block("fit_options"),
                );
            }
        }
        // SDE is unsupported for SAEM only: the FOCE non-interaction path adds the
        // EKF process-noise `p_obs` into the dense R (foce_subject_nll_standard),
        // so FOCE + block_sigma + SDE works, but SAEM's M-step data term
        // (`obs_nll_subject_into`) carries no `p_obs`, so its E-step sampler and
        // M-step objective would optimize different likelihoods. FOCE keeps the
        // combination it supported before this PR added SAEM support.
        let chain_has_saem = chain.iter().any(|&m| m == EstimationMethod::Saem);
        if chain_has_saem && model.is_sde() {
            diags.push(
                Diagnostic::error(
                    "E_BLOCK_SIGMA_SDE_UNSUPPORTED",
                    "block_sigma correlated residual errors are not yet supported with \
                     method = saem and SDE / EKF process-noise likelihoods.",
                )
                .with_block("fit_options"),
            );
        }
        if model.has_non_gaussian() && !beside_rows {
            diags.push(
                Diagnostic::error(
                    "E_BLOCK_SIGMA_TTE_UNSUPPORTED",
                    "block_sigma correlated residual errors with time-to-event or \
                     binary/categorical endpoints are fitted by method = focei and laplace only.",
                )
                .with_block("fit_options"),
            );
        }
    }

    // `imp` may appear at most once in a chain. By default it is an MCEM
    // estimator (NONMEM `METHOD=IMP`) and may sit anywhere in the chain. With
    // `imp_eval_only = true` (NONMEM `IMP EONLY=1`) it instead evaluates the
    // marginal −2 log L at fixed parameters and must be the terminal stage —
    // placing an evaluator mid-chain would leave `FitResult.importance_sampling`
    // computed at parameters the following stage then overwrites.
    if chain.iter().any(|&m| m == EstimationMethod::Imp) {
        let n_imp = chain.iter().filter(|&&m| m == EstimationMethod::Imp).count();
        if n_imp > 1 {
            diags.push(
                Diagnostic::error(
                    "E_IMP_CHAIN",
                    "method `imp` may appear at most once in a chain.",
                )
                .with_block("fit_options"),
            );
        }
        if options.imp_eval_only && chain.last().copied() != Some(EstimationMethod::Imp) {
            diags.push(
                Diagnostic::error(
                    "E_IMP_CHAIN",
                    "method `imp` with `imp_eval_only = true` must be the final stage of the chain \
                     — placing the evaluator mid-chain would leave `FitResult.importance_sampling` \
                     populated with a log-likelihood computed at parameters that the following \
                     stage then overwrites. Move `imp` to the end, or drop `imp_eval_only` to run \
                     it as an estimator.",
                )
                .with_block("fit_options"),
            );
        }
    }

    // `agq_eval_only` turns a `laplace` stage into a likelihood *evaluator* rather than an
    // estimator, so the same terminal-stage rule as `imp_eval_only` applies: an evaluator
    // mid-chain would report a `−2 log L` computed at parameters the next stage overwrites.
    if options.agq_eval_only {
        if !chain.contains(&EstimationMethod::Laplace) {
            diags.push(
                Diagnostic::error(
                    "E_AGQ_EVAL_ONLY",
                    "`agq_eval_only = true` requires a `laplace` stage — it is what evaluates \
                     the adaptive-quadrature marginal likelihood. Add `laplace` to `methods` \
                     (e.g. `method = [vi, laplace]`), or drop `agq_eval_only`.",
                )
                .with_block("fit_options"),
            );
        } else if chain.last().copied() != Some(EstimationMethod::Laplace) {
            diags.push(
                Diagnostic::error(
                    "E_AGQ_EVAL_ONLY",
                    "method `laplace` with `agq_eval_only = true` must be the final stage of \
                     the chain — placing the evaluator mid-chain would report a `−2 log L` \
                     computed at parameters that the following stage then overwrites. Move \
                     `laplace` to the end, or drop `agq_eval_only` to run it as an estimator.",
                )
                .with_block("fit_options"),
            );
        }
    }

    // The trust-region outer optimizer does not thread kappas through its OFV.
    if model.n_kappa > 0 && options.optimizer == Optimizer::TrustRegion {
        diags.push(
            Diagnostic::error(
                "E_OPTIMIZER_IOV",
                "optimizer = trust_region does not support IOV (n_kappa > 0). \
                 Use optimizer = bobyqa, slsqp, lbfgs, nlopt_lbfgs, mma, or bfgs \
                 for models with kappa declarations.",
            )
            .with_block("fit_options"),
        );
    }

    diags
}

/// The eigenvalue floor `OmegaMatrix::from_matrix_with_mask` adds **when the declared matrix is
/// not positive-definite and its smallest eigenvalue is non-negative**: `reg = 1e-8` only on that
/// branch (an *indefinite* matrix gets `-min_eig + 1e-8`, possibly far larger; `crate::types`,
/// the `min_eig` arm). A declared `0.0` on a diagonal Ω lands exactly here: measured on #1229,
/// `omega ETA_CL ~ 0.0` yields `omega.matrix[(0,0)] == 1e-8` and `omega.chol[(0,0)] == 1e-4`,
/// with and without `FIX`.
///
/// `check_variance_init_rails` uses this to recognise a declared zero only when the inference is
/// sound: a **diagonal** Ω (a positive declared variance is PD and survives verbatim) and an
/// **exact** hit on the floor. The one irreducible ambiguity is a user who writes `~ 1e-8`; the
/// advice is identical.
const OMEGA_REGULARIZATION_FLOOR: f64 = 1e-8;

/// Will an outer optimizer actually **search** the packed vector on this run?
///
/// `check_variance_init_rails` exists because the optimizer clamps a start onto the rail and
/// **cannot leave it**; the stickiness is the defect. An eval-only run clamps too
/// (`evaluate_at_initial_params` calls `clamp_to_bounds`, `estimation/outer_optimizer.rs`) but
/// produces one OFV and stops, so the check is scoped to runs that search.
///
/// What that concedes is measured: on an eval-only run a declared free `omega ETA_CL ~ 0.0`
/// (the `1e-8` floor above, packed at `ln(1e-4) = -9.21`) is clamped to `-6` and evaluated at
/// `exp(-12) ≈ 6.14e-6`, 614× the declared value, silently. That is pre-existing and shared with
/// θ (`theta TVCL(0.05, 0.1, 10.0)` starts at `0.1`), tracked as a general "start outside its own
/// box" diagnostic. `omega ETA_CL ~ 0.0 FIX` is unaffected (`lower == packed`).
///
/// `outer_maxiter == 0` is NONMEM `MAXEVAL=0`: `optimize_population` short-circuits to
/// `evaluate_at_initial_params` *before any optimizer is constructed* (FOCE/FOCEI/Laplace, trust
/// region, Gauss-Newton). **SAEM, IMP, IMPMAP and Bayes carry their own iteration counts** and search
/// regardless, so a chain containing one still qualifies (SAEM collapses a free zero like FOCE,
/// #1229).
///
/// Two callers depend on the scoping, both handing `fit()` machine-produced parameters where a
/// rail-valued variance is a legitimate *result*:
///
/// * `ferx-tools`' bootstrap `--dofv` re-evaluates every replicate at its own estimates with
///   `outer_maxiter = 0`; a replicate collapsed onto the rail has variance `exp(-12)`, and rejecting
///   it would silently drop the replicates the ΔOFV distribution exists to characterise.
/// * `ferx gam --no-fit` and `[fit_options] maxiter = 0` are documented as "compute EBEs at initial
///   parameter values only (equivalent to NONMEM MAXEVAL=0)".
///
/// `ρ` of a `correlation` line is free to move only below the rail `block_sigma` puts on its
/// Fisher-z (`RHO_Z_BOUND`, #1081): as `|ρ| → 1` the block becomes collinear and `R` numerically
/// singular. A `FIX`ed `ρ` is held where the user puts it.
pub(crate) const RESIDUAL_CORRELATION_RAIL: f64 = 0.995;

/// The `correlation <kind>(RHO) by COL` line as the user wrote it (#1081).
pub(crate) fn residual_correlation_line(model: &CompiledModel) -> Option<String> {
    let serial = model.residual_serial.as_ref()?;
    let rho = model.theta_names.get(serial.rho_theta).map(String::as_str).unwrap_or("?");
    Some(format!("correlation {}({rho}) by {}", serial.kind.keyword(), serial.by.join(", ")))
}

/// The first stage of `chain` that does not score the rows a correlated `R` does not hold, or a
/// `[mixture]` or FREM over nested levels: every method but FOCEI and Laplace.
fn beside_rows(chain: &[EstimationMethod]) -> Option<EstimationMethod> {
    let scores =
        |m: &EstimationMethod| matches!(m, EstimationMethod::FoceI | EstimationMethod::Laplace);
    chain.iter().copied().find(|m| !scores(m))
}

/// Scope of a `correlation` line (#1081): FOCE, FOCEI, Laplace and SAEM (whose M-step moves `ρ`
/// as the θ it is, by the dense data term's exact score), and FOCEI and Laplace alone beside
/// the rows `R` does not hold. One code, `E_RESIDUAL_CORRELATION_SCOPE`, naming the offending
/// method or feature.
fn residual_correlation_scope(
    model: &CompiledModel, chain: &[EstimationMethod],
) -> Vec<Diagnostic> {
    let Some(line) = residual_correlation_line(model) else {
        return Vec::new();
    };
    let scope = |what: String| {
        Diagnostic::error(
            "E_RESIDUAL_CORRELATION_SCOPE",
            format!(
                "`{line}` is not supported with {what}. A residual correlation is fitted by \
                 method = focei, laplace, foce and saem only."
            ),
        )
        .with_block("fit_options")
    };
    let mut diags = Vec::new();
    if let Some(m) = chain.iter().find(|m| {
        !matches!(
            m,
            EstimationMethod::Foce
                | EstimationMethod::FoceI
                | EstimationMethod::Laplace
                | EstimationMethod::Saem
        )
    }) {
        diags.push(scope(format!("method = {}", m.label().to_lowercase())));
    }
    let other = beside_rows(chain);
    for (has, what) in [
        (matches!(model.bloq_in_force(), BloqMethod::M3), "bloq_method = m3"),
        (model.frem_config.is_some(), "FREM covariate pseudo-observations"),
        (model.has_non_gaussian(), "a time-to-event, binary, categorical or Markov endpoint"),
        (model.mixture.is_some(), "a mixture model"),
        (model.is_sde(), "an SDE ([diffusion]) model"),
    ] {
        if let (true, Some(m)) = (has, other) {
            diags.push(scope(format!("{what} under method = {}", m.label().to_lowercase())));
        }
    }
    diags
}

/// The rows of each residual block of `subject`, block keys in first-row order.
fn residual_blocks(model: &CompiledModel, subject: &Subject) -> Vec<Vec<usize>> {
    let groups = crate::stats::residual_error::residual_groups(model, subject);
    let mut blocks: Vec<Vec<usize>> = Vec::new();
    for (j, &g) in groups.iter().enumerate() {
        if g == 0 {
            continue;
        }
        let g = g as usize;
        if blocks.len() < g {
            blocks.resize(g, Vec::new());
        }
        blocks[g - 1].push(j);
    }
    blocks
}

/// `COL=value` of a block, from its first row — or, for a `by` naming a nested level
/// (#1082 PR5), the block's label path `STUDY=1, ARM=2`, since the level's value alone
/// names a group in every parent.
fn residual_block_key(model: &CompiledModel, subject: &Subject, row: usize) -> String {
    let cov = subject.obs_cov(row);
    if let Some((levels, l)) = crate::stats::residual_error::residual_level(model) {
        return levels.levels[..=l]
            .iter()
            .map(|level| {
                format!("{}={}", level.name, cov.get(&level.column).copied().unwrap_or(f64::NAN))
            })
            .collect::<Vec<_>>()
            .join(", ");
    }
    model
        .residual_serial
        .as_ref()
        .map(|s| {
            s.by.iter()
                .map(|c| format!("{c}={}", cov.get(c).copied().unwrap_or(f64::NAN)))
                .collect::<Vec<_>>()
                .join(", ")
        })
        .unwrap_or_default()
}

/// The `car1` negative-ρ refusal (#1081), shared by the fit-time range check (on the
/// θ's bounds) and the simulate-time one (on its value). `what` names the offending
/// number, e.g. "the lower bound of theta RHO is -0.2".
fn car1_negative_rho_message(line: &str, what: &str) -> String {
    format!(
        "`{line}`: {what}, but `car1` correlates two rows by ρ^Δt, and ρ^Δt needs ρ ≥ 0 for a \
         non-integer time gap Δt. Keep ρ at 0 or above. For a negative correlation between \
         consecutive rows, use `ar1`."
    )
}

/// The value-level range check for an entry point that draws at the given parameters
/// without `fit()`'s validation (#1974 review r1 #1, #1976): `simulate()` draws from the
/// `R` the line states at θ's value, so every value `fit()`'s range check refuses for a
/// `FIX`ed ρ is refused here too, with the same message — a negative `car1` ρ (NaN
/// DVs, `ρ^Δt` at a non-integer gap), `|ρ| ≥ 1` for any kind, and a `cs` ρ at or
/// below `−1/(n−1)` for the largest block. Past either edge `R` is indefinite and the
/// PSD-safe square root in `correlated_residual_draw` would silently draw from a
/// different matrix. Checked on the θ's value, since that is what is drawn at,
/// whatever its bounds; the free-ρ rail does not apply, as nothing is searched.
pub(crate) fn check_residual_correlation_value(
    model: &CompiledModel, population: &Population, params: &ModelParameters,
) -> Vec<Diagnostic> {
    let (Some(serial), Some(line)) = (&model.residual_serial, residual_correlation_line(model))
    else {
        return Vec::new();
    };
    let v = params.theta.get(serial.rho_theta).copied().unwrap_or(f64::NAN);
    let rho = model.theta_names.get(serial.rho_theta).cloned().unwrap_or_default();
    residual_correlation_range(model, population, &line, RhoRange::Value(v), &|_| {
        format!("theta {rho} is {v}")
    })
}

/// `E_CENSORED_CORRELATION`: M3-censored rows of one subject whose correlated residuals have no
/// joint probability ferx computes (`sens::focei_kernel::censored_runs`). Checked at the lowest
/// correlation the fit can reach, since `cs` below 0 is served for up to three rows only.
fn check_censored_correlation(
    model: &CompiledModel, population: &Population, params: &ModelParameters,
) -> Vec<Diagnostic> {
    use ferx_model::sens::focei_kernel::{censored_rows_served, LikCtx};
    if !model.residual_is_dense() || !matches!(model.bloq_in_force(), BloqMethod::M3) {
        return Vec::new();
    }
    let mut params = params.clone();
    if let Some(s) = model.residual_serial.as_ref().filter(|s| !params.theta_fixed[s.rho_theta]) {
        params.theta[s.rho_theta] = params.theta_lower[s.rho_theta];
    }
    let unserved = population.subjects.iter().find(|subject| {
        let mut subject = (*subject).clone();
        subject.obs_rgroup = crate::stats::residual_error::residual_groups(model, &subject);
        !censored_rows_served(&LikCtx::new(model, &subject, &params))
    });
    let message = |id: &str| {
        format!(
            "subject {id} has more than three censored rows whose residuals are correlated \
             (bloq_method = m3). ferx computes their joint probability for `correlation ar1`, \
             `car1`, and `cs` with a correlation that cannot fall below 0, and with two sigmas \
             for at most {} records of a block. Use one of those, or bloq_method = drop.",
            ferx_model::sens::focei_kernel::MOST_TWO_SIGMA_ROWS
        )
    };
    let diagnostic = |s: &Subject| Diagnostic::error("E_CENSORED_CORRELATION", message(&s.id));
    unserved.map(diagnostic).into_iter().collect()
}

/// The rows of `population` that `ar1` / `car1` cannot place on one clock (#1081,
/// #1974 review r1 #3), as data checks with no reference to θ — shared by
/// `check_model_data` (fit, `ferx check`) and `simulate()`'s preconditions (#1976).
///
/// * `E_RESIDUAL_CORRELATION_RESET` — a block whose rows sit on both sides of a
///   stacked reset occasion (an EVID=3/4 record restarting TIME): its rows' TIMEs
///   are on two clocks, so their order and the time between them are undefined.
/// * `E_RESIDUAL_CORRELATION_TIES` — `ar1` orders a block by `TIME`, so two rows of
///   one block at the same time have no order; `car1` correlates them by
///   `ρ^0 = 1`, which makes `R` singular.
pub(crate) fn check_residual_correlation_data(
    model: &CompiledModel, population: &Population,
) -> Vec<Diagnostic> {
    let (Some(serial), Some(line)) = (&model.residual_serial, residual_correlation_line(model))
    else {
        return Vec::new();
    };
    let mut diags = residual_correlation_grouping(model, population, &line);
    if !diags.is_empty()
        || !matches!(
            serial.kind,
            crate::types::ResidualSerialKind::Ar1 | crate::types::ResidualSerialKind::Car1
        )
    {
        return diags;
    }
    let mut tie: Option<(&Subject, usize, f64)> = None;
    // A block whose rows sit on two TIME clocks: rows `(a, b)` of one subject.
    let mut reset: Option<(&Subject, usize, usize)> = None;
    for subject in &population.subjects {
        for block in residual_blocks(model, subject) {
            if reset.is_none() {
                // A stacked reset occasion (EVID=3/4 restarting TIME) is shifted onto
                // the engine's monotonic `obs_times`, while the readout clock keeps the
                // TIME as written, so the two differ by one offset per segment.
                let offset = |j: usize| subject.obs_times[j] - subject.readout_time(j);
                let (a, o) = (block[0], offset(block[0]));
                if let Some(&b) = block
                    .iter()
                    .find(|&&b| (offset(b) - o).abs() > 1e-9 * (1.0 + subject.obs_times[b].abs()))
                {
                    reset = Some((subject, a, b));
                }
            }
            if tie.is_none() {
                let mut times: Vec<f64> = block.iter().map(|&j| subject.readout_time(j)).collect();
                times.sort_by(f64::total_cmp);
                if let Some(w) = times.windows(2).find(|w| w[0] == w[1]) {
                    tie = Some((subject, block[0], w[0]));
                }
            }
        }
    }

    if let Some((subject, a, b)) = reset {
        diags.push(Diagnostic::error(
            "E_RESIDUAL_CORRELATION_RESET",
            format!(
                "`{line}`: subject {} has rows at TIME {} and TIME {} in the block {} on either \
                 side of a TIME reset (an EVID=3/4 record that restarts TIME). `{}` reads the \
                 time between two rows of a block, and across a reset it is undefined. Add the \
                 occasion column to `by` so that each occasion is its own block, or use `cs`.",
                subject.id,
                subject.readout_time(a),
                subject.readout_time(b),
                residual_block_key(model, subject, a),
                serial.kind.keyword()
            ),
        ));
    }

    if let Some((subject, row, t)) = tie {
        let why = if serial.kind == crate::types::ResidualSerialKind::Car1 {
            "`car1` correlates two rows by ρ^|Δt|, so tied rows correlate perfectly (ρ^0 = 1) \
             and R is singular."
        } else {
            "`ar1` orders a block's rows by TIME, so tied rows have no order and no lag between \
             them."
        };
        diags.push(Diagnostic::error(
            "E_RESIDUAL_CORRELATION_TIES",
            format!(
                "`{line}`: subject {} has two rows at TIME {t} in the block {}. {why} Give them \
                 distinct times, or use `cs`.",
                subject.id,
                residual_block_key(model, subject, row)
            ),
        ));
    }
    diags
}

/// `E_RESIDUAL_CORRELATION_GROUPING_AMBIGUOUS` (#1082 PR5): on a model with nested levels, a
/// `correlation … by` line whose grouping a level name and a data column would read two ways. `by L`
/// naming a level groups by `L`'s groups, nested by key; `by COL` naming a data column groups by its
/// value within `ID`. These disagree whenever a label repeats across the groups of the level's
/// parent, so the line must say which it means:
///
/// * a tuple holding a level name;
/// * a level name that is also a data column other than the level's own `by` column;
/// * a level's `by` column written under another name, for a level nested in another level (a level
///   in `ID`, the first, is grouped within `ID` either way).
///
/// Shared by fit (`check_model_data`) and `simulate()` through [`check_residual_correlation_data`].
fn residual_correlation_grouping(
    model: &CompiledModel, population: &Population, line: &str,
) -> Vec<Diagnostic> {
    let (Some(serial), Some(levels)) = (&model.residual_serial, model.nested_levels()) else {
        return Vec::new();
    };
    let err = |msg: String| {
        Diagnostic::error("E_RESIDUAL_CORRELATION_GROUPING_AMBIGUOUS", msg)
            .with_block("error_model")
    };
    let level_named = |name: &str| levels.levels.iter().find(|l| l.name == name);
    if serial.by.len() > 1 {
        // The innermost level the list names: its key path already holds the outer ones,
        // so `by (STUDY, ARM)` means `by ARM`, not `by STUDY`.
        let named: Vec<usize> = serial
            .by
            .iter()
            .filter_map(|c| levels.levels.iter().position(|l| l.name == *c))
            .collect();
        if let Some(&deepest) = named.iter().max() {
            let names = named
                .iter()
                .map(|&l| format!("`{}`", levels.levels[l].name))
                .collect::<Vec<_>>()
                .join(", ");
            let level = if named.len() > 1 { "levels" } else { "level" };
            return vec![err(format!(
                "`{line}` names the {level} {names} in a list of columns. A level groups rows \
                 by its whole key path, its parent levels included, so it does not combine \
                 with other columns. Write `by {name}` alone.",
                name = levels.levels[deepest].name
            ))];
        }
    }
    if let [name] = serial.by.as_slice() {
        if let Some(level) = level_named(name) {
            let is_column = population
                .input_columns
                .iter()
                .chain(&population.covariate_names)
                .any(|c| c == name);
            if level.column != *name && is_column {
                return vec![err(format!(
                    "`{line}`: `{name}` is the level `{name}`, grouped by the column `{col}`, \
                     and also a data column of its own, so `by {name}` could mean either \
                     grouping. Rename the data column or the level.",
                    col = level.column
                ))];
            }
            return Vec::new();
        }
    }
    serial
        .by
        .iter()
        .filter_map(|c| {
            let level = levels
                .levels
                .iter()
                .find(|l| l.column == *c && l.name != *c && !l.parent.eq_ignore_ascii_case("ID"))?;
            Some(err(format!(
                "`{line}`: `{c}` is the column of the level `{name}`, which is nested in \
                 `{parent}`. As a column, `{c}` groups rows by its value within ID, so rows \
                 with the same value in two groups of `{parent}` share one block, while the \
                 level keeps them apart. Write `by {name}` to group by the level.",
                name = level.name,
                parent = level.parent
            )))
        })
        .collect()
}

/// `E_RESIDUAL_CORRELATION_CONFOUNDED_KAPPA` (#1082 PR5, gate B): a `cs` correlation over exactly the
/// groups of a level that carries a kappa. The kappa already gives each group's rows one shared random
/// effect, which is the correlation `cs` adds, so `ρ` and the kappa variance are not identified:
/// exactly the same covariance for an additive kappa (#1081 measured −198.095096 both ways), a
/// near-duplicate for a multiplicative one.
///
/// The test is on the **partition**, not on names: in every subject with an observation the `cs`
/// blocks group the rows exactly as the level's groups do (a row in no block is its own group), so
/// `cs by ARMID` (a column numbering arms across the file) is caught next to `kappa … at ARM`. Any
/// level counts (each nested level with a kappa; the occasions of a one-level model, `iov_column` or
/// the derived `iov_occasion` rule applied as the fit applies it). `ar1` and `car1` decay with the lag
/// and are never refused, nor is `cs` over a grouping no kappa is at.
fn residual_correlation_confounded(
    model: &CompiledModel, population: &Population, iov_rule: &IovOccasionRule,
) -> Vec<Diagnostic> {
    let Some(line) = residual_correlation_line(model) else {
        return Vec::new();
    };
    let Some(hit) = kappa_partition_matches(model, population, iov_rule)
        .into_iter()
        .find(PartitionMatch::everywhere)
    else {
        return Vec::new();
    };
    vec![Diagnostic::error(
        "E_RESIDUAL_CORRELATION_CONFOUNDED_KAPPA",
        format!(
            "`{line}` correlates the rows in exactly the groups of {grouping}, where the \
             {kappas_drawn}. A kappa gives every row of a group one shared random effect, \
             which is the correlation `cs` estimates, so ρ and the kappa variance are not \
             identified together: the same covariance for an additive kappa, nearly the same \
             for a multiplicative one. Use `ar1` or `car1`, whose correlation decays with the \
             lag, or drop the kappa.",
            grouping = hit.grouping,
            kappas_drawn = hit.kappas_drawn(),
        ),
    )
    .with_block("error_model")]
}

/// `W_RESIDUAL_CORRELATION_PARTLY_CONFOUNDED_KAPPA` (#1082 PR5): the warning half of
/// [`residual_correlation_confounded`]. The `cs` blocks coincide with a kappa-carrying
/// level's groups in **some** subjects but not all. Those subjects carry the same
/// covariance twice; the rest still separate ρ from the kappa variance, so the model is
/// identified and fits — possibly weakly, which the covariance step's standard errors
/// show. Said, not refused: `cs by STUDY` beside a kappa at `ARM` matches in exactly the
/// subjects whose studies each have one arm, a common MBMA design. And a typo in a `by`
/// column that splits one group would otherwise switch the refusal off in silence. Not
/// raised when the refusal fires (every subject matches some grouping).
fn residual_correlation_partly_confounded(
    model: &CompiledModel, population: &Population, iov_rule: &IovOccasionRule,
) -> Vec<Diagnostic> {
    let Some(line) = residual_correlation_line(model) else {
        return Vec::new();
    };
    let matches = kappa_partition_matches(model, population, iov_rule);
    if matches.iter().any(PartitionMatch::everywhere) {
        return Vec::new();
    }
    matches
        .into_iter()
        .filter(|m| m.matched > 0)
        .map(|m| {
            Diagnostic::warning(
                "W_RESIDUAL_CORRELATION_PARTLY_CONFOUNDED_KAPPA",
                &format!(
                    "`{line}`: in {matched} of {observed} subjects the blocks are exactly the \
                     groups of {grouping}, where the {kappas_drawn}. In those subjects `cs` and \
                     the kappa are the same covariance for an additive kappa, nearly the same \
                     for a multiplicative one, so ρ and the kappa variance are separated only \
                     by the other {rest}; expect wide standard errors on both. \
                     If the blocks should differ in every subject, check the `by` column.",
                    matched = m.matched,
                    observed = m.observed,
                    grouping = m.grouping,
                    kappas_drawn = m.kappas_drawn(),
                    rest = m.observed - m.matched,
                ),
            )
        })
        .collect()
}

/// One grouping that carries a shared random effect, and in how many subjects a `cs`
/// line's blocks are exactly its groups.
struct PartitionMatch {
    /// "the level `ARM`", or "the occasion grouping" on a one-level model; "the subject"
    /// for the subject-level twin (#2928).
    grouping: String,
    /// The kappas at the grouping, or the additive etas of the subject.
    effects: Vec<String>,
    /// Subjects whose blocks partition the rows as the groups do, with a class of two or
    /// more rows.
    matched: usize,
    /// Subjects counted: the matched ones and those whose partitions differ. A subject
    /// whose partitions agree only trivially (every row its own class) is in neither.
    observed: usize,
}

impl PartitionMatch {
    /// The refusal's case: the partitions agree in every subject (and there is one).
    fn everywhere(&self) -> bool {
        self.observed > 0 && self.matched == self.observed
    }

    /// "kappa K is drawn" / "kappas K, K2 are drawn".
    fn kappas_drawn(&self) -> String {
        let (word, verb) = if self.effects.len() > 1 { ("kappas", "are") } else { ("kappa", "is") };
        format!("{word} {} {verb} drawn", self.effects.join(", "))
    }

    /// "random effect ETA_E0 shifts" / "random effects ETA_A, ETA_B shift".
    fn etas_shift(&self) -> String {
        let (word, verb) =
            if self.effects.len() > 1 { ("effects", "shift") } else { ("effect", "shifts") };
        format!("random {word} {} {verb}", self.effects.join(", "))
    }

    /// "drop the random effect" / "drop all of ETA_A, ETA_B (dropping one leaves the others
    /// confounded)".
    fn drop_advice(&self) -> String {
        if self.effects.len() > 1 {
            format!(
                "drop all of {} (dropping one leaves the others confounded)",
                self.effects.join(", ")
            )
        } else {
            "drop the random effect".to_string()
        }
    }
}

/// `E_RESIDUAL_CORRELATION_CONFOUNDED_ETA` (#2928): gate B one level up. A `cs` line whose
/// blocks are whole subjects in every subject (`by ID`, or any column with one value per
/// subject), next to a subject-level random effect that shifts every observation by the
/// same amount `c·η` while the residual variance is one number on every observation
/// ([`etas_shifting_every_row_alike`]). The random effect adds `c²ω²` to every pair of a
/// subject's rows and `cs` adds `ρσ²`, so only their sum is identified: measured on
/// `dw_sequential_algebraic/rich.csv`, the objective is −132.318001 with and without the
/// line while σ and ω² both move. A random effect whose shift varies from row to row
/// (log-normal, state-borne, scaled by a covariate whose size differs between subjects) is
/// not flagged: its covariance is not
/// compound symmetry.
///
/// Refused only in the plain case ([`plainly_additive`]); elsewhere the same finding is
/// `W_RESIDUAL_CORRELATION_CONFOUNDED_ETA` ([`residual_correlation_likely_confounded_eta`]),
/// since the probe is numeric and a fatal gate must not block an identified model.
fn residual_correlation_confounded_eta(
    model: &CompiledModel, population: &Population, iov_rule: &IovOccasionRule,
    params: &ModelParameters,
) -> Vec<Diagnostic> {
    let (Some(line), Some(hit)) = (
        residual_correlation_line(model),
        subject_partition_match(model, population, iov_rule, params),
    ) else {
        return Vec::new();
    };
    if !hit.everywhere() || !plainly_additive(model, params) {
        return Vec::new();
    }
    vec![Diagnostic::error(
        "E_RESIDUAL_CORRELATION_CONFOUNDED_ETA",
        format!(
            "{} Use `ar1` or `car1`, whose correlation decays with the lag (when subjects have \
             rows at more than one lag), group the line by a column that splits subjects, or \
             {}.",
            confounded_eta_finding(&line, &hit),
            hit.drop_advice()
        ),
    )
    .with_block("error_model")]
}

/// `W_RESIDUAL_CORRELATION_CONFOUNDED_ETA` (#2928): the finding of
/// [`residual_correlation_confounded_eta`] on a model outside [`plainly_additive`] (a
/// magnitude or `weight =`, a combined or log-transformed error, a held θ, a held-at-zero
/// `iiv_on_ruv`, a kappa, a kink, a prior). The probe says the two covariances agree there too,
/// but it samples the model rather than proving it, so the fit goes ahead with a warning.
fn residual_correlation_likely_confounded_eta(
    model: &CompiledModel, population: &Population, iov_rule: &IovOccasionRule,
    params: &ModelParameters,
) -> Vec<Diagnostic> {
    let (Some(line), Some(hit)) = (
        residual_correlation_line(model),
        subject_partition_match(model, population, iov_rule, params),
    ) else {
        return Vec::new();
    };
    if !hit.everywhere() || plainly_additive(model, params) {
        return Vec::new();
    }
    vec![Diagnostic::warning(
        "W_RESIDUAL_CORRELATION_CONFOUNDED_ETA",
        &format!(
            "{} The model is not refused, because it is not the plain case where the check \
             is certain (`additive(σ)` with no magnitude, `weight =`, log transform, \
             `iiv_on_ruv`, kappa, kink or prior, every θ estimated, and no held ω in a \
             correlated Ω); expect wide standard errors on ρ \
             and that variance. Use `ar1` or `car1` (when subjects \
             have rows at more than one lag), group the line by a column that splits \
             subjects, or {}.",
            confounded_eta_finding(&line, &hit),
            hit.drop_advice()
        ),
    )]
}

/// The finding both whole-subject #2928 diagnostics open with.
fn confounded_eta_finding(line: &str, hit: &PartitionMatch) -> String {
    format!(
        "`{line}` correlates every row of a subject with every other (in every subject the \
         blocks are the whole subject), and {etas_shift} the prediction of all of a subject's \
         rows by the same amount. Under an additive error both give each pair of a subject's \
         rows the same covariance, so ρ and the variance of {etas} are not identified \
         together: the objective cannot tell them apart.",
        etas_shift = hit.etas_shift(),
        etas = hit.effects.join(", "),
    )
}

/// Whether Ω has no nonzero off-diagonal entry.
fn omega_is_diagonal(omega: &nalgebra::DMatrix<f64>) -> bool {
    (0..omega.nrows()).all(|i| (0..omega.ncols()).all(|j| i == j || omega[(i, j)] == 0.0))
}

/// The case `E_RESIDUAL_CORRELATION_CONFOUNDED_ETA` refuses outright (#2928): `additive(σ)`
/// with no magnitude or `weight =`, no log transform, no `iiv_on_ruv`, no kappa (the probe
/// holds kappas at 0, and one that interacts with the eta can identify its variance), no
/// kink in the prediction (`prediction_has_kink`: a floor the probe's η range does not reach
/// can make the eta's shift differ between rows), no prior (a penalized objective picks a
/// point on the ridge; `[priors] from_fit` is expanded into them at parse), no held ω
/// inside an Ω with off-diagonals (the Cholesky coordinates then tie a covariance to the
/// free variance, which can identify it), and every θ free (σ is free whenever the finding is made:
/// [`residual_scale_is_estimated`]). The residual
/// variance is then `σ²` on every row by construction, so the refusal rests only on the eta
/// probe; every other model the probe flags warns instead.
fn plainly_additive(model: &CompiledModel, params: &ModelParameters) -> bool {
    matches!(model.error_spec, crate::types::ErrorSpec::Single(crate::types::ErrorModel::Additive))
        && model.ruv_magnitude.as_ref().is_none_or(|m| !m.is_active())
        && !model.log_transform
        && model.residual_error_eta.is_none()
        && model.n_kappa == 0
        && !model.prediction_has_kink
        && model.priors.is_empty()
        && !params.theta_fixed.iter().any(|&f| f)
        && (!params.omega_fixed.iter().any(|&f| f) || omega_is_diagonal(&params.omega.matrix))
}

/// `W_RESIDUAL_CORRELATION_PARTLY_CONFOUNDED_ETA` (#2928): the warning half of
/// [`residual_correlation_confounded_eta`], as `W_RESIDUAL_CORRELATION_PARTLY_CONFOUNDED_KAPPA`
/// is of gate B. The blocks are whole subjects in some subjects but not all (`by OCC` where
/// some subjects have one occasion): those carry the covariance twice, the rest separate ρ
/// from the eta variance, so the model fits.
fn residual_correlation_partly_confounded_eta(
    model: &CompiledModel, population: &Population, iov_rule: &IovOccasionRule,
    params: &ModelParameters,
) -> Vec<Diagnostic> {
    let (Some(line), Some(m)) = (
        residual_correlation_line(model),
        subject_partition_match(model, population, iov_rule, params),
    ) else {
        return Vec::new();
    };
    if m.everywhere() {
        return Vec::new();
    }
    vec![Diagnostic::warning(
        "W_RESIDUAL_CORRELATION_PARTLY_CONFOUNDED_ETA",
        &format!(
            "`{line}`: in {matched} of {observed} subjects the block is the whole subject, and \
             {etas_shift} the prediction of all of a subject's rows by the same amount. In \
             those subjects `cs` and the random effect are the same covariance under an \
             additive error, so ρ and the variance of {etas} are separated only by the other \
             {rest}; expect wide standard errors on both. If the blocks should split every \
             subject, check the `by` column.",
            matched = m.matched,
            observed = m.observed,
            etas_shift = m.etas_shift(),
            etas = m.effects.join(", "),
            rest = m.observed - m.matched,
        ),
    )]
}

/// The subject-level partition count both halves of the #2928 gate read: in how many
/// subjects a `cs` line's blocks are the whole subject, and which etas shift every
/// observation alike ([`etas_shifting_every_row_alike`]). `None` unless the line is `cs`
/// with ρ and σ both estimated, the model has no non-Gaussian endpoint (a time-to-event,
/// binary, count or Markov endpoint reads the etas without ρ or σ, so it can identify their
/// variance on its own; such a model is refused by `E_RESIDUAL_CORRELATION_SCOPE` anyway),
/// and no `iiv_on_ruv` eta can move (it scales `cs`'s `ρσ²` by `exp(2η_ruv)` subject by
/// subject and leaves `ω²` alone; one held at a zero variance is `exp(0) = 1`). Only the
/// etas whose variance `params` estimates count: with any one of ρ, σ and ω held, the
/// diagonal `σ² + ω²` and the off-diagonal `ρσ² + ω²` identify the other two.
fn subject_partition_match(
    model: &CompiledModel, population: &Population, iov_rule: &IovOccasionRule,
    params: &ModelParameters,
) -> Option<PartitionMatch> {
    let serial = model.residual_serial.as_ref()?;
    let fixed = |flags: &[bool], i: usize| flags.get(i).copied().unwrap_or(false);
    let inert_ruv_eta = |k: usize| {
        fixed(&params.omega_fixed, k)
            && params.omega.matrix.get((k, k)).is_some_and(|v| *v <= OMEGA_REGULARIZATION_FLOOR)
    };
    if serial.kind != crate::types::ResidualSerialKind::Cs
        || model.has_non_gaussian()
        || !model.residual_error_eta.is_none_or(inert_ruv_eta)
        || fixed(&params.theta_fixed, serial.rho_theta)
    {
        return None;
    }
    let mut hit = partition_match(model, population, "the subject".to_string(), Vec::new(), &|s| {
        vec![0; s.obs_times.len()]
    });
    // No whole-subject block: none of the three diagnostics fires.
    if hit.matched == 0 {
        return None;
    }
    // The σ test and the probe run the predictor, which assumes data the other checks have
    // passed (a dose into a compartment the model lacks can panic it); their error is
    // reported instead.
    if model_data_errors(model, population, iov_rule, params).iter().any(Diagnostic::is_error)
        || !residual_scale_is_estimated(model, population, params)
    {
        return None;
    }
    let free = (0..model.n_eta)
        .filter(|&k| !fixed(&params.omega_fixed, k) && model.residual_error_eta != Some(k))
        .collect();
    hit.effects = etas_shifting_every_row_alike(model, population, params, free)
        .into_iter()
        .map(|k| model.eta_names[k].clone())
        .collect();
    (!hit.effects.is_empty()).then_some(hit)
}

/// Whether some σ the fit estimates moves the residual variance (#2928): with every σ that
/// enters it held, `σ²` is known and the diagonal `σ² + ω²` and the off-diagonal `ρσ² + ω²`
/// identify ρ and ω. Read off the variance of the first observed subject at the initial θ and
/// η = 0, each free σ moved in turn, so a held σ that does not enter (`combined(PROP, ADD)`
/// with `PROP` held at 0 still estimates `ADD`) and a σ in any slot are told apart alike.
fn residual_scale_is_estimated(
    model: &CompiledModel, population: &Population, params: &ModelParameters,
) -> bool {
    let Some(s) = population.subjects.iter().find(|s| !s.obs_times.is_empty()) else {
        return false;
    };
    let f =
        crate::pk::compute_predictions_with_tv(model, s, &params.theta, &vec![0.0; model.n_eta]);
    let (keys, mult) = (model.error_spec.obs_keys(s), model.ruv_obs_mult(s, &params.theta));
    let variance = |sigma: &[f64]| {
        crate::stats::residual_error::compute_r_diag_maybe_scaled(
            &model.error_spec,
            &f,
            &keys,
            sigma,
            mult.as_deref(),
        )
    };
    let held = variance(&params.sigma.values);
    (0..params.sigma.values.len()).any(|k| {
        if params.sigma_fixed.get(k).copied().unwrap_or(false) {
            return false;
        }
        let mut sigma = params.sigma.values.clone();
        sigma[k] += 0.1 * (1.0 + sigma[k].abs());
        variance(&sigma) != held
    })
}

/// How closely two slopes, or two residual variances, must agree to count as one (#2928),
/// relative to their size alone. An algebraic or ODE prediction moved by an additive eta
/// changes by the same amount to rounding, far below this unless the prediction is some
/// 10⁶ times the slope; a loading that varies at all varies by more. There is no allowance
/// scaled by the prediction: one hid a 0.2% loading under a large intercept and refused an
/// identified model (review rounds 13 and 14); the cost is that an additive eta on an
/// intercept beyond that ratio is not flagged.
const SAME_SHIFT_RTOL: f64 = 1e-7;

/// How many (baseline, step) pairs [`etas_shifting_every_row_alike`] probes at each θ point.
const AFFINE_PROBES: usize = 12;

/// The etas among `candidates` whose covariance is the compound symmetry a `cs` line over
/// whole subjects adds (#2928): the prediction is `g + c_i·η` with `c_i` nonzero, one number
/// on every observation of subject `i`, and `|c_i|` one number over every subject (on the log scale under a log-transformed error, as
/// the predictions are), while the residual variance, magnitude and `weight =` included, is
/// one number on every observation and for every η. Empty when the variance differs
/// anywhere.
///
/// This is checked on the model's own predictions, not read off its syntax, so every way of
/// writing a model (functions, `if`, states, covariates, per-`CMT` readouts) is covered
/// alike. At the initial θ and at two more points with every free θ moved within its bounds
/// ([`theta_points`]), with every free σ moved too ([`sigma_at_point`]), the etas are set to [`AFFINE_PROBES`] baselines between −1.5 and 1.5
/// standard deviations (at least 0.1), a different one for each eta so that no two
/// cancel, and from each one every eta is stepped by between 0.5 and 1.5 of them. The slope
/// `Δf / Δη` must be the same on every observation, from every baseline and for every step,
/// and the variance the same at every baseline, which moves every eta at once. The
/// baselines and steps are irrational fractions that differ between θ points, so an
/// expression nonlinear in η (`exp(η)`, `|η|`, a polynomial) would have to match an affine
/// one at a dozen unrelated pairs per point to pass. For a polynomial that is exact: at each
/// point the twelve secant slopes of `η², …, η¹²` and a constant are linearly independent
/// (measured for each of the first 16 etas: full rank to 1e-10), so one of degree 12 or
/// less whose slopes all agree is
/// affine. An η-dependent variance
/// (a proportional error on a flat mean) differs between baselines. A coefficient or a
/// variance that is not one number for all θ almost surely differs at a moved θ, even where
/// it agrees at the initial values (a slope θ starting at 0, say).
fn etas_shifting_every_row_alike(
    model: &CompiledModel, population: &Population, params: &ModelParameters, mut alive: Vec<usize>,
) -> Vec<usize> {
    use crate::pk::compute_predictions_with_tv as predict;
    const GOLDEN: f64 = 0.618_033_988_749_895;
    const ROOT2: f64 = 0.414_213_562_373_095;
    const ROOT3: f64 = 0.732_050_807_568_877;
    const ROOT5: f64 = 0.236_067_977_499_790;
    let n_eta = model.n_eta;
    let sd: Vec<f64> = (0..n_eta)
        .map(|k| params.omega.matrix.get((k, k)).map_or(1.0, |v| v.max(0.0).sqrt()).max(0.1))
        .collect();
    // `v` agrees with the first value `slot` saw.
    let admit = |slot: &mut Option<f64>, v: f64| {
        let first = *slot.get_or_insert(v);
        (v - first).abs() <= SAME_SHIFT_RTOL * first.abs()
    };
    let mut moves = vec![false; n_eta];
    for (point, theta) in theta_points(params).into_iter().enumerate() {
        let sigma = sigma_at_point(params, point);
        // One slope size and one variance per θ point: either may depend on θ, never on η.
        // The sign may differ between subjects (`c_i = ±c` adds the same `c²ω²`), never
        // within one.
        let mut slope = vec![None; n_eta];
        let mut own = vec![vec![None; population.subjects.len()]; n_eta];
        let mut variance = None;
        for j in 0..AFFINE_PROBES {
            let (j, p) = (j as f64, point as f64);
            let step = 0.5 + (j * ROOT3 + p * GOLDEN).fract();
            // Each eta its own baseline, so no two can cancel along a shared direction.
            let eta0: Vec<f64> = sd
                .iter()
                .enumerate()
                .map(|(k, s)| {
                    let k = k as f64;
                    s * (3.0 * (j * GOLDEN + p * ROOT2 + k * ROOT5 + 0.5).fract() - 1.5)
                })
                .collect();
            for (i, s) in
                population.subjects.iter().enumerate().filter(|(_, s)| !s.obs_times.is_empty())
            {
                let f0 = predict(model, s, &theta, &eta0);
                let r = crate::stats::residual_error::compute_r_diag_maybe_scaled(
                    &model.error_spec,
                    &f0,
                    &model.error_spec.obs_keys(s),
                    &sigma,
                    model.ruv_obs_mult(s, &theta).as_deref(),
                );
                if !r.iter().all(|&v| admit(&mut variance, v)) {
                    return Vec::new();
                }
                alive.retain(|&k| {
                    let mut eta = eta0.clone();
                    eta[k] += step * sd[k];
                    let f1 = predict(model, s, &theta, &eta);
                    f1.iter().zip(&f0).all(|(&f1, &f0)| {
                        let c = (f1 - f0) / step;
                        admit(&mut own[k][i], c) && admit(&mut slope[k], c.abs())
                    })
                });
                if alive.is_empty() {
                    return alive;
                }
            }
        }
        for &k in &alive {
            moves[k] |= slope[k].is_some_and(|d: f64| d != 0.0);
        }
    }
    // Zero at one θ point is allowed (a free `SCALE * ETA_E0` starting at 0): the eta then
    // drops out there, and is confounded wherever it does not.
    alive.retain(|&k| moves[k]);
    alive
}

/// The σ values [`etas_shifting_every_row_alike`] reads the variance with at θ point
/// `point`: `params.sigma` at the initial point, and every free σ moved up by a fixed
/// fraction between 10% and 30% of `1 + |σ|` at the others, as [`theta_points`] moves θ. A
/// free σ that starts at 0 (`combined(PROP, ADD)` with `PROP ~ 0`) enters the variance
/// there, so its row-to-row shape is seen; a held one keeps its value.
fn sigma_at_point(params: &ModelParameters, point: usize) -> Vec<f64> {
    let values = &params.sigma.values;
    if point == 0 {
        return values.clone();
    }
    values
        .iter()
        .enumerate()
        .map(|(k, &v)| {
            if params.sigma_fixed.get(k).copied().unwrap_or(false) {
                return v;
            }
            let stride = (k + 1) as f64 * 0.618_033_988_75 + point as f64 * 0.414_213_562_37;
            v + (0.1 + 0.2 * stride.fract()) * (1.0 + v.abs())
        })
        .collect()
}

/// The θ points [`etas_shifting_every_row_alike`] checks: `params.theta`, and twice every
/// free θ moved by a fixed fraction between 10% and 30% of `1 + |θ|`, a different one per θ
/// and per point, kept inside its bounds. A FIXed θ keeps its value.
fn theta_points(params: &ModelParameters) -> [Vec<f64>; 3] {
    let moved = |point: usize| -> Vec<f64> {
        let bound = |b: &[f64], i: usize, none: f64| b.get(i).copied().unwrap_or(none);
        params
            .theta
            .iter()
            .enumerate()
            .map(|(i, &t)| {
                if params.theta_fixed.get(i).copied().unwrap_or(false) {
                    return t;
                }
                let stride = (i + 1) as f64 * 0.618_033_988_75 + point as f64 * 0.414_213_562_37;
                let d = (0.1 + 0.2 * stride.fract()) * (1.0 + t.abs());
                let (lo, hi) = (
                    bound(&params.theta_lower, i, f64::NEG_INFINITY),
                    bound(&params.theta_upper, i, f64::INFINITY),
                );
                let (first, second) =
                    if (i + point) % 2 == 0 { (t + d, t - d) } else { (t - d, t + d) };
                [first, second, 0.5 * (t + lo.max(t - d)), 0.5 * (t + hi.min(t + d))]
                    .into_iter()
                    .find(|v| *v > lo && *v < hi && *v != t)
                    .unwrap_or(t)
            })
            .collect()
    };
    [params.theta.clone(), moved(1), moved(2)]
}

/// The one partition count both halves of gate B read (#1082 PR5, decision
/// 6238324099): for a `cs` line on a model with kappa, per kappa-carrying grouping —
/// each nested level with a kappa, or the occasions of a one-level model, with a derived
/// `iov_occasion` rule applied as the fit applies it — the number of subjects whose `cs`
/// blocks group the observation rows exactly as that grouping's groups do (a row in no
/// block is a group of its own). Empty for `ar1`, `car1` and models without kappa.
///
/// On partitions, not names, so `cs by ARMID`, a column numbering the arms across the
/// whole file, matches a kappa at `ARM`.
fn kappa_partition_matches(
    model: &CompiledModel, population: &Population, iov_rule: &IovOccasionRule,
) -> Vec<PartitionMatch> {
    let Some(serial) = &model.residual_serial else {
        return Vec::new();
    };
    if serial.kind != crate::types::ResidualSerialKind::Cs || model.n_kappa == 0 {
        return Vec::new();
    }
    let mut out = Vec::new();
    if let Some(levels) = model.nested_levels() {
        for (l, level) in levels.levels.iter().enumerate() {
            let kappas: Vec<String> = model
                .kappa_names
                .iter()
                .zip(&levels.kappa_level)
                .filter(|(_, &at)| at == l)
                .map(|(k, _)| k.clone())
                .collect();
            if kappas.is_empty() {
                continue;
            }
            let groups = |s: &Subject| {
                let mut class = vec![None; s.obs_times.len()];
                for (g, (_, rows)) in
                    crate::stats::nested_levels::obs_groups_at(levels, s, l).into_iter().enumerate()
                {
                    for j in rows {
                        class[j] = Some(g as u64);
                    }
                }
                canonical_classes(class)
            };
            out.push(partition_match(
                model,
                population,
                format!("the level `{}`", level.name),
                kappas,
                &groups,
            ));
        }
    } else {
        // The occasions the fit will integrate over: a derived rule labels them only when
        // the population is prepared, so apply it here as `fit()` does.
        let derived;
        let pop = if *iov_rule == IovOccasionRule::Column {
            population
        } else {
            let mut p = population.clone();
            apply_iov_occasion_rule(&mut p, iov_rule, false, &mut Vec::new());
            derived = p;
            &derived
        };
        let groups = |s: &Subject| {
            canonical_classes(
                (0..s.obs_times.len()).map(|j| s.occasions.get(j).map(|&o| u64::from(o))).collect(),
            )
        };
        out.push(partition_match(
            model,
            pop,
            "the occasion grouping".to_string(),
            model.kappa_names.clone(),
            &groups,
        ));
    }
    out
}

/// Each row's class, renumbered from 0 in first-row order; `None` is a class of its own.
fn canonical_classes(labels: Vec<Option<u64>>) -> Vec<usize> {
    let mut seen: Vec<u64> = Vec::new();
    let mut fresh = labels.len();
    labels
        .into_iter()
        .map(|l| match l {
            None => {
                fresh += 1;
                fresh
            }
            Some(v) => match seen.iter().position(|s| *s == v) {
                Some(i) => i,
                None => {
                    seen.push(v);
                    seen.len() - 1
                }
            },
        })
        .collect()
}

/// In how many subjects of `pop` the `correlation` line's blocks group the observation rows
/// exactly as `groups` does (a row in no block is a class of its own), for gate B and its
/// subject-level twin (#2928).
fn partition_match(
    model: &CompiledModel, pop: &Population, grouping: String, effects: Vec<String>,
    groups: &dyn Fn(&Subject) -> Vec<usize>,
) -> PartitionMatch {
    let blocks = |s: &Subject| {
        canonical_classes(
            crate::stats::residual_error::residual_groups(model, s)
                .into_iter()
                .map(|g| (g != 0).then_some(u64::from(g)))
                .collect(),
        )
    };
    // Per subject: `Some(true)` when the two partitions agree on a class of two or more
    // rows (an off-diagonal both would add), `Some(false)` when they differ, and `None`
    // when they agree only trivially — every row its own class (a one-observation
    // subject, say). `cs` adds no covariance there, so such a subject identifies nothing
    // either way and is in neither count.
    let verdicts: Vec<bool> = pop
        .subjects
        .iter()
        .filter_map(|s| {
            // One row: nothing to correlate, whatever its labels say.
            if s.obs_times.len() < 2 {
                return None;
            }
            let (g, b) = (groups(s), blocks(s));
            if g != b {
                return Some(false);
            }
            let shared_pair = g.iter().enumerate().any(|(j, c)| g[j + 1..].contains(c));
            shared_pair.then_some(true)
        })
        .collect();
    PartitionMatch {
        grouping,
        effects,
        matched: verdicts.iter().filter(|&&m| m).count(),
        observed: verdicts.len(),
    }
}

/// What `residual_correlation_range` checks ρ's range on.
#[derive(Clone, Copy)]
enum RhoRange {
    /// A free θ, searched within `[lo, hi]`: the rail applies.
    Bounds(f64, f64),
    /// A single value — a `FIX`ed θ at fit time, or the value simulated at.
    Value(f64),
}

/// `E_RESIDUAL_CORRELATION_RANGE` (#1081): ρ's range must keep every block's `R`
/// positive definite — compound symmetry over `n` rows needs `ρ > −1/(n−1)`,
/// `ar1` needs `|ρ| < 1`, `car1` needs `0 ≤ ρ < 1` (`ρ^Δt` is undefined for a
/// negative `ρ` and a non-integer `Δt`) — and a free `ρ` stays inside the rail
/// [`RESIDUAL_CORRELATION_RAIL`]. `what(side)` names the offending number, e.g.
/// "the lower bound of theta RHO is -0.2". One body for fit (bounds, or the value of
/// a `FIX`ed θ) and simulate (the value drawn at), so the two refuse the same values
/// with the same text (#1976).
fn residual_correlation_range(
    model: &CompiledModel, population: &Population, line: &str, range: RhoRange,
    what: &dyn Fn(&str) -> String,
) -> Vec<Diagnostic> {
    let Some(serial) = &model.residual_serial else {
        return Vec::new();
    };
    let rho = model.theta_names.get(serial.rho_theta).cloned().unwrap_or_default();
    let (lo, hi) = match range {
        RhoRange::Bounds(lo, hi) => (lo, hi),
        RhoRange::Value(v) => (v, v),
    };
    let err = |msg: String| Diagnostic::error("E_RESIDUAL_CORRELATION_RANGE", msg);
    let mut diags = Vec::new();
    // Positive definiteness at the most demanding block.
    if serial.kind == crate::types::ResidualSerialKind::Cs {
        let mut largest: Option<(usize, &Subject, usize)> = None;
        for subject in &population.subjects {
            for block in residual_blocks(model, subject) {
                if largest.is_none_or(|(n, _, _)| block.len() > n) {
                    largest = Some((block.len(), subject, block[0]));
                }
            }
        }
        if let Some((n, subject, row)) = largest.filter(|(n, _, _)| *n >= 2) {
            let floor = -1.0 / (n as f64 - 1.0);
            if lo <= floor {
                diags.push(err(format!(
                    "`{line}`: {}, but subject {} has {n} rows in the block {}, and compound \
                     symmetry over {n} rows is a valid covariance only for ρ in \
                     (−1/({n}−1), 1) = ({floor:.4}, 1). Keep ρ above {floor:.4}.",
                    what("lower"),
                    subject.id,
                    residual_block_key(model, subject, row)
                )));
            }
        }
    }
    if serial.kind == crate::types::ResidualSerialKind::Car1 && (lo < 0.0 || lo.is_nan()) {
        diags.push(err(car1_negative_rho_message(line, &what("lower"))));
    }
    match range {
        RhoRange::Value(_) => {
            if lo.abs() >= 1.0 || lo.is_nan() {
                diags.push(err(format!(
                    "`{line}`: {}; a correlation must lie strictly between −1 and 1.",
                    what("lower")
                )));
            }
        }
        RhoRange::Bounds(..) => {
            for (side, v) in [("lower", lo), ("upper", hi)] {
                if v.abs() > RESIDUAL_CORRELATION_RAIL {
                    diags.push(err(format!(
                        "`{line}`: {}. A free correlation is kept within \
                         ±{RESIDUAL_CORRELATION_RAIL}, because as |ρ| approaches 1 the rows of a \
                         block become collinear and R numerically singular. Bound theta {rho} \
                         within ±{RESIDUAL_CORRELATION_RAIL}, or FIX it to hold a value closer to \
                         ±1.",
                        what(side)
                    )));
                }
            }
        }
    }
    diags
}

/// Data-dependent admissibility of a `correlation` line (#1081): the data checks of
/// [`check_residual_correlation_data`] (`E_RESIDUAL_CORRELATION_RESET` / `_TIES`),
/// then `E_RESIDUAL_CORRELATION_RANGE` on the θ's bounds when it is free and on its
/// value when it is `FIX`ed.
fn check_residual_correlation(
    model: &CompiledModel, population: &Population, params: &ModelParameters,
) -> Vec<Diagnostic> {
    let (Some(serial), Some(line)) = (&model.residual_serial, residual_correlation_line(model))
    else {
        return Vec::new();
    };
    let p = params;
    let i = serial.rho_theta;
    let rho = model.theta_names.get(i).cloned().unwrap_or_default();
    let fixed = p.theta_fixed.get(i).copied().unwrap_or(false);
    let range = if fixed {
        RhoRange::Value(p.theta.get(i).copied().unwrap_or(f64::NAN))
    } else {
        RhoRange::Bounds(
            p.theta_lower.get(i).copied().unwrap_or(f64::NEG_INFINITY),
            p.theta_upper.get(i).copied().unwrap_or(f64::INFINITY),
        )
    };
    let what = |side: &str| match range {
        RhoRange::Value(v) => format!("theta {rho} is fixed at {v}"),
        RhoRange::Bounds(lo, hi) => {
            format!("the {side} bound of theta {rho} is {}", if side == "lower" { lo } else { hi })
        }
    };
    let mut diags = check_residual_correlation_data(model, population);
    diags.extend(residual_correlation_range(model, population, &line, range, &what));
    diags
}

/// `W_RESIDUAL_CORRELATION_INERT` (#1081): a `correlation` line under which no
/// block holds two observations couples nothing, so its `ρ` is not in the
/// likelihood at all.
fn residual_correlation_inert(model: &CompiledModel, population: &Population) -> Vec<Diagnostic> {
    let Some(line) = residual_correlation_line(model) else {
        return Vec::new();
    };
    let coupled =
        population.subjects.iter().any(|s| residual_blocks(model, s).iter().any(|b| b.len() >= 2));
    if coupled {
        return Vec::new();
    }
    vec![Diagnostic::warning(
        "W_RESIDUAL_CORRELATION_INERT",
        &format!(
            "`{line}`: no block holds more than one observation (one row per group), so no two \
             rows are correlated and ρ does not enter the likelihood: it cannot be estimated and \
             stays at its initial value. Check that the `by` column(s) group the rows you meant \
             to correlate."
        ),
    )]
}

/// Whether any stage of the run searches, so a start clamped into its box is **held** there rather
/// than scored once.
///
/// `maxiter > 0` always searches. At `maxiter = 0` a stage searches unless its estimator reads that
/// as `MAXEVAL=0` (`EstimationMethod::evaluates_at_maxiter_zero`, the engine's own list; a local
/// list missed `vi`, which searches at `maxiter = 0`, #2865). Not
/// `!FitOptions::evaluation_only_run()`: that also counts a standalone `imp_eval_only` /
/// `agq_eval_only` run as evaluation-only at any `maxiter`, which the start-side checks never exempted.
fn outer_search_runs(options: &FitOptions) -> bool {
    if options.outer_maxiter > 0 {
        return true;
    }
    options.method_chain().iter().any(|m| !m.evaluates_at_maxiter_zero())
}

/// Which declaration a flagged variance coordinate came from — the keyword the
/// user has to go and edit.
enum VarianceDecl {
    /// A `Ω` diagonal. `correlated: true` is a `block_omega` diagonal that
    /// really has off-diagonals, so `L_ii` carries them and no single declared
    /// variance describes it; `block_declared` is how the line is *spelled*.
    /// The two differ only for a one-eta `block_omega (NAME) = [v]` — a block
    /// declaration with no correlations — which is why they are separate fields
    /// rather than one bool (#1394).
    Omega { correlated: bool, block_declared: bool },
    /// An `Ω_IOV` diagonal. `correlated: true` is a `block_kappa` (IOV Option B)
    /// diagonal — correlated exactly like a `block_omega`, and reported the same
    /// way. Same split as [`VarianceDecl::Omega`].
    Kappa { correlated: bool, block_declared: bool },
    /// A `[mixture]` per-class Ω override (#977): its 1-based class, and the
    /// **declared** base eta name. Not the packed coordinate's display name —
    /// `coordinate_names` reports `ETA_CL_MIX2` for this slot, which appears
    /// nowhere in the model file, so echoing it would send the user looking for
    /// a declaration that does not exist.
    MixtureOmega { class: usize, eta: String },
}

impl VarianceDecl {
    /// How the declaration is spelled in the model file — the text the user
    /// would grep for. A mixture override is written `omega(k) NAME ~ v`
    /// *inside* `[mixture]`, so the block name is not part of the line.
    fn keyword(&self) -> String {
        match self {
            VarianceDecl::Omega { .. } => "omega".to_string(),
            VarianceDecl::Kappa { .. } => "kappa".to_string(),
            VarianceDecl::MixtureOmega { class, .. } => format!("omega({class})"),
        }
    }

    /// The `[block]` the declaration lives in. A mixture Ω override is declared
    /// in `[mixture]`, not `[parameters]` — and `validate_model_file` turns this
    /// into the header line `ferx check` prints and the JSON report carries, so
    /// getting it wrong sends the reader to a block whose own `omega` line is
    /// fine.
    fn block(&self) -> &'static str {
        match self {
            VarianceDecl::Omega { .. } | VarianceDecl::Kappa { .. } => "parameters",
            VarianceDecl::MixtureOmega { .. } => "mixture",
        }
    }

    /// The `block_omega` / `block_kappa` keyword, for a declaration spelled as a
    /// block. `None` for a diagonal `omega` / `kappa` line and for a mixture
    /// override.
    ///
    /// Ω_IOV's block spelling is `block_kappa`, not `block_omega`: both take
    /// the same message arm — the cause and the remedy are identical — but
    /// quoting the wrong keyword names a block the reader did not write and
    /// cannot find. Pinned by the sibling `near_singular_block_*` tests, which
    /// assert the keyword each way round.
    fn block_keyword(&self) -> Option<&'static str> {
        match self {
            VarianceDecl::Omega { block_declared: true, .. } => Some("block_omega"),
            VarianceDecl::Kappa { block_declared: true, .. } => Some("block_kappa"),
            _ => None,
        }
    }

    /// The keyword for the arm that reports a **near-singular block**, only when the eta actually has
    /// off-diagonals.
    ///
    /// Not the same predicate as [`Self::block_keyword`]: `block_omega (ETA_CL) = [0.0]` is spelled as a
    /// block but correlated with nothing, so "it is the correlations that do this" would be false. It gets
    /// the declared-zero arm in its own block spelling (#1394). Deliberately **not** routed through
    /// `block_keyword`: an `OmegaMatrix` rebuilt from a bare matrix (`from_matrix`, the ferx-r entry
    /// points) records no provenance but its off-diagonals are real. Correlation is a property of the
    /// matrix and always knowable; the spelling is not.
    fn correlated_block_keyword(&self) -> Option<&'static str> {
        match self {
            VarianceDecl::Omega { correlated: true, .. } => Some("block_omega"),
            VarianceDecl::Kappa { correlated: true, .. } => Some("block_kappa"),
            _ => None,
        }
    }
}

impl VarianceDecl {
    /// The **zero declaration** as it would be written in the model file, value
    /// included: `omega ETA_CL ~ 0.0`, `kappa KAPPA_CL ~ 0.0`,
    /// `omega(2) ETA_CL ~ 0.0`, or `block_omega (ETA_CL) = [0.0]`.
    ///
    /// The value is part of the string because the two spellings do not share a
    /// shape: a diagonal line takes `~ v` and a block takes `= [lower triangle]`,
    /// so a keyword-only prefix cannot be completed by the caller. Both put
    /// `FIX` last, which is what lets [`fix_suggestion`] append it to either.
    ///
    /// `coord_name` is the packed coordinate's display name, used for every
    /// declaration whose slot and declaration share a name.
    fn zero_declaration(&self, coord_name: &str) -> String {
        match self {
            VarianceDecl::MixtureOmega { class, eta } => format!("omega({class}) {eta} ~ 0.0"),
            // Only a one-eta block reaches here spelled as a block: a correlated
            // one is taken by the near-singular arm, which quotes no declaration.
            _ => match self.block_keyword() {
                Some(kw) => format!("{kw} ({coord_name}) = [0.0]"),
                None => format!("{} {coord_name} ~ 0.0", self.keyword()),
            },
        }
    }

    /// What to call the random effect in prose. Same reasoning as
    /// [`Self::zero_declaration`]: a mixture override's packed coordinate is
    /// displayed as `ETA_CL_MIX2`, but the eta the user declared and reasons
    /// about is `ETA_CL`.
    fn subject_name(&self, coord_name: &str) -> String {
        match self {
            VarianceDecl::MixtureOmega { eta, .. } => eta.clone(),
            _ => coord_name.to_string(),
        }
    }
}

/// The remedy line, spelled the way the declaration actually parses — including
/// a one-eta `block_omega (NAME) = [0.0] FIX`, which is an edit to the line the
/// user wrote rather than a rewrite into a different declaration form (#1394).
fn fix_suggestion(decl: &VarianceDecl, coord_name: &str, trailer: &str) -> String {
    format!("write `{} FIX`{trailer}", decl.zero_declaration(coord_name))
}

/// Does this coordinate sit **exactly** on the regularisation floor — the one
/// value a declared `0.0` produces on a diagonal Ω? Exact on purpose:
/// `0.0 + 1e-8` is bit-exactly `1e-8`, while a declared `1e-9` is
/// positive-definite, is never regularised, and lands strictly below it.
fn rail_variance_is_the_floor(template: &ModelParameters, i: usize) -> bool {
    crate::estimation::parameterization::coordinate_values(template)
        .get(i)
        .is_some_and(|&v| v == OMEGA_REGULARIZATION_FLOOR)
}

/// The declaration behind each packed coordinate that holds **a variance the optimizer can clamp
/// against a collapse rail** (exactly the `OmegaDiagonal` coordinates), in
/// [`pack_params`](crate::estimation::parameterization::pack_params) order. `None` for θ, Σ, Ω
/// off-diagonals and the `block_sigma` ρ slots.
///
/// This is `check_variance_init_rails`'s **only** filter, deliberately: an earlier version also tested
/// `coordinate_kinds` in the loop and the two gates covered for each other so completely that deleting
/// either left every test green. One gate, so a mutation to it reddens.
///
/// `coordinate_kinds` decides *whether* a coordinate qualifies; the segment boundaries only decide
/// *which keyword* to print, from [`packed_segments`](crate::estimation::parameterization) (the one
/// derivation of the packed layout, #1252). All three arms (`omega`, `kappa`, `[mixture] omega(2)`) are
/// pinned by a sibling test asserting the keyword.
fn variance_decl_by_coordinate(template: &ModelParameters) -> Vec<Option<VarianceDecl>> {
    use crate::estimation::parameterization::{
        coordinate_kinds, omega_block_declared_mask, omega_correlated_diagonal_mask,
        packed_segments, PackedCoordKind,
    };

    let segs = packed_segments(template);
    let iov_end = segs.mixture_omega_start();
    // Both facts are per **eta**, not per matrix (#1394). A `block_omega`
    // anywhere in the model makes `omega.diagonal` false for every coordinate,
    // so keying the message on the matrix flag gave a diagonally-declared eta
    // the block wording — advice to "lower the covariances involving" an eta
    // that has none, and, worse, in place of the `~ 0.0 FIX` repair this check
    // exists to hand out (#1229).
    //
    // They are two masks rather than one because they answer two questions that
    // agree on every block of two or more etas and come apart on a one-eta
    // `block_omega (NAME)`: whether the *correlations* explain `L_ii` (they
    // cannot, with no off-diagonals) and how the line is *spelled* (as a block).
    let correlated = omega_correlated_diagonal_mask(template);
    let block_declared = omega_block_declared_mask(template);

    coordinate_kinds(template)
        .iter()
        .enumerate()
        .map(|(i, kind)| {
            if *kind != PackedCoordKind::OmegaDiagonal {
                return None;
            }
            // One lookup each covers Ω and Ω_IOV alike: both masks are
            // packed-length and mark both segments.
            let correlated = correlated.get(i).copied().unwrap_or(false);
            let block_declared = block_declared.get(i).copied().unwrap_or(false);
            if i < segs.sigma_start() {
                Some(VarianceDecl::Omega { correlated, block_declared })
            } else if i < iov_end {
                Some(VarianceDecl::Kappa { correlated, block_declared })
            } else {
                // A `[mixture]` Ω override (#977): one packed scalar each, in
                // `omega_override_addr` order, immediately after the Ω_IOV
                // segment. `map` rather than `expect` so a hand-built
                // `ModelParameters` whose addresses disagree with its packed
                // length degrades to no diagnostic instead of panicking.
                template
                    .mixture
                    .as_ref()
                    .and_then(|mix| mix.omega_override_addr.get(i - iov_end))
                    .map(|&(class_0based, eta_idx)| VarianceDecl::MixtureOmega {
                        class: class_0based + 1,
                        eta: template
                            .omega
                            .eta_names
                            .get(eta_idx)
                            .filter(|n| !n.is_empty())
                            .cloned()
                            .unwrap_or_else(|| format!("OMEGA({},{})", eta_idx + 1, eta_idx + 1)),
                    })
            }
        })
        .collect()
}

/// Reject a **free** variance whose initial value packs onto (or below) the optimizer's own lower
/// rail, where it is clamped and cannot be estimated (#1229).
///
/// Data-independent: a property of the initial parameters alone, so `ferx check model.ferx` reports
/// it without `--data` and `fit()` refuses before the first objective evaluation.
///
/// # The predicate
///
/// `packed[i] <= lower[i]` on a **free** Ω / Ω_IOV / mixture-Ω **diagonal** coordinate, computed from
/// the real [`pack_params`](crate::estimation::parameterization::pack_params) /
/// [`compute_bounds`](crate::estimation::parameterization::compute_bounds) / `packed_fixed_mask`
/// rather than the declared variance, because:
///
/// * a `block_omega` diagonal's `L_ii` depends on the block's off-diagonals;
/// * the parse regularises a non-PD Ω, so a declared `0.0` arrives as `OMEGA_REGULARIZATION_FLOOR`;
/// * `compute_bounds` pins a `FIX`-ed coordinate with `lower == upper == packed`, so `packed <= lower`
///   is **true for every `FIX`-ed variance** and the `packed_fixed_mask` consult is what keeps
///   `omega ETA_CL ~ 0.0 FIX` (the documented way to declare no variability) from being rejected.
///
/// # Scope
///
/// **Σ is deliberately excluded**, measured: a free `sigma PROP_ERR ~ 0.0 (sd)` packs to
/// `ln(1e-10) = -23`, is clamped onto its own `-8` rail and *recovers the base optimum exactly* on the
/// #1229 warfarin arm. The Σ rail does not trap.
///
/// # Why an error rather than a warning
///
/// NM-TRAN rejects the equivalent stream (error 76, `INITIAL ESTIMATE OF VARIANCE CANNOT BE ZERO
/// UNLESS FIXED`), and on the #1229 warfarin arm every ferx *default* path fails from this start:
/// `foce`×`bobyqa` and `foce`×`lbfgs` collapse at the `-6` rail (TVV 10× off), `saem` collapses, `gn`
/// never moves, and #1227's one-subject fixture ran away to `+6` (ω² ≈ 1.6e5). Two combinations escape
/// (`foce`×`slsqp`, `focei`×`lbfgs`), so the message does not claim impossibility. `focei`×`bobyqa`
/// half-collapses (ω² 1e-5, σ 15% high) while reporting `converged: true`, so a warning nobody reads
/// is no better than the post-hoc `parameter_at_runaway_guard`, which blames the data.
pub(crate) fn check_variance_init_rails(
    init_params: &ModelParameters, options: &FitOptions,
) -> Vec<Diagnostic> {
    use crate::estimation::parameterization::{coordinate_names, pack_with_bounds, PackedStart};

    // A clamped start is only trapped when something searches — an eval-only
    // run clamps too, it just does not hold. See `outer_search_runs`.
    if !outer_search_runs(options) {
        return Vec::new();
    }

    let PackedStart {
        packed,
        bounds,
        fixed,
        // #1307's pack-move list is not this caller's object.
        moves: _,
    } = pack_with_bounds(init_params);
    let decls = variance_decl_by_coordinate(init_params);
    // Built only if something actually fires: `coordinate_names` allocates a
    // `String` per coordinate, and this runs on the successful path of every
    // fit — including each of a bootstrap's replicates and each candidate in a
    // model search.
    let mut names: Option<Vec<String>> = None;

    let mut diags = Vec::new();
    for i in 0..packed.len() {
        // `decls` is the scope gate — `Some` exactly on the Ω / Ω_IOV /
        // mixture-Ω diagonals — and it is the only one, so a mutation to it
        // reddens a test rather than being covered by a second filter.
        //
        // A coordinate any one of the parallel vectors is too short to describe
        // cannot be judged. `ModelParameters` is public and every producer in
        // the crate keeps these in lockstep, so that arm only guards a
        // hand-built one against a panic here.
        let (Some(&p), Some(&lo), Some(&is_fixed), Some(Some(decl))) =
            (packed.get(i), bounds.lower.get(i), fixed.get(i), decls.get(i))
        else {
            continue;
        };
        if is_fixed || p > lo {
            continue;
        }
        let names = names.get_or_insert_with(|| coordinate_names(init_params));
        let name = names.get(i).cloned().unwrap_or_else(|| format!("#{i}"));
        let declaration = decl.zero_declaration(&name);
        let name = decl.subject_name(&name);

        // The variance **on this coordinate**: `L_ii²`, reconstructed from the
        // packed value that was just compared against the rail. Deliberately not
        // `coordinate_values[i]`, which is the natural-scale Ω variance: for a
        // diagonal Ω the two agree, but for a `block_omega` `L_ii` also carries
        // the off-diagonals, and quoting the declared variance there produces a
        // message that contradicts itself — measured on
        // `block_omega (ETA_CL, ETA_V) = [0.09, 0.089997, 0.09]`, where it read
        // "initial variance 9e-2 … every variance ≤ 6.14e-6 lands there".
        let rail_variance = (2.0 * p).pexp();

        // Every message describes the coordinate the optimizer clamps, never a
        // declaration the check cannot see. Three shapes, in decreasing
        // confidence about what the user actually wrote.
        let (message, suggestion) = if let Some(block_kw) = decl.correlated_block_keyword() {
            // A `block_omega` diagonal. The declared variances may all be
            // perfectly ordinary — it is the *correlation* that drives `L_ii`
            // to zero — so naming a per-eta variance here would point away from
            // the fix.
            (
                format!(
                    "the `{block_kw}` Cholesky diagonal for {name} starts at L = {l:.3e} \
                     (L² = {rail_variance:.3e}), which packs to ln(L) = {p:.2} — at or below \
                     the optimizer's lower bound of {lo:.1}, where the start is clamped and \
                     cannot be estimated from. In a block it is the **correlations** that do \
                     this: `L_ii` is what is left of {name}'s variance after the off-diagonals \
                     are accounted for, so a near-singular block drives it to zero even when \
                     every declared variance is ordinary. Reduce the declared covariances \
                     involving {name} (or raise its variance) so the block is better \
                     conditioned, or `FIX` the block if it is meant to be degenerate.",
                    l = p.pexp(),
                ),
                format!(
                    "the block is near-singular in {name}: lower the covariances involving it, \
                     or `FIX` the block"
                ),
            )
        } else if rail_variance_is_the_floor(init_params, i) {
            // A **diagonal** source sitting *exactly* on the regularisation
            // floor — diagonal because every block element was taken by the arm
            // above, leaving only `omega`, `kappa` and a `[mixture] omega(k)`
            // override (which the parser only permits over a diagonal base Ω).
            // On a diagonal any positive declared variance is PD and survives
            // the parse verbatim, so landing exactly on the floor means the
            // declaration was zero (or the indistinguishable literal `1e-8`).
            // This is the only shape where quoting `~ 0.0` back at the user, and
            // citing NM-TRAN's *zero*-variance refusal, are both sound.
            (
                format!(
                    "`{declaration}` declares no variability but is not `FIX`-ed, so \
                     the optimizer is asked to estimate a variance from a start it cannot \
                     leave: the zero is regularised to {OMEGA_REGULARIZATION_FLOOR:e}, whose \
                     packed coordinate ln(L) = {p:.2} lies below its own lower bound of \
                     {lo:.1}, and the start is clamped onto that rail. From there the \
                     coordinate stays collapsed or walks to the opposite rail (variance ≈ \
                     1.6e5), and the population estimates move with it. Add `FIX` if {name} \
                     should carry no variability, or give it a real starting variance \
                     (≥ 1e-5). NONMEM rejects the same declaration outright: `INITIAL \
                     ESTIMATE OF VARIANCE CANNOT BE ZERO UNLESS FIXED`."
                ),
                fix_suggestion(decl, &name, ", or start it at 0.09"),
            )
        } else {
            // Everything else: a tiny-but-positive diagonal start or a regularised indefinite matrix. The declared
            // value is not recoverable, so only the coordinate is described. The cliff comes from `lo`, **this
            // coordinate's** lower bound out of the box `pack_with_bounds` built above, not from a rail constant or
            // a decimal (`6.144_212_353_328_21e-6`, `exp(2·-6)` typed out in another file, quoted a rail it had no
            // link to, #1242). `rail_variance_at` is only the conversion and is pinned at non-default rails
            // (#1408).
            let cliff = crate::estimation::parameterization::rail_variance_at(lo);
            (
                format!(
                    "{name} starts at a variance of {rail_variance:.3e} on the optimizer's \
                     scale (ln(L) = {p:.2}), at or below its lower bound of {lo:.1} — every \
                     variance ≤ {cliff:.2e} lands on that rail — so the start is \
                     clamped there and the coordinate cannot be estimated from it. Start \
                     {name} at ≥ 1e-5, or `FIX` it if it should carry no variability. NONMEM \
                     accepts such a start but collapses it to ≈ 1e-9, which is the same \
                     no-variability model spelled less clearly."
                ),
                fix_suggestion(decl, &name, ", or start it at ≥ 1e-5"),
            )
        };
        diags.push(
            Diagnostic::error("E_OMEGA_INIT_AT_RAIL", message)
                .with_block(decl.block())
                .with_suggestion(suggestion),
        );
    }
    diags
}

#[cfg(test)]
#[path = "tests/variance_init_rail_tests.rs"]
mod variance_init_rail_tests;

#[cfg(test)]
#[path = "tests/parameter_prior_check_tests.rs"]
mod parameter_prior_check_tests;

#[cfg(all(test, feature = "nn"))]
#[path = "tests/nn_bare_output_start_tests.rs"]
mod nn_bare_output_start_tests;
#[cfg(all(test, feature = "nn"))]
#[path = "tests/nn_input_scale_tests.rs"]
mod nn_input_scale_tests;

/// Reject a `prior(...)` declaration that cannot be applied (#254).
///
/// **This is the gate**, with two call sites that must stay in step: `api::fit::fit_inner` runs it
/// before any optimizer (so a prior reaching `build_prior_set` was checked against the layout the
/// optimizer packs) and [`validate_model_file`] runs it so `ferx check` refuses exactly the models
/// `fit()` refuses. It needs no dataset.
///
/// Three failure classes, all errors: an unapplied or half-applied prior is invisible (the fit still
/// converges and reports estimates).
pub(crate) fn check_parameter_priors(
    model: &CompiledModel, init_params: &ModelParameters, options: &FitOptions,
) -> Vec<Diagnostic> {
    if model.priors.is_empty() && model.prior_from_fit.is_none() {
        return Vec::new();
    }

    // 1. The prior does not resolve — unknown name, a FIXed parameter, a block
    //    element, a duplicate, or (#254 phase 2) a `[priors] from_fit` that is
    //    missing, unreadable, or lands no prior at all. `PriorSet::build`
    //    produces the message; this function only decides the severity and the
    //    code.
    let n_priors = match crate::estimation::priors::PriorSet::build(model, init_params) {
        Ok(set) => set.len(),
        Err(msg) => {
            return vec![Diagnostic::error("E_PRIOR_UNRESOLVED", msg)
                .with_block("parameters")
                .with_suggestion(
                    "A prior must name a `theta`, `omega`, `sigma` or `kappa` declared in \
                     `[parameters]` that is estimated (not `FIX`) and does not belong to a \
                     `block_omega` / `block_sigma` / `block_kappa`.",
                )]
        }
    };

    // 2. The last stage that *estimates* cannot apply priors.
    //
    //    Not `chain.last()`: a trailing evaluation-only stage (`imp` under `imp_eval_only`, `laplace`
    //    under `agq_eval_only`) consumes the preceding stage's parameters and runs no optimizer. The
    //    literal last stage is wrong both ways: `[saem, laplace]` + `agq_eval_only` would be accepted
    //    (nothing applied the prior) and `[focei, imp]` + `imp_eval_only` rejected (FOCEI applied it).
    //    `covariance_stage` is the same predicate that decides which stage owns the covariance step, so
    //    the two cannot disagree.
    let Some(last) = options.covariance_stage() else {
        return Vec::new();
    };
    if !applies_parameter_priors(last) {
        return vec![Diagnostic::error(
            "E_PRIOR_METHOD_UNSUPPORTED",
            format!(
                "A prior is in force on {} parameter(s), but the last estimating stage \
                 (`{}`) does not apply parameter priors — the fit would silently return the \
                 unpenalized maximum-likelihood estimates.",
                n_priors,
                last.label(),
            ),
        )
        .with_block("parameters")
        .with_suggestion(
            "Priors are applied by the FOCE family (foce, focei, laplace, gn, gn_hybrid). \
             Use one of those as the last estimating stage — chaining is fine, e.g. \
             `method = [saem, focei]` — or remove the prior declarations.",
        )];
    }

    // 3. The requested covariance estimator cannot carry the prior.
    //
    //    `S` is a sum over *subjects* and a prior has no subject decomposition (one score for the whole
    //    population), so nothing assembled from `S` can represent it; only `R` carries the prior's
    //    curvature. `s` is the obvious case (`S⁻¹` is the unpenalized information). `rsr` is subtler:
    //    `R⁻¹ S R⁻¹` puts two prior-shrunk `R⁻¹` factors around a prior-free `S`, matching neither
    //    estimator and under-stating the SE on every priored coordinate by roughly the square of the
    //    shrinkage. A wrong-by-construction robust SE is worse than none, so this is an error, and the `s`
    //    diagnostic below must not recommend `rsr` as the safe alternative.
    if options.run_covariance_step {
        let method = options.covariance_method;
        let detail = match method {
            crate::types::CovarianceMethod::CrossProduct => Some((
                "s",
                "`S⁻¹` is the score cross-product alone, so the reported standard errors \
                 would be the unpenalized ones.",
            )),
            crate::types::CovarianceMethod::Sandwich => Some((
                "rsr",
                "the `R⁻¹ S R⁻¹` sandwich wraps a prior-free `S` in two prior-shrunk `R⁻¹` \
                 factors, so the reported standard errors are neither the penalized nor the \
                 unpenalized ones — they are systematically too small on every priored \
                 coordinate.",
            )),
            crate::types::CovarianceMethod::Hessian => None,
        };
        if let Some((name, why)) = detail {
            return vec![Diagnostic::error(
                "E_PRIOR_COV_METHOD_UNSUPPORTED",
                format!(
                    "`covariance_method = {name}` cannot represent a parameter prior: `S` is a \
                     sum of per-subject scores, and a prior contributes one score for the whole \
                     population rather than one per subject — {why}"
                ),
            )
            .with_block("fit_options")
            .with_suggestion(
                "Use `covariance_method = r` (the default, whose Hessian carries the prior's \
                 curvature), or set `covariance = false`.",
            )];
        }
    }

    Vec::new()
}

/// Whether an estimation method's optimizer applies parameter priors (#254).
///
/// The FOCE family does: every outer optimizer under `foce` / `focei` / `laplace` (NLopt, built-in
/// BFGS, trust-region) and both Gauss–Newton variants minimise a packed objective the penalty is
/// added to. SAEM (closed-form M-step would need a conjugate MAP update), IMP/IMPMAP (Monte-Carlo
/// M-step would need penalizing; planned), Bayes (already carries its own Ω prior) and VI do not.
pub(crate) fn applies_parameter_priors(method: crate::types::EstimationMethod) -> bool {
    use crate::types::EstimationMethod as M;
    matches!(method, M::Foce | M::FoceI | M::Laplace | M::FoceGn | M::FoceGnHybrid)
}

/// The `W_` token carried inside the message text of every start-outside-the-box
/// *warning*, so [`crate::types::classify_warning`] can recover
/// `WarningCode::InitOutsideBounds` from the flat string `fit()` stores.
///
/// A token rather than a prose match, following `W_ABSORPTION_TWIN_DECLINED`:
/// the nearest prose arm is `"optimizer bound"` → `BoundaryEstimate`, whose
/// category drives `bootstrap`'s `skip_estimate_near_boundary` and
/// `Strictness::reject_on_boundary`, both on by default. A message that drifted
/// into that arm would silently drop bootstrap replicates.
const START_OUT_OF_BOX_TOKEN: &str = "W_INIT_OUTSIDE_BOUNDS";

/// The `W_` token carried inside the message text of every *not representable*
/// warning (#1307), so [`crate::types::classify_warning`] can recover
/// [`crate::types::WarningCode::InitNotRepresentable`] from the flat string
/// `fit()` stores.
///
/// A separate token from [`START_OUT_OF_BOX_TOKEN`] because the two answer
/// different questions and a consumer must be able to tell them apart: that one
/// fires on a start the box moved, this one on a value the packer moved before
/// any box existed — and every coordinate this one names is, by construction,
/// *inside* its box. `classify_warning` tests this token first, because the
/// message below names the other one when it explains that silence.
const NOT_REPRESENTABLE_TOKEN: &str = "W_INIT_NOT_REPRESENTABLE";

/// The `W_` token of the evaluation-only half of `E_THETA_INIT_OUTSIDE_BOUNDS`
/// (#2865): a `theta` start outside its own declared range on a run that does
/// not search (`maxiter = 0`), which is clamped and scored at the bound.
///
/// Its own token, not [`START_OUT_OF_BOX_TOKEN`]: that one names an internal
/// rail the user never wrote, this one a bound they declared, and the remedies
/// differ. Both classify as `WarningCode::InitOutsideBounds` — a start the box
/// moved — through separate arms of [`crate::types::classify_warning`], because
/// neither token is a substring of the other.
const THETA_START_EVAL_ONLY_TOKEN: &str = "W_THETA_INIT_OUTSIDE_BOUNDS";

/// Report an initial estimate that packs **strictly outside** its own box and is therefore silently
/// moved by `clamp_to_bounds` before the first objective evaluation (#1251).
///
/// Data-independent, like [`check_variance_init_rails`] (`ferx check model.ferx` reports it without
/// `--data`).
///
/// # Severity, and where each verdict comes from
///
/// | coordinate | whose bound | verdict |
/// |---|---|---|
/// | any coordinate whose box is **empty** (`lower > upper`) | either | **error**, and not exempt at `maxiter = 0` |
/// | any coordinate the **packer itself** altered (#1307) | ferx's | warning, and not exempt at `maxiter = 0` |
/// | θ strictly outside its **declared** lower / upper | the user's | **error** when a search runs; warning `W_THETA_INIT_OUTSIDE_BOUNDS` on an evaluation-only run (#2865) |
/// | θ above the hidden `1e9` cap | ferx's | warning |
/// | Ω / Ω_IOV / mixture-Ω **diagonal**, below `−6` | ferx's | *not reported here* — [`check_variance_init_rails`] owns it, as an error (#1229) |
/// | Ω / Ω_IOV / mixture-Ω **diagonal**, above `+6` | ferx's | warning |
/// | Ω off-diagonal, outside `±10` | ferx's | warning |
/// | Σ, outside `[−8, 5]` | ferx's | warning |
///
/// The hidden `1e-10` **floor** has no *box* row: `packed = max(θ, 1e-10).ln()` is floored identically
/// to the bound, so a start below it compares *equal*, and a declared range entirely below it empties
/// the box (first row, #1309). The second row reports it from the other side ("did the declared number
/// survive the pack", #1307); a coordinate may be reported by both. So `W_INIT_OUTSIDE_BOUNDS` staying
/// silent does **not** mean the declared values reached the optimizer, which is why the packer row has
/// its own token, `W_INIT_NOT_REPRESENTABLE`.
///
/// The same flooring is why the **declared** θ row is judged on the natural scale: `theta TVCL(-5.0,
/// 0.0, 10.0)` packs to `packed == lower == ln(1e-10)`, so a packed comparison sees a start on its
/// bound and says nothing, while the fit begins from `1e-10` (neither `-5` nor `0`; a declared lower
/// of `0` is the idiomatic spelling for a positive parameter). [`theta_outside_declared_range`] answers
/// the declared question; the packed walk keeps ferx's internal rails, and the two partition the θ
/// segment (#1309).
///
/// The empty box is first because it stops a **crash**: `clamp_to_bounds` calls `f64::clamp`, which
/// panics on `min > max`, and every optimizer entry (`evaluate_at_initial_params` included) clamps the
/// start, so this row alone ignores the `maxiter = 0` exemption. The θ error follows NM-TRAN (error 24,
/// before any estimation); the clamp really moves the start (`theta TVCL(0.05, 0.1, 10.0)` fits from
/// `0.1`, a factor of two).
///
/// The Ω **upper** rail is a warning, measured: on `examples/warfarin.ferx`, `omega ETA_CL ~ 1e8`
/// (packed `+9.21` against the `+6` rail, clamped to a variance of `1.6e5`) recovers the base optimum
/// under **all eight** optimizer × method arms (`foce`/`focei` × `bobyqa`, `slsqp`, `lbfgs`, `bfgs`),
/// θ and ω agreeing to 5–6 significant figures, |ΔOFV| ≤ 0.14 (the clamped start ends up *better* in
/// the two arms that differ). The lower rail traps every default path, hence #1229 is an error. NONMEM's
/// `$OMEGA 1e8` fails (`ROUNDING ERRORS`, OFV 117.63 worse) but starts literally at `1e8`; ferx clamps
/// to `1.6e5` first.
///
/// # Scope, against `check_variance_init_rails`
///
/// #1229 claims `packed <= lower` on the coordinates `variance_decl_by_coordinate` marks (a superset of
/// "strictly below"), so this check claims every strictly-outside coordinate **except** those:
/// disjoint, and together exhaustive.
pub(crate) fn check_packed_start_in_box(
    init_params: &ModelParameters, options: &FitOptions,
) -> Vec<Diagnostic> {
    use crate::estimation::parameterization::{
        coordinate_kinds, coordinate_names, coordinates_outside_bounds,
        coordinates_with_inverted_bounds, pack_with_bounds, theta_outside_declared_range,
        theta_representable_range, BoxSide, PackGuard, PackedCoordKind, LOG_PACK_FLOOR,
        RHO_Z_BOUND, SIGMA_PACK_LOWER, SIGMA_PACK_UPPER, THETA_PACK_CEIL,
    };

    let start = pack_with_bounds(init_params);
    let kinds = coordinate_kinds(init_params);
    // The #1229 scope gate, reused as the partition: `Some` exactly on the
    // Ω / Ω_IOV / mixture-Ω diagonals it claims.
    let decls = variance_decl_by_coordinate(init_params);
    // Allocated only if something fires — `coordinate_names` builds a `String`
    // per coordinate and this runs on the successful path of every fit.
    let mut names: Option<Vec<String>> = None;

    let mut diags = Vec::new();

    // ── an EMPTY box, before the eval-only exemption ────────────────────────
    //
    // Deliberately **not** exempt at `maxiter = 0`. The exemption exists because a clamped start does not
    // *stick* without a search; an empty box is not clamped at all (`f64::clamp` panics on `min > max`,
    // and `evaluate_at_initial_params` clamps too), so gating this on `outer_search_runs` would leave an
    // eval-only run aborting the process.
    //
    // The indices claimed here are excluded from both walks below rather than returning outright:
    // `ferx check` reports a whole model in one pass, so a swapped `TVCL` bound *and* an `omega ~ 1e8`
    // should both be said (#1309). `fit()` stops at the first error either way.
    let mut inverted: std::collections::BTreeSet<usize> = std::collections::BTreeSet::new();
    for hit in coordinates_with_inverted_bounds(&start, &kinds) {
        inverted.insert(hit.index);
        let names = names.get_or_insert_with(|| coordinate_names(init_params));
        let name = names.get(hit.index).cloned().unwrap_or_else(|| format!("#{}", hit.index));
        // Only THETA can reach this through the parser — every other segment's
        // bounds are constants and a FIX pin is `lower == upper` — so the
        // `cause` clause is THETA-shaped and a non-THETA coordinate simply
        // reports its packed bounds. See `coordinates_with_inverted_bounds`.
        let cause = if hit.kind == PackedCoordKind::Theta {
            let (lo, hi) = (init_params.theta_lower[hit.index], init_params.theta_upper[hit.index]);
            if !(lo <= hi) {
                format!(
                    "its declared range is empty — the lower bound {lo:e} is above the upper \
                     bound {hi:e}. Swap them, or widen the range"
                )
            } else if lo > THETA_PACK_CEIL {
                format!(
                    "its declared range ({lo:e}, {hi:e}) lies entirely above ferx's internal \
                     upper cap of {THETA_PACK_CEIL:e}, which the packer substitutes for the \
                     declared upper, so the box has no representable value left. Rescale \
                     {name} — different units, or a factored-out constant — so its range fits \
                     below {THETA_PACK_CEIL:e}"
                )
            } else {
                format!(
                    "its declared range ({lo:e}, {hi:e}) lies entirely below ferx's internal \
                     lower floor of {LOG_PACK_FLOOR:e}, which the packer substitutes for the \
                     declared lower, so the box has no representable value left. Rescale \
                     {name} — different units, or a factored-out constant — so its range \
                     reaches above {LOG_PACK_FLOOR:e}"
                )
            }
        } else {
            "its packed bounds are not orderable".to_string()
        };
        diags.push(
            Diagnostic::error(
                "E_INIT_BOUNDS_INVERTED",
                format!(
                    "`{name}` has an empty optimizer box — {cause}. In the optimizer's packed \
                     space the lower bound is {:.6} and the upper is {:.6}, so no start can be \
                     placed inside it and the fit cannot begin.",
                    hit.lower, hit.upper,
                ),
            )
            .with_block("parameters")
            .with_suggestion(format!(
                "give {name} a non-empty range that ferx can represent \
                 ({LOG_PACK_FLOOR:e}, {THETA_PACK_CEIL:e})"
            )),
        );
    }

    // ── a declared value the PACK ALTERED, before any box existed ───────────
    //
    // Also not exempt at `maxiter = 0`, for a stronger reason than the empty box: a packing guard is a
    // value the packed space **cannot represent at all**. `evaluate_at_initial_params` unpacks the same
    // vector, so an eval-only run reports the OFV of the substituted value (#1307).
    //
    // It stands down on a coordinate another diagnostic **will actually be emitted** for. `claimed` was
    // once built unconditionally from the two walks below, which sit *after* the `maxiter = 0` early
    // return, so at `maxiter = 0` they suppressed this arm while producing nothing (`theta TVCL(-5.0, 0.0,
    // 10.0)` reported **nothing** on an eval-only run that scores `1e-10`; #1307). The `outer_search_runs`
    // gate keeps the suppression tied to an actual emission.
    //
    // `coordinates_outside_bounds`' below-a-variance-rail hits are claimed here although *this* function
    // skips them: `check_variance_init_rails` emits them, both call sites run it, and it carries the same
    // `outer_search_runs` exemption.
    //
    // What is left is what nothing else can see (the #1309 list of what the box predicate is blind to): a
    // **held** coordinate whose box `pack_with_bounds` pins to the already-moved value; a θ whose declared
    // lower is at or below the floor (packer floors value and bound identically); and a free ρ, which
    // lands exactly *on* its rail. The declared-range walk is claimed on **every** run since #2865 (it
    // emits at `maxiter = 0` too, as `W_THETA_INIT_OUTSIDE_BOUNDS`, naming the value the run scores); only
    // the rail walk is silent there.
    let mut claimed: std::collections::BTreeSet<usize> = inverted.iter().copied().collect();
    claimed.extend(theta_outside_declared_range(init_params).map(|h| h.index));
    if outer_search_runs(options) {
        claimed.extend(coordinates_outside_bounds(&start, &kinds).map(|h| h.index));
    }

    // What the fit will **actually** use, which is not `mv.represented` whenever
    // the box moves the coordinate a second time: `sigma X ~ 0.0 (sd)` is
    // floored to an SD of `1e-10` by the packer and then clamped onto the
    // `exp(-8) = 3.355e-4` rail, and a message naming the intermediate would
    // name a number no objective evaluation ever sees.
    //
    // Taken by running the **real** unpacker over the clamped vector rather than
    // by back-transforming each kind here, so there is no second copy of the
    // packing convention to drift — `coordinate_values` puts it on the same
    // reporting scale `PackMove::declared` uses. Built lazily: `start.moves` is
    // empty on essentially every fit, and this allocates three vectors.
    //
    // Clamping per coordinate rather than through `clamp_to_bounds`, and
    // skipping `inverted`, because that helper calls `f64::clamp`, which
    // **panics** on `min > max` — and `inverted` holds exactly the coordinates
    // `coordinates_with_inverted_bounds` found to be unorderable, so every index
    // it does not hold satisfies `lower <= upper`.
    let mut effective: Option<Vec<f64>> = None;
    for mv in start.moves.iter().filter(|m| !claimed.contains(&m.index)) {
        let effective = effective.get_or_insert_with(|| {
            let mut clamped = start.packed.clone();
            for (i, x) in clamped.iter_mut().enumerate() {
                if !inverted.contains(&i) {
                    *x = x.clamp(start.bounds.lower[i], start.bounds.upper[i]);
                }
            }
            crate::estimation::parameterization::coordinate_values(
                &crate::estimation::parameterization::unpack_params(&clamped, init_params),
            )
        });
        // Falls back to the packer's own output if the parallel vector is short
        // — the same hand-built-`ModelParameters` guard the walks above carry.
        let seen = effective.get(mv.index).copied().unwrap_or(mv.represented);
        let names = names.get_or_insert_with(|| coordinate_names(init_params));
        let name = names.get(mv.index).cloned().unwrap_or_else(|| format!("#{}", mv.index));
        let held = start.fixed.get(mv.index).copied().unwrap_or(false);
        // What the user has to change, which depends on the guard and not on
        // the coordinate: the floor is a property of `ln`, the ρ rail is a
        // property of the estimator.
        let (cause, remedy) = match mv.guard {
            PackGuard::ValueFloor => (
                format!(
                    "ferx packs it on the log scale, and `ln` has no value at or below 0, so \
                     the packer substitutes a floor of {LOG_PACK_FLOOR:e}"
                ),
                format!(
                    "declare {name} at or above {LOG_PACK_FLOOR:e}, or — if it is meant to be \
                     absent — remove it from the model rather than declaring it at zero"
                ),
            ),
            PackGuard::RhoRail => (
                format!(
                    "an estimated residual correlation is bounded at |ρ| ≤ {:.6} (Fisher-z \
                     |z| ≤ {RHO_Z_BOUND}) so the likelihood cannot chase `log|R| → −∞` through \
                     a singular R",
                    crate::estimation::parameterization::unpack_rho(RHO_Z_BOUND),
                ),
                format!(
                    "start {name} at a correlation inside (−{rail:.6}, {rail:.6}), or write the \
                     block `FIX` if the declared correlation is an assertion rather than a \
                     starting point — a `FIX`-ed correlation is held exactly, with no rail",
                    rail = crate::estimation::parameterization::unpack_rho(RHO_Z_BOUND),
                ),
            ),
            // A free ρ that was inadmissible takes **both** guards: backed off
            // the unit boundary, then railed. `pack_params_with_moves` records
            // one move for the pair (the first guard to bind) and reports the
            // final value, so the cause has to name the second step too or it
            // will not explain the number it quotes. `held` is what tells the
            // two apart — a FIX-ed ρ never meets the rail (#1307).
            PackGuard::RhoUnit if !held => (
                format!(
                    "a correlation at or beyond ±1 has no Fisher-z coordinate (`atanh(±1)` is \
                     infinite), so the packer backs it off the unit boundary, and the \
                     estimation rail then bounds an estimated correlation at |ρ| ≤ {:.6}",
                    crate::estimation::parameterization::unpack_rho(RHO_Z_BOUND),
                ),
                format!("declare {name} strictly inside (−1, 1)"),
            ),
            PackGuard::RhoUnit => (
                "a correlation at or beyond ±1 has no Fisher-z coordinate (`atanh(±1)` is \
                 infinite), so the packer backs it off the unit boundary"
                    .to_string(),
                format!("declare {name} strictly inside (−1, 1)"),
            ),
        };
        // Why the *other* start-side check says nothing about this coordinate —
        // the inference #1307 exists to stop. Only worth spelling out for a
        // held coordinate, where the box is pinned to the moved value and the
        // silence is total.
        let box_note = if held {
            format!(
                " `{name}` is `FIX`ed, so its optimizer box is pinned to the value the packer \
                 produced: it reads as perfectly in-box and {START_OUT_OF_BOX_TOKEN} cannot see \
                 it."
            )
        } else {
            String::new()
        };
        // A ferx literal (`1e-10`, `1e-20`) round-trips exactly under `{:e}`;
        // anything *computed* does not — `{:e}` on `tanh(3)` hands the user
        // `9.950547536867305e-1`, seventeen digits of a rail whose definition is
        // `tanh(3)`, and the box rails are `exp(-8)`-shaped too. Same split
        // #1309's review applied to the box messages, for the same reason.
        let computed = seen != mv.represented || mv.guard != PackGuard::ValueFloor;
        let represented = if computed { format!("{seen:.6e}") } else { format!("{seen:e}") };
        // The box moved it a *second* time, so the cause has to name both steps
        // or the guard it blames will not explain the number it quotes.
        let chain = if seen != mv.represented {
            format!(", which the optimizer's own box then clamps to {:.6e}", seen)
        } else {
            String::new()
        };
        // A held coordinate never moves again, so the substituted value is what
        // the whole fit uses; a free one only *starts* there and the optimizer
        // leaves it. Worth the two spellings: they are the difference between a
        // broken `FIX` contract and a start the user may not care about.
        let consequence = if held {
            format!("{name} is held at {represented} for the whole fit, and never at the declared value")
        } else {
            format!("the search begins from {represented} rather than from the declared value")
        };
        diags.push(
            Diagnostic::warning(
                NOT_REPRESENTABLE_TOKEN,
                format!(
                    "{NOT_REPRESENTABLE_TOKEN}: {name} is declared as {:e} but the optimizer \
                     sees {represented} — {cause}{chain}. Every objective evaluation, and every \
                     estimate that depends on {name}, uses the value the optimizer sees, so \
                     {consequence}.{box_note} {remedy}.",
                    mv.declared,
                ),
            )
            .with_block("parameters")
            .with_suggestion(remedy),
        );
    }

    // An eval-only run clamps too, it just does not hold the clamped value
    // through a search. So it is never *refused* for a start outside its box
    // (`tests/check_command.rs` pins that `fit()` succeeds at
    // `outer_maxiter = 0`), and `--dofv`, `ferx gam --no-fit` and the bootstrap
    // Δofv sweep can hand in machine-produced parameters. What it does get is
    // the declared-range finding below as a **warning** (#2865): the one OFV it
    // reports is the OFV of the bound, not of the declared start.
    let eval_only = !outer_search_runs(options);

    // ── θ against its own DECLARED range ────────────────────────────────────
    //
    // An error when a search runs, `W_THETA_INIT_OUTSIDE_BOUNDS` when none does.
    // One walk and one predicate for both, so the two verdicts cannot disagree
    // about which θ is outside its range.
    //
    // Judged on the natural scale, not the packed one, and that is the whole
    // reason this is a separate walk: `pack_params` floors the value at
    // `LOG_PACK_FLOOR` and `unpinned_bounds` floors the bound at the same
    // constant, so `theta TVCL(-5.0, 0.0, 10.0)` packs to `packed == lower`
    // and the packed comparison reports nothing at all. See
    // `theta_outside_declared_range` (#1309 review).
    //
    // The `(index, side)` pairs claimed here are the ones the rail walk below
    // skips, so the two partition the θ segment: a declared violation is an
    // error here, and what is left over on θ is an internal cap, hence a
    // warning there.
    let mut declared_hits: std::collections::BTreeSet<(usize, BoxSide)> =
        std::collections::BTreeSet::new();
    for hit in theta_outside_declared_range(init_params) {
        if inverted.contains(&hit.index) {
            continue;
        }
        declared_hits.insert((hit.index, hit.side));
        let names = names.get_or_insert_with(|| coordinate_names(init_params));
        let name = names.get(hit.index).cloned().unwrap_or_else(|| format!("#{}", hit.index));
        // The interval a start actually has to land inside: the declaration
        // intersected with ferx's packing caps. Two things read it.
        //
        // Where the fit *begins*, which is not always the bound the user
        // declared — for a declared lower at or below `LOG_PACK_FLOOR` the
        // box starts at the floor, so `theta TVCL(-5.0, 0.0, 10.0)` begins from
        // `1e-10` and not from `0`.
        //
        // And the remedy, which has to name a range ferx can represent: with
        // `theta TVCL(0.05, 0.1, 1e12)` the declared upper is above the hidden
        // `1e9` cap, so advertising it sends the user to a value that then
        // trips `W_INIT_OUTSIDE_BOUNDS`.
        //
        // Both are taken on the **natural** scale rather than by unpacking
        // `start.bounds`, because `exp(ln(x))` is not the identity: that route
        // prints `9.999999999999996e-11` for the floor and
        // `1.0000000000000002e-1` for a declared `0.1`. `unpinned_bounds` packs
        // this same interval, so there is nothing to drift from (#1309 review).
        let (lo_advice, hi_advice) = theta_representable_range(init_params, hit.index);
        let effective = init_params.theta[hit.index].clamp(lo_advice, hi_advice);
        let suggestion = format!(
            "move {name}'s initial estimate inside ({lo_advice:e}, {hi_advice:e}), or widen \
             the declared range"
        );
        if eval_only {
            // The value scored is not always the declared bound: a declared
            // lower at or below `LOG_PACK_FLOOR`, or a declared upper above
            // `THETA_PACK_CEIL`, is replaced by that cap in the box. Say so, or
            // the message quotes a bound and a scored value that do not match
            // with no reason given.
            let stand_in = if effective != hit.bound {
                format!(
                    " {effective:e} is the nearest value to that bound that ferx can represent."
                )
            } else {
                String::new()
            };
            // "Widen the range" only scores the declared start if ferx can hold
            // that number once the range admits it. A negative start can always be
            // held: admitting it makes the lower bound negative, which selects
            // identity packing. A start of 0, or one outside
            // `[LOG_PACK_FLOOR, THETA_PACK_CEIL]`, cannot be held under log packing:
            // `theta TVCL(1e13, 0.001, 1e14)` is in range, unreported at
            // `maxiter = 0`, and scored at `1e9` (#2865 review). So the advice is
            // gated, and the other branch says why there is nothing to widen to.
            let lower = init_params.theta_lower[hit.index];
            let widening_scores_it = !crate::estimation::parameterization::theta_packs_log(lower)
                || hit.value < 0.0
                || (LOG_PACK_FLOOR..=THETA_PACK_CEIL).contains(&hit.value);
            let score_declared = if widening_scores_it {
                format!("To score {:e}, widen the declared range to include it;", hit.value)
            } else {
                format!(
                    "{:e} cannot be scored while the lower bound is 0 or more: such a theta is \
                     held on the log scale, between {LOG_PACK_FLOOR:e} and {THETA_PACK_CEIL:e};",
                    hit.value
                )
            };
            // The help line follows the same gate: it must not offer the widening
            // the message has just ruled out.
            let suggestion = if widening_scores_it {
                suggestion
            } else {
                format!("move {name}'s initial estimate inside ({lo_advice:e}, {hi_advice:e})")
            };
            diags.push(
                Diagnostic::warning(
                    THETA_START_EVAL_ONLY_TOKEN,
                    format!(
                        "{THETA_START_EVAL_ONLY_TOKEN}: `theta {name}` starts at {value:e}, \
                         {side} its own declared {bound_word} bound of {bound:e}. This run \
                         evaluates the objective once and does not search (`maxiter = 0`), and \
                         the start is clamped into its box first, so the OFV and every \
                         prediction and estimate reported are those of {name} = {effective:e}, \
                         not of the declared {value:e}.{stand_in} {score_declared} to score \
                         {effective:e}, declare that as the start. A run that searches refuses \
                         this declaration with E_THETA_INIT_OUTSIDE_BOUNDS.",
                        value = hit.value,
                        bound = hit.bound,
                        side = hit.side.direction(),
                        bound_word = hit.side.bound_name(),
                    ),
                )
                .with_block("parameters")
                .with_suggestion(suggestion),
            );
            continue;
        }
        diags.push(
            Diagnostic::error(
                "E_THETA_INIT_OUTSIDE_BOUNDS",
                format!(
                    "`theta {name}` starts at {value:e}, {side} its own declared \
                     {bound_word} bound of {bound:e}. The optimizer clamps the start into its \
                     box before the first objective evaluation, so the fit begins from \
                     {effective:e} — silently, on every run, and every estimate that depends on \
                     {name} moves with it. Start {name} inside its declared range, or widen the \
                     range. NONMEM refuses the same declaration outright, at NM-TRAN time and \
                     before any estimation (error 24).",
                    value = hit.value,
                    bound = hit.bound,
                    side = hit.side.direction(),
                    bound_word = hit.side.bound_name(),
                ),
            )
            .with_block("parameters")
            .with_suggestion(suggestion),
        );
    }

    // The rail walk below keeps the eval-only exemption whole: an internal-rail
    // start is not reported at `maxiter = 0`. The empty-box errors and the
    // declared-range warnings already collected ride out with it.
    if eval_only {
        return diags;
    }

    // No `inverted` consult here: `coordinates_outside_bounds` already declines
    // a coordinate whose bounds are not finite and orderable, so a second test
    // would reject exactly what the first one rejects — the redundant gate
    // AGENTS.md names as a test hole. The declared-range walk above needs its
    // consult because it never looks at the packed box at all.
    for hit in coordinates_outside_bounds(&start, &kinds) {
        // Below a variance rail is #1229's error, reported there with its own
        // three-way message about what the declaration probably was. Reporting
        // it here too would double-report it.
        if hit.side == BoxSide::Below && decls.get(hit.index).is_some_and(Option::is_some) {
            continue;
        }
        // A θ already reported against its own declaration. What is left on the
        // θ segment is therefore always one of ferx's internal caps — see the
        // `PackedCoordKind::Theta` arm below, which relies on exactly that.
        if declared_hits.contains(&(hit.index, hit.side)) {
            continue;
        }
        // A θ past a bound the packer can represent is the one-ULP round trip the declared walk
        // accepts (#2896), and the clamp moves it by that ULP: no cap is involved.
        if hit.kind == PackedCoordKind::Theta
            && match hit.side {
                BoxSide::Above => init_params.theta_upper[hit.index] <= THETA_PACK_CEIL,
                BoxSide::Below => init_params.theta_lower[hit.index] > LOG_PACK_FLOOR,
            }
        {
            continue;
        }
        let names = names.get_or_insert_with(|| coordinate_names(init_params));
        let name = names.get(hit.index).cloned().unwrap_or_else(|| format!("#{}", hit.index));
        let side = hit.side.direction();

        // Everything reaching here is one of ferx's internal rails. The reporting scale
        // is read back off the *packed* coordinate, never from
        // `coordinate_values`: for a `block_omega` the natural-scale entry is
        // the matrix variance while the coordinate clamped is `L_ii`, and
        // quoting the former produces a message that contradicts itself.
        //
        // Every number below that is *computed* (an `exp()` of a packed value)
        // is printed at `{:.3e}`, not `{:e}`. `{:e}` on `(2.0 * 6.0).exp()`
        // prints `1.6275479141900392e5`, seventeen digits of a rail whose
        // definition is `exp(12)`; `{:.3e}` prints `1.628e5` (#1309 review).
        // Declared literals keep `{:e}`, which round-trips them exactly.
        let (start_desc, rail_desc, remedy) = match hit.kind {
            // Reachable on the **upper** side only, and that is a property of
            // the packing plus the partition rather than of this arm.
            // `Below`: `packed = max(θ, 1e-10).ln()` against
            // `lower = max(θ_lower, 1e-10).ln()` fires only when
            // `θ_lower > 1e-10` and `θ < θ_lower`, which is a *declared*
            // violation and so was claimed by `theta_outside_declared_range`
            // above (or, within a ULP of a bound, skipped above, #2896); on the
            // identity branch `packed` and `lower` are the
            // declared numbers themselves, likewise claimed. `Above`: the same
            // argument leaves only `θ_upper > THETA_PACK_CEIL`, where the cap
            // ferx substitutes is what the start exceeds. A declared range
            // falling *entirely* outside the caps does not arrive here at all:
            // it inverts the box, and `E_INIT_BOUNDS_INVERTED` above claims it.
            // So the cap named here is unconditionally `THETA_PACK_CEIL`
            // (#1309 review).
            PackedCoordKind::Theta => (
                format!("a value of {:e}", init_params.theta[hit.index]),
                format!(
                    "ferx's internal upper cap of {THETA_PACK_CEIL:e} (the declared bound is \
                     {:e}, which the packer cannot represent)",
                    init_params.theta_upper[hit.index],
                ),
                format!("start {name} inside ({:e}, {:e})", LOG_PACK_FLOOR, THETA_PACK_CEIL),
            ),
            PackedCoordKind::OmegaDiagonal => {
                // `exp(2·ln(L_ii)) = L_ii²`, which **is** the variance on a
                // diagonal Ω and is **not** on a block one: there `L_ii` is
                // what is left of the eta's variance after the off-diagonals,
                // so quoting `L_ii²` as "a variance" names a number that
                // appears nowhere in the model file. Measured on
                // `block_omega (ETA_CL, ETA_V) = [0.09, 100.0, 4e5]`, whose
                // declared ETA_V variance is 4e5: this arm printed 2.889e5.
                // `decls` is `Some` on every Ω diagonal and already carries the
                // block/diagonal split #1229 established, so the wording comes
                // from the same source as the rail check's (#1309 review).
                let block_kw = decls
                    .get(hit.index)
                    .and_then(Option::as_ref)
                    .and_then(VarianceDecl::block_keyword);
                let l_squared = (2.0 * hit.packed).pexp();
                let rail = (2.0 * hit.bound).pexp();
                (
                    match block_kw {
                        Some(kw) => format!(
                            "a `{kw}` Cholesky diagonal of L = {:.3e} (L² = {l_squared:.3e}, \
                             which is what is left of {name}'s variance once the \
                             off-diagonals are accounted for, not the variance declared for it)",
                            hit.packed.pexp(),
                        ),
                        None => format!("a variance of {l_squared:.3e}"),
                    },
                    format!(
                        "the optimizer's {bound_word} variance rail of {rail:.3e}",
                        bound_word = hit.side.bound_name(),
                    ),
                    match block_kw {
                        Some(_) => format!(
                            "reduce {name}'s declared variance, or the covariances involving \
                             it, until its Cholesky diagonal is below {:.3e}",
                            hit.bound.pexp()
                        ),
                        None => format!(
                            "start {name} below {rail:.3e}, or `FIX` it if it is meant to be \
                             that large"
                        ),
                    },
                )
            }
            PackedCoordKind::OmegaOffDiagonal => (
                format!("a Cholesky element of {:.3e}", hit.packed),
                format!("the optimizer's {} rail of {:e}", hit.side.bound_name(), hit.bound),
                format!("reduce the covariances involving {name}"),
            ),
            // Σ is stored, packed and railed on the **SD** scale
            // (`SigmaVector::values`; `model_parser` square-roots a plain
            // `sigma X ~ v` declaration and keeps a `(sd)` one), so every
            // number here is an SD and none of them need appear in the model
            // file: `sigma PROP_ERR ~ 1e6` reports `1.000e3`. Naming the scale
            // is the whole remedy — `ModelParameters` does not record which
            // spelling was written, so the message cannot convert back
            // (#1309 review). Same defect the `block_omega` L-vs-L² arm above
            // fixes, on the one arm that had kept a scale-free noun.
            PackedCoordKind::Sigma => (
                format!("an SD of {:.3e}", hit.packed.pexp()),
                format!(
                    "the optimizer's {bound_word} SD rail of {:.3e}",
                    hit.bound.pexp(),
                    bound_word = hit.side.bound_name(),
                ),
                format!(
                    "start {name} at an SD inside ({:.3e}, {:.3e}) — a plain \
                     `sigma {name} ~ v` declares the **variance** `v`, whose square root is \
                     what is railed here",
                    SIGMA_PACK_LOWER.pexp(),
                    SIGMA_PACK_UPPER.pexp()
                ),
            ),
        };
        diags.push(
            Diagnostic::warning(
                START_OUT_OF_BOX_TOKEN,
                format!(
                    "{START_OUT_OF_BOX_TOKEN}: {name} starts at {start_desc}, {side} \
                     {rail_desc}. The start is clamped onto that rail before the first \
                     objective evaluation, so the fit begins from the rail and not from what \
                     was declared. {remedy}."
                ),
            )
            .with_block("parameters")
            .with_suggestion(remedy),
        );
    }
    diags
}

#[cfg(test)]
#[path = "tests/packed_start_box_tests.rs"]
mod packed_start_box_tests;

/// Data-dependent *warning*-level checks: malformed steady-state rows, EVID=3/4
/// resets under an SDE model, and the like. A negative typical-value lag time is
/// not one of them since #1189: it is `E_NEGATIVE_LAGTIME` on the fatal list
/// (`check_negative_lagtime`). These are
/// non-fatal — `fit()` pushes their messages into `FitResult.warnings` and
/// proceeds; `ferx check` reports them as `Warning` diagnostics. Message text
/// is identical to the historical inline strings.
///
/// Feature-presence (data-independent) notices such as the experimental-feature
/// warnings live in [`check_experimental_features`] instead, so `ferx check`
/// surfaces them even without a `--data` file.
pub fn check_model_data_warnings(
    model: &CompiledModel, population: &Population, init_params: &ModelParameters,
) -> Vec<Diagnostic> {
    check_model_data_warnings_rule(model, population, init_params, &IovOccasionRule::Column)
}

/// [`check_model_data_warnings`] aware of the model-side IOV occasion rule, which the one
/// warning on derived occasions needs (`W_RESIDUAL_CORRELATION_PARTLY_CONFOUNDED_KAPPA`,
/// #1082 PR5). `ferx check` reads the data as written and passes the fit's
/// `iov_occasion`, as it does to [`check_model_data_rule`]; `fit()` runs the walk on the
/// population it has already prepared, whose occasions the rule has labelled, so
/// [`check_model_data_warnings`] serves it.
pub(crate) fn check_model_data_warnings_rule(
    model: &CompiledModel, population: &Population, init_params: &ModelParameters,
    iov_rule: &IovOccasionRule,
) -> Vec<Diagnostic> {
    let mut diags = Vec::new();

    // Warning half of the kappa-weight check (#1031) — a sample-size weight that
    // moves within an occasion. The error half rides the fatal list.
    diags.extend(check_kappa_weight_variation(model, population));
    diags.extend(output_mixnum_is_class(model, population));
    diags.extend(dose_clock_without_a_dose(model, population));
    diags.extend(residual_correlation_inert(model, population));
    diags.extend(residual_correlation_partly_confounded(model, population, iov_rule));
    diags.extend(residual_correlation_partly_confounded_eta(
        model,
        population,
        iov_rule,
        init_params,
    ));
    diags.extend(residual_correlation_likely_confounded_eta(
        model,
        population,
        iov_rule,
        init_params,
    ));

    // A compartment-free model (#811) has nothing for a dose to land in, so every
    // dose record the reader parsed is silently dropped from the prediction —
    // the reader is model-blind and cannot know. Say so once, with the count
    // (dose *events*, i.e. after ADDL expansion — what `subject.doses` holds),
    // rather than let a `$PRED`-style dataset that still carries `EVID=1` rows
    // (or a `RATE=-2` row whose `D1` the model cannot consume, #1443) look as if
    // it were being dosed. A dose-free dataset is this model class's normal
    // shape; that is why `W_NO_DOSES` is suppressed for it
    // (`reader_warning_suppressed`), and this is the other half of the same fact.
    if model.is_algebraic() {
        let (n_doses, n_subjects) = population
            .subjects
            .iter()
            .map(|s| s.doses.len())
            .filter(|&n| n > 0)
            .fold((0usize, 0usize), |(d, s), n| (d + n, s + 1));
        if n_doses > 0 {
            diags.push(Diagnostic::warning(
                "W_COMPARTMENT_FREE_DOSES",
                format!(
                    "{n_doses} dose event(s) (after ADDL expansion) across {n_subjects} \
                     subject(s) are ignored: the [structural_model] is compartment-free \
                     ($PRED-equivalent), so no dose is applied and `AMT` / `RATE` / `SS` / \
                     `CMT` on those rows have no effect on the prediction. Drop the dose rows, \
                     or declare a compartment model (`pk NAME(...)` / `ode(states=[...])`) if \
                     the doses are meant to act."
                ),
            ));
        }
    }

    // A declared per-CMT entry no observation matched (#1405). The warning half of
    // the per-CMT coverage pair, and it rides *this* bundle rather than
    // `check_model_data_rule`: `fit()` consumes that one through `first_error`, which
    // keeps errors and drops warnings, so a finding added there reaches `ferx check`
    // and is silently lost by `fit()`.
    diags.extend(check_per_cmt_unmatched(model, population));
    // Its mirror (#3621): observations on several compartments that the model predicts
    // with one output. Same bundle, for the same reason.
    diags.extend(check_obs_cmt_unread(model, population));

    // A bare `F` / `lagtime` that no dose takes (#3620): it is compartment 1's, and every
    // dose enters another compartment.
    diags.extend(crate::model_checks::check_bare_dose_attrs_reach_a_dose(model, population));

    // SS=1 with II ≤ 0 — the SS branch is gated on `dose.ii > 0`, so the dose
    // is silently treated as a single (non-SS) dose.
    let n_ss_bad_ii =
        population.subjects.iter().filter(|s| s.doses.iter().any(|d| d.ss && d.ii <= 0.0)).count();
    if n_ss_bad_ii > 0 {
        diags.push(Diagnostic::warning(
            "W_STEADY_STATE_II",
            format!(
                "{} subject(s) have SS=1 doses with missing or non-positive II. \
                 SS predictions require II > 0 — these doses are treated as \
                 non-SS (no steady-state pre-equilibration). Set II in the \
                 dataset or remove the SS flag.",
                n_ss_bad_ii
            ),
        ));
    }

    // SS=1 dose on an `[odes]` right-hand side that reads an **absolute** clock (#1139).
    //
    // The run-in that stands in for the infinite past does not integrate on the subject's
    // clock: it expands the periodic train on a clock local to each cycle, because that is
    // the only clock on which the one-cycle map is the same map every cycle. `TAD` survives
    // that — it restarts at every dose, so the train has a limit and #1139 anchors it
    // per window against NONMEM. `TAFD` and `T`/`TIME` do not, and they fail differently:
    // `T`/`TIME` come back finite, matching NONMEM's own steady-state routine (both engines
    // share the cycle-local convention) but sitting far from the model's own explicit dose
    // train; `TAFD` has no referent in the run-in at all — the periodic fiction has no first
    // dose — and comes back `NaN`, poisoning the objective whatever coefficient it carries.
    //
    // Reported rather than rejected: one mechanism, one diagnostic, and a hard error would
    // reach `fit()` only — `simulate()` and `predict()` call neither this bundle nor
    // `check_model_data_rule`, and serve the same numbers unwarned.
    //
    // **Counted per dose that actually reaches the run-in**, because the consequence sentences
    // below name what the run-in does and are false wherever it is skipped:
    // `equilibrate_ss_pk_state` bails for a dose whose compartment is outside the state vector
    // (`cmt_idx >= n_states`), leaving the ordinary finite TAFD anchor in place.
    //
    // `[diffusion]` is **not** excluded, twice over. Since #1260 `solve_ekf` runs its own
    // run-in (`ode::ekf::equilibrate_ss_ekf`) on the same cycle-local clock with the same
    // `ss_run_in_params` anchors, so a `TAFD`-reading RHS reads `NaN` there first-hand and a
    // `T` / `TIME`-reading one sees the cycle-local value on both engines. And even before
    // that, `ode_predictions_ekf_with_diffusion` computed the Kalman `R` from a standard
    // `ode_predictions` pass, which does run the run-in, so the `NaN` reached the likelihood
    // anyway — measured then as `OFV: NaN` on the same model plus `[diffusion] central ~
    // 0.01`. `predict()` / `simulate()` on it likewise take the ordinary ODE path.
    if let Some(prog) = model
        .ode_spec
        .as_ref()
        .and_then(|o| o.rhs_program.as_ref())
        .filter(|p| p.pk_reads_absolute_time())
    {
        // `d.ss && d.ii > 0.0`, not `d.ss`: with `II <= 0` the SS branch is never entered
        // (the dose falls through to the single-dose path and `W_STEADY_STATE_II` says so),
        // so there is no run-in whose clock could be wrong. `II <= 0` is the only input that
        // separates those two predicates, which makes it the only input that can show this is
        // not `has_ss_doses()` spelled the long way — the whole job of
        // `a_steady_state_dose_with_no_interval_does_not_warn`. Spelled per dose rather than
        // through `Subject::has_periodic_ss_dose` because the two further conjuncts below are
        // per dose too: a subject may carry one equilibrating SS dose and one that bails.
        let n_states = model.ode_spec.as_ref().map_or(0, |o| o.n_states);
        let equilibrates = |d: &DoseEvent| -> bool {
            if !(d.ss && d.ii > 0.0) {
                return false;
            }
            // The out-of-range compartment bail-out (#899): `CMT` beyond the state vector
            // returns the unequilibrated zero state without touching the RHS.
            d.cmt_idx() < n_states
        };
        let n_ss = population.subjects.iter().filter(|s| s.doses.iter().any(equilibrates)).count();
        if n_ss > 0 {
            let (reads_tafd, reads_solver_time) =
                (prog.pk_reads_tafd(), prog.pk_reads_solver_time());
            // The enclosing filter is `pk_reads_absolute_time()` — the OR of these two — so
            // `(false, false)` cannot arrive. Spelled `(false, _)` rather than `_` to keep
            // that visible, and asserted rather than trusted: were the gate and this match
            // to drift apart, the failure is silent and specific — a message naming
            // `T`/`TIME` with no consequence sentence appended after it.
            debug_assert!(
                reads_tafd || reads_solver_time,
                "W_STEADY_STATE_ABSOLUTE_TIME reached with neither absolute-clock flag set"
            );
            let spellings = match (reads_tafd, reads_solver_time) {
                (true, true) => "`TAFD` and `T`/`TIME`",
                (true, false) => "`TAFD`",
                (false, _) => "`T`/`TIME`",
            };
            // The substring "SS=1 dose" is load-bearing, not incidental phrasing: it is what
            // routes this into `WarningCode::DataQuality` in `classify_warning`, the bucket
            // the neighbouring steady-state warnings use and the one ferx-r already has
            // remediation guidance for. Pinned by a test, so a reword cannot silently drop it
            // into the `general` fallback.
            //
            // No measured number here on purpose — a figure embedded in a user-facing string
            // goes stale and the tests then assert it. The magnitudes live on the
            // steady-state docs page beside the NONMEM tables that produced them.
            let mut message = format!(
                "{n_ss} subject(s) have an SS=1 dose on a model whose `[odes]` right-hand \
                 side reads an absolute clock ({spellings}). The run-in that stands in for \
                 the infinite past expands the periodic dose train on a clock local to each \
                 cycle rather than on the subject's, and an absolute clock has no periodic \
                 steady state for it to converge to."
            );
            if reads_solver_time {
                message.push_str(
                    " `T`/`TIME` therefore return a finite number, matching NONMEM's own \
                     steady-state routine because both engines share that convention — but \
                     it is not the limit of this model's own explicit dose train.",
                );
            }
            if reads_tafd {
                message.push_str(
                    " `TAFD` has no referent inside the run-in at all, so it reads NaN and \
                     the objective is non-finite — whatever coefficient the term carries.",
                );
            }
            diags.push(
                Diagnostic::warning("W_STEADY_STATE_ABSOLUTE_TIME", message)
                    .with_block("odes")
                    .with_suggestion(
                        "Replace the SS=1 record with the subject's actual dose history as \
                         explicit records — the prediction then depends on how many doses \
                         you write, since an absolute-clock train has no limit to converge \
                         to, and that dependence belongs to the model rather than to the \
                         solver. Or use `TAD` if a per-dose clock is what the model means — \
                         it restarts at every dose of the train, so it does have a \
                         periodic steady state, and it is anchored against NONMEM. This is \
                         a property of the model and its SS=1 record rather than of the \
                         solver serving it: it does not go away by moving the model to \
                         `[diffusion]`.",
                    ),
            );
        }
    }

    // SS=1 dose combined with an [initial_conditions] baseline (#521). The SS
    // closed form already assumes an infinite periodic dose history (the system
    // is pre-equilibrated at the dose time), while the analytical init lays down a
    // separate transient baseline that decays from t=0. Superposing the two is a
    // valid linear combination but rarely what a user intends — an SS dose and an
    // explicit starting amount usually express the same idea twice, double-counting
    // the baseline. Surface it rather than silently combine them.
    if !model.analytical_init.is_empty() {
        let n_ss_init = population.subjects.iter().filter(|s| s.has_ss_doses()).count();
        if n_ss_init > 0 {
            diags.push(Diagnostic::warning(
                "W_STEADY_STATE_INIT",
                format!(
                    "{} subject(s) have SS=1 doses while the model declares an \
                     [initial_conditions] baseline. The steady-state closed form \
                     already pre-equilibrates an infinite dose history; the init \
                     baseline is superposed on top as a separate decaying transient, \
                     which double-counts the starting amount. Remove the SS flag or \
                     the [initial_conditions] block unless this superposition is \
                     intended.",
                    n_ss_init
                ),
            ));
        }
    }

    // Modeled coded-RATE parameters (`D{cmt}` for RATE=-2 duration, `R{cmt}` for
    // RATE=-1 rate; #324) that are non-positive at the initial typical-value point
    // (eta = 0). `resolve_rate` clamps a transient `D ≤ 0` / `R ≤ 0` to its floor
    // so `AMT/D` / `AMT/R` stays finite mid-search, but a non-positive value *at
    // the initial estimate* signals a misspecified parameterisation — a `D ≤ 0`
    // delivers the dose as a bolus-like spike, an `R ≤ 0` as a near-zero trickle
    // over a near-infinite duration — and the fit can converge wrong with no other
    // diagnostic. Flag it (analogous to W_NEGATIVE_LAGTIME) and point at a
    // positive-link parameterisation. Engine-agnostic via `active_dose_attr_map()`
    // (covers analytical models too, #394/#395). De-duped per compartment per kind.
    {
        use crate::types::{DoseAttr, DoseEvent, RateMode};
        let attr_map = model.active_dose_attr_map();
        let mut nonpos_dur: std::collections::BTreeSet<usize> = std::collections::BTreeSet::new();
        let mut nonpos_rate: std::collections::BTreeSet<usize> = std::collections::BTreeSet::new();
        // Per **dose** snapshot, not one frozen `(subject.covariates, TIME = 0)` per
        // subject. This is the same quantity `check_dose_attr_finiteness` widened for
        // #1235, read out of the same `pk_at_dose[k]`, so leaving it on the frozen
        // snapshot would have left the file carrying two contracts for one attribute
        // (#1286 review, finding 4). The *domain* question — whether `≤ 0` should be an
        // error rather than a warning, and what the mid-fit clamp does — stays #1284;
        // only the snapshot moves here.
        //
        // The de-dup is by *offending* compartment and stays: unlike the error check's
        // removed `seen` set, this one is only inserted into when a dose is bad, so an
        // early good dose cannot claim the key and hide a later bad one.
        let mut scratch = TypicalSnapshotScratch::default();
        for s in &population.subjects {
            // A **cost** gate, not a correctness one. The body reads `D{n}`/`R{n}` only for
            // a dose that codes `RATE`, so a subject with none never looks at a snapshot.
            // The frozen version this replaced evaluated `$PK` *lazily*
            // (`pk_at_init.get_or_insert_with`), so it cost exactly nothing on the
            // overwhelming majority of models, which carry no modeled `RATE` at all;
            // without this gate the widening would charge every subject of every model for
            // a dose-snapshot build it never reads.
            if !s.doses.iter().any(|d| d.rate_mode != RateMode::Fixed) {
                continue;
            }
            for snap in typical_dose_snapshots(model, s, &init_params.theta, &mut scratch) {
                let d = &s.doses[snap.index];
                let (attr, floor) = match d.rate_mode {
                    RateMode::Fixed => continue,
                    RateMode::ModeledDuration => (DoseAttr::Duration, DoseEvent::DURATION_FLOOR),
                    RateMode::ModeledRate => (DoseAttr::Rate, DoseEvent::RATE_FLOOR),
                };
                if let Some(slot) = attr_map.indexed_slot(attr, d.cmt_raw()) {
                    // Indexed, not `.get(..).unwrap_or(0.0)`: an out-of-range slot from
                    // `indexed_slot` is a bug, and `0.0` would silently satisfy `<= floor`
                    // and warn. Same read as before this moved off the frozen snapshot.
                    if snap.values[slot] <= floor {
                        match attr {
                            DoseAttr::Duration => nonpos_dur.insert(d.cmt_raw()),
                            DoseAttr::Rate => nonpos_rate.insert(d.cmt_raw()),
                            DoseAttr::F | DoseAttr::Lag => unreachable!("only D/R reach here"),
                        };
                    }
                }
            }
        }
        for cmt in nonpos_dur {
            diags.push(Diagnostic::warning(
                "W_MODELED_DURATION_NONPOSITIVE",
                format!(
                    "Modeled infusion duration D{cmt} (RATE=-2 into compartment \
                     {cmt}) evaluates to ≤ 0 at a dose record at the initial \
                     typical-value point (eta = 0). A non-positive duration is clamped to {floor:e} to \
                     keep AMT/D finite, which delivers the dose as a bolus-like \
                     spike rather than an infusion — the fit may converge to a \
                     wrong optimum. Use a positive-link parameterisation \
                     (e.g. D{cmt} = exp(...)).",
                    cmt = cmt,
                    floor = DoseEvent::DURATION_FLOOR,
                ),
            ));
        }
        for cmt in nonpos_rate {
            diags.push(Diagnostic::warning(
                "W_MODELED_RATE_NONPOSITIVE",
                format!(
                    "Modeled infusion rate R{cmt} (RATE=-1 into compartment \
                     {cmt}) evaluates to ≤ 0 at a dose record at the initial \
                     typical-value point (eta = 0). A non-positive rate is clamped to {floor:e} to keep \
                     the implied duration AMT/R finite, which delivers the dose as a \
                     near-zero trickle over a near-infinite duration — the fit may \
                     converge to a wrong optimum. Use a positive-link \
                     parameterisation (e.g. R{cmt} = exp(...)).",
                    cmt = cmt,
                    floor = DoseEvent::RATE_FLOOR,
                ),
            ));
        }
    }

    // EVID=3/4 resets are not honoured on the EKF/SDE path. Ignoring a first-record reset
    // changes nothing, so it does not warn (#3094).
    if model.is_sde() {
        let n_reset_sde = population.subjects.iter().filter(|s| s.has_effective_resets()).count();
        if n_reset_sde > 0 {
            diags.push(Diagnostic::warning(
                "W_SDE_RESET",
                format!(
                    "{} subject(s) have EVID=3/4 reset rows with a [diffusion] (SDE) \
                     model. System resets are not yet honoured on the EKF/SDE path — \
                     the resets are ignored and compartment amounts carry through, in the \
                     filter's predictions the fit scores (IPRED). Use an ODE or analytical \
                     model if resets are required.",
                    n_reset_sde
                ),
            ));
        }
    }

    // Absorption lag times are not applied on the EKF/SDE path. `solve_ekf` never calls
    // `DoseAttrMap::lagtime`: the bolus lands at the raw `dose.time`, `active_infusions`
    // is handed an empty lag slice, and the `TAD` anchor is computed at zero lag. Same
    // silent-drop shape as `W_SDE_RESET` above (#1263 review).
    if model.is_sde() && model.has_lagtime() {
        diags.push(Diagnostic::warning(
            "W_SDE_LAGTIME",
            "This model declares an absorption lag time (`lagtime` / `ALAGn`) with a \
             [diffusion] (SDE) model. Lag times are not yet honoured on the EKF/SDE \
             path — every dose is applied at its record time and the lag is ignored, in \
             the filter's predictions the fit scores (IPRED). Use an ODE or analytical \
             model if the lag matters."
                .to_string(),
        ));
    }

    // The filter evaluates the individual parameters once per subject, at its baseline
    // covariates (#1285): a referenced covariate that varies within a subject is read at its
    // first value in the predictions the fit scores.
    if model.is_sde() {
        let n_tv = population
            .subjects
            .iter()
            .filter(|s| {
                s.time_varying_covariate_names()
                    .iter()
                    .any(|c| model.referenced_covariates.contains(c))
            })
            .count();
        if n_tv > 0 {
            diags.push(Diagnostic::warning(
                "W_SDE_TV_COVARIATE",
                format!(
                    "{n_tv} subject(s) have a time-varying covariate the model reads, with a \
                     [diffusion] (SDE) model. The EKF evaluates the individual parameters once \
                     per subject at the baseline covariates, so the filter's predictions the \
                     fit scores (IPRED) read each covariate at its first value. Use an ODE or \
                     analytical model if the change matters."
                ),
            ));
        }
    }

    // Analytic absorption flip-flop diagnostic (#634 review finding 3; IG #790). The
    // IG closed form converges only when the disposition rate is below the tilting
    // abscissa `1/(2·MAT·CV²)`, with the *fast* macro-rate `α` for 2-cpt and `ke = CL/V`
    // for 1-cpt (transit serves every rate, #3258). Outside that domain the
    // closed form returns an identically-zero profile — parameter-dependent, so
    // `check_absorption_closed_form_support` can't reject it up front, and with a
    // proportional error model an all-zero IPRED silently degenerates the likelihood with
    // no other diagnostic. Evaluated on typical values (η = 0) per subject so a covariate
    // pushing the typical profile into the flip-flop regime is caught. Reported once,
    // naming the first affected subject. Only a **twin-carrying** model is warned here — it
    // is auto-rerouted per evaluation (`pk::effective_model_for_eval`), so the closed form's
    // zero never reaches the objective and this is an informational heads-up. A **twin-less**
    // flip-flop model (lagtime / `f` / user `[odes]`) has nothing to reroute to and is a hard
    // error instead (`check_absorption_flip_flop_no_twin`), rejected at
    // fit / predict / simulate / `ferx check`.
    let zero_eta = vec![0.0_f64; model.n_eta + model.n_kappa];
    if matches!(model.pk_model, PkModel::OneCptIg | PkModel::TwoCptIg)
        && model.absorption_ode_equivalent.is_some()
    {
        for subject in &population.subjects {
            // Reuse the exact runtime reroute decision (validity + domain + confluent), so
            // this heads-up fires precisely when a flip-flop reroute happens.
            if !crate::pk::absorption_flip_flop_at(model, subject, &init_params.theta, &zero_eta) {
                continue;
            }
            let pk = (model.pk_param_fn)(&init_params.theta, &zero_eta, &subject.covariates, 0.0);
            let (cl, v1) = (pk.cl(), pk.v());
            // The fast disposition rate (2-cpt macro-rate `α`, else `ke`) and the tilting
            // abscissa, for the informational message.
            let disp_rate = match model.pk_model {
                PkModel::TwoCptIg => {
                    crate::sens::two_cpt::macro_rates_g::<f64>(cl, v1, pk.q(), pk.v2()).0
                }
                _ => cl / v1,
            };
            let (abscissa, abscissa_label, code, ode_fn, params) = (
                1.0 / (2.0 * pk.mat() * pk.cv2()),
                "IG abscissa 1/(2·MAT·CV²)",
                "W_IG_FLIP_FLOP",
                "igd",
                "MAT / CV² / CL",
            );
            // `absorption_flip_flop_at` also returns true on the 2-cpt confluent-eigenvalue
            // corner (`|α−β|<1e-12`), where `disp_rate = α < abscissa`. That corner is
            // physically unreachable for positive params, but skip the flip-flop-worded
            // heads-up there anyway so its "disposition rate ≥ abscissa" claim can never
            // misreport (the reroute to the ODE twin is still correct either way).
            if disp_rate < abscissa {
                continue;
            }
            // Auto-handled: the flip-flop reroute (`pk::effective_model_for_eval`) evaluates
            // the ODE twin for these parameters, so the profile is correct — an informational
            // heads-up, not an error. (A twin-less flip-flop model is rejected up front by
            // `check_absorption_flip_flop_no_twin`.)
            let msg = format!(
                "{} disposition rate ({:.4}) ≥ {} ({:.4}) at typical values (subject {}): the \
                 flip-flop regime, outside the analytic absorption closed form's convergence \
                 domain. ferx automatically evaluates the equivalent ODE {} model for such \
                 parameters (correct, but slower than the closed form) — check the {} starting \
                 estimates if the flip-flop is unexpected.",
                model.pk_model.canonical_name(),
                disp_rate,
                abscissa_label,
                abscissa,
                subject.id,
                ode_fn,
                params
            );
            diags.push(Diagnostic::warning(code, msg));
            break;
        }
    }

    // An `L2` column that nothing consumes (#830). `L2` is a reserved level-2
    // grouping data item, so the reader always treats it as the block_sigma
    // pairing id and never as a covariate. If the model declares no block_sigma
    // correlated residual, an `L2` column is inert — and if the user actually
    // meant it as a covariate it has silently vanished. Surface that.
    if model.residual_correlations.is_empty()
        && population.subjects.iter().any(|s| !s.obs_l2.is_empty())
    {
        diags.push(Diagnostic::warning(
            "W_L2_UNUSED",
            "The dataset has an `L2` column but the model declares no block_sigma \
             correlated residual, so `L2` is read as the reserved level-2 grouping \
             id and is not available as a covariate. Rename the column if you \
             intended it as a covariate."
                .to_string(),
        ));
    }

    // block_sigma cross correlations with an ambiguous (time, occasion) fallback
    // pairing (#830). Without an `L2` grouping column the reader pairs co-temporal
    // correlated rows one-to-one in file row order. That is unambiguous for the
    // standard two-row layout (one total + one unbound per draw), but when a
    // (time, occasion) group holds a row that could correlate with two or more
    // others — e.g. replicate assays written as total1, unbound1, total2, unbound2
    // — the resulting cross covariances depend on the physical CSV row order.
    // Point the user at an explicit `L2` column, which makes the grouping
    // order-independent.
    if !model.residual_correlations.is_empty() {
        use crate::stats::residual_error::loadings_share_correlation;
        let n_sigma = init_params.sigma.values.len();
        let corrs = &model.residual_correlations;
        let n_ambiguous = population
            .subjects
            .iter()
            // A subject that already carries any L2 id is explicitly grouped —
            // its pairing does not depend on row order.
            .filter(|s| !s.obs_l2.iter().any(|&id| id != 0))
            .filter(|s| {
                let loads: Vec<Vec<(usize, f64)>> = s
                    .obs_cmts
                    .iter()
                    .map(|&cmt| model.error_spec.sigma_loadings(cmt, 1.0, n_sigma))
                    .collect();
                // Group observation indices by (time, occasion) and flag any group
                // where a row structurally shares a correlation with ≥2 others —
                // the case where greedy row-order pairing is ambiguous. "Time" is
                // the instant the residual pairing itself uses (`same_instant`).
                let n = s.obs_times.len();
                let occ = |j: usize| s.occasions.get(j).copied().unwrap_or(0);
                let together = |j: usize, k: usize| s.same_instant(j, k) && occ(j) == occ(k);
                (0..n).any(|j| {
                    if loads.get(j).is_none_or(|l| l.is_empty()) {
                        return false;
                    }
                    let degree = (0..n)
                        .filter(|&k| k != j && together(j, k))
                        .filter(|&k| {
                            loads
                                .get(k)
                                .zip(loads.get(j))
                                .is_some_and(|(lk, lj)| loadings_share_correlation(lj, lk, corrs))
                        })
                        .count();
                    degree >= 2
                })
            })
            .count();
        if n_ambiguous > 0 {
            diags.push(Diagnostic::warning(
                "W_BLOCK_SIGMA_L2_ORDER",
                format!(
                    "{} subject(s) have a block_sigma correlated residual whose \
                     co-temporal rows can pair more than one way, and the dataset \
                     has no L2 grouping column — the cross covariances are paired \
                     one-to-one in CSV row order, so reordering rows would change \
                     the fit. Add an explicit `L2` column giving each correlated \
                     unit its own id to make the pairing order-independent.",
                    n_ambiguous
                ),
            ));
        }
    }

    diags.extend(additive_init_scale_warnings(model, population, init_params));

    diags
}

/// Warn when a `combined` error model's **additive** SD initial estimate is
/// negligible relative to the scale of the observations it covers.
///
/// With a combined variance `Var(f) = (f·σ_prop)² + σ_add²`, an additive init
/// orders of magnitude below the data starts the fit in a near-pure-proportional
/// regime where low-magnitude observations receive enormous `1/Var` weight. On
/// multimodal / over-parameterised problems the optimizer can then settle in a
/// local minimum where the additive term stays collapsed (σ_add ≈ 0) and the
/// proportional term inflates — the *worse* basin. The cyclophosphamide
/// parent→metabolite fit is the canonical case: additive variance seeded at 0.5
/// traps at ≈0.94, whereas the global optimum is ≈1878 (~50 OFV points better);
/// both ferx and NONMEM miss it from that start, Pumas found it.
///
/// This is a **pre-fit heuristic on the initial estimate only** — it never
/// changes the value (per the warn-only design), it advises a larger start.
/// The threshold is deliberately conservative (additive SD below 1% of the data
/// scale): a genuinely small-but-intended additive floor of a few % of the data
/// does not trip it; only an essentially-zero start does.
fn additive_init_scale_warnings(
    model: &CompiledModel, population: &Population, init_params: &ModelParameters,
) -> Vec<Diagnostic> {
    use crate::types::{EndpointError, ErrorModel, ErrorSpec, SigmaType};
    use std::collections::HashMap;

    let mut diags = Vec::new();

    // (additive global sigma index, endpoint dispatch key or None for `Single`,
    // scope label). For `Combined` the additive sigma is the 2nd sigma
    // (residual_variance uses sigma[0]=prop, sigma[1]=add); for `Single` the
    // global sigma vector is in that order, for `PerCmt`/`Selected` the
    // endpoint's `sigma_idx[1]`. `PerCmt` keys are 1-based CMTs; `Selected` keys
    // are 0-based covariate-branch indices — labelled `endpoint=` not `CMT=` so
    // the message doesn't misname a branch as a compartment.
    let mut combined_endpoints: Vec<(usize, Option<usize>, String)> = Vec::new();
    let mut push_endpoints = |map: &HashMap<usize, EndpointError>, label: &str| {
        for (&key, ee) in map {
            if ee.error_model == ErrorModel::Combined {
                if let Some(pos) =
                    ee.error_model.sigma_types().iter().position(|t| *t == SigmaType::Additive)
                {
                    if let Some(&idx) = ee.sigma_idx.get(pos) {
                        combined_endpoints.push((idx, Some(key), format!("{label}={key}")));
                    }
                }
            }
        }
    };
    match &model.error_spec {
        ErrorSpec::Single(ErrorModel::Combined) => {
            combined_endpoints.push((1, None, "all observations".to_string()))
        }
        ErrorSpec::Single(_) => {}
        ErrorSpec::PerCmt(map) => push_endpoints(map, "CMT"),
        ErrorSpec::Selected { endpoints, .. } => push_endpoints(endpoints, "endpoint"),
    }
    // Deterministic order: HashMap iteration (PerCmt/Selected) is unordered.
    combined_endpoints.sort_unstable();

    for (add_idx, key, scope) in combined_endpoints {
        let Some(&add_sd_init) = init_params.sigma.values.get(add_idx) else {
            continue;
        };
        // |DV| of the observations this endpoint covers.
        let mut mags: Vec<f64> = Vec::new();
        for subject in &population.subjects {
            for (j, &obs) in subject.observations.iter().enumerate() {
                let covered = match key {
                    None => true,
                    Some(k) => model.error_spec.obs_key(subject, j) == k,
                };
                if covered {
                    let v = obs.abs();
                    if v.is_finite() {
                        mags.push(v);
                    }
                }
            }
        }
        let sigma_name = init_params
            .sigma
            .names
            .get(add_idx)
            .cloned()
            .unwrap_or_else(|| format!("SIGMA({})", add_idx + 1));
        if let Some(d) = additive_init_scale_check(&scope, &sigma_name, add_sd_init, &mut mags) {
            diags.push(d);
        }
    }

    diags
}

/// Pure decision for [`additive_init_scale_warnings`]: given one combined
/// endpoint's additive SD initial estimate and the `|DV|` magnitudes of the
/// observations it covers, return a warning iff the additive start is negligible
/// (below [`NEGLIGIBLE_ADD_FRACTION`]) relative to the data scale (median `|DV|`).
///
/// `mags` is taken by `&mut` because it is sorted in place to find the median;
/// the caller does not reuse it afterwards. Returns `None` for an empty/all-zero
/// data scale (nothing to compare against) or a non-negligible additive start.
fn additive_init_scale_check(
    scope: &str, sigma_name: &str, add_sd_init: f64, mags: &mut [f64],
) -> Option<Diagnostic> {
    if mags.is_empty() {
        return None;
    }
    mags.cold_sort_by(&|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    let mid = mags.len() / 2;
    let data_scale =
        if mags.len() % 2 == 1 { mags[mid] } else { 0.5 * (mags[mid - 1] + mags[mid]) };
    if data_scale <= 0.0 || add_sd_init >= NEGLIGIBLE_ADD_FRACTION * data_scale {
        return None;
    }
    Some(Diagnostic::warning(
        "W_ADDITIVE_INIT_SCALE",
        format!(
            "Combined error model on {scope}: additive SD initial estimate \
             '{sigma_name}' = {add_sd_init:.4} is negligible (< {pct:.0}%) \
             relative to the data scale (median |DV| = {data_scale:.4}). A \
             near-zero additive start can trap the fit in a local minimum where \
             the additive term collapses and the proportional term inflates — \
             the worse basin on multimodal problems. If the fit converges with \
             this additive variance near zero, retry from a larger additive \
             initial estimate (e.g. SD ≈ {suggest:.4}, ~10% of the data scale \
             — median |DV| / 10).",
            pct = NEGLIGIBLE_ADD_FRACTION * 100.0,
            suggest = 0.1 * data_scale,
        ),
    ))
}

/// Additive SD init counts as "negligible" below this fraction of the data scale
/// (median `|DV|`) — deliberately conservative so a genuinely small-but-intended
/// additive floor of a few % of the data does not trip the warning.
const NEGLIGIBLE_ADD_FRACTION: f64 = 0.01;

/// Warn when observations with `DV = 0` are scored by a residual error model whose
/// variance is zero at a zero prediction — pure `proportional`, a `power(...)` magnitude,
/// or a `combined` one whose additive SD starts at 0 (#2459).
///
/// Such a row has no stable likelihood. With `r = −f`, `r²/V = 1/σ²` is constant while
/// `ln V = ln(f²σ²)` keeps falling as `f → 0⁺`, down to the subnormal guard
/// ([`crate::stats::residual_error::variance_is_guarded`] replaces `V < f64::MIN_POSITIVE`
/// by `1e-12`), so each row can be worth about `ln(2.2e-308) ≈ −708` of `−2LL` — and then
/// `ln(1e-12) ≈ −27.6` at `f = 0` exactly. Until #2443 an absolute `1e-12` floor capped the
/// reward; without it, `per_route_lag_fit_recovers_lag`'s 58-row noise-free fixture ended
/// `converged: true` at OFV −389.78 with TVCL 5.2% off, while the truth scores −1024.67.
///
/// "Zero at a zero prediction" is asked of the engine itself
/// ([`ErrorSpec::variance_at_raw`](crate::types::ErrorSpec) at `f = 0` and the starting σ),
/// not of the error model's name, so every magnitude form the dispatch knows is covered.
/// `NaN` (an unregistered `PerCmt` key) is not zero and does not warn. A per-observation
/// magnitude multiplier (#484) scales σ slots, so it cannot make a zero variance non-zero.
///
/// The rows scored as Gaussian are the ones counted: non-Gaussian endpoint rows, FREM
/// covariate rows and rows censored under `bloq_method = m3` are skipped, exactly as
/// `obs_nll_subject_from_preds` skips them; under the default `drop` a `CENS != 0` row is
/// fitted at its `DV` and is counted.
///
/// Fit-only — `fit()` and `ferx check` — and deliberately **not** in
/// `check_model_data_warnings`, whose bundle `simulate()` / `predict()` also report:
/// `DV = 0` is the usual placeholder of a simulation template, where nothing is scored.
///
/// The censoring method is the one the running call scores under, `model.bloq_in_force()`
/// (#1824): `fit()` has armed its `FitOptions::bloq_method` override by the time this runs,
/// and on `ferx check` parsing has stamped the model file's onto the model.
pub(crate) fn check_zero_dv_magnitude_only(
    model: &CompiledModel, population: &Population, init_params: &ModelParameters,
) -> Option<Diagnostic> {
    zero_dv_magnitude_only_under(model, population, init_params, model.bloq_in_force())
}

/// [`check_zero_dv_magnitude_only`] under an explicit censoring method, for its unit tests.
fn zero_dv_magnitude_only_under(
    model: &CompiledModel, population: &Population, init_params: &ModelParameters,
    bloq: crate::types::BloqMethod,
) -> Option<Diagnostic> {
    let sigma = &init_params.sigma.values;
    let mut n_rows = 0usize;
    let mut n_subjects = 0usize;
    let mut first: Option<(String, f64)> = None;
    for subject in &population.subjects {
        let mut hit = false;
        for (j, &y) in subject.observations.iter().enumerate() {
            if y != 0.0 {
                continue;
            }
            #[cfg(feature = "survival")]
            if !model.endpoints.is_empty()
                && subject.obs_cmts.get(j).is_some_and(|c| model.endpoints.contains_key(c))
            {
                continue;
            }
            if subject.fremtype.get(j).copied().unwrap_or(0) > 0
                || bloq.is_censored_row(subject.cens.get(j).copied().unwrap_or(0))
            {
                continue;
            }
            let key = model.error_spec.obs_key(subject, j);
            let v0 = model.error_spec.variance_at_raw(key, 0.0, sigma);
            if !(v0.is_finite() && v0 < f64::MIN_POSITIVE) {
                continue;
            }
            n_rows += 1;
            hit = true;
            if first.is_none() {
                let t = subject.obs_times.get(j).copied().unwrap_or(f64::NAN);
                first = Some((subject.id.clone(), t));
            }
        }
        n_subjects += usize::from(hit);
    }
    let (id, t) = first?;
    Some(Diagnostic::warning(
        "W_ZERO_DV_MAGNITUDE_ONLY",
        format!(
            "W_ZERO_DV_MAGNITUDE_ONLY: {n_rows} observation(s) in {n_subjects} subject(s) \
             have DV = 0 (first: ID {id} at time {t}) under a residual error model whose \
             variance is zero at a zero prediction (proportional, power, or an additive \
             SD that starts at 0). These rows have no stable likelihood: as the prediction \
             approaches 0 from above, their log-variance keeps falling down to the subnormal \
             guard (about -708 per row in -2LL), so a fit can trade structural accuracy for \
             them and stop at a wrong optimum that still reports converged. Add an additive \
             component (combined(...)), or remove these rows (e.g. pre-dose or pre-lag \
             zeros); a below-LLOQ row belongs in CENS = 1 with DV = LLOQ and \
             bloq_method = m3."
        ),
    ))
}

#[cfg(test)]
#[path = "tests/ss_absolute_time_tests.rs"]
mod ss_absolute_time_tests;

#[cfg(test)]
#[path = "tests/additive_init_scale_tests.rs"]
mod additive_init_scale_tests;

#[cfg(test)]
#[path = "tests/zero_dv_magnitude_only_tests.rs"]
mod zero_dv_magnitude_only_tests;

#[cfg(test)]
#[path = "tests/residual_magnitude_tests.rs"]
mod residual_magnitude_tests;

#[cfg(test)]
#[path = "tests/residual_correlation_tests.rs"]
mod residual_correlation_tests;

#[cfg(test)]
#[path = "tests/kappa_weight_tests.rs"]
mod kappa_weight_tests;

#[cfg(test)]
#[path = "tests/smooth_likelihood_tests.rs"]
mod smooth_likelihood_tests;

#[cfg(test)]
#[path = "tests/vi_option_tests.rs"]
mod vi_option_tests;

/// Feature-presence (data-independent) *warning*-level checks for experimental
/// features (issue #175). Stochastic differential equations and neural-network
/// components are classified `experimental` in the Feature Maturity docs: tested
/// only on a handful of toy examples. We emit a warning whenever they are used
/// so results are applied with appropriate caution.
///
/// Kept separate from [`check_model_data_warnings`] because these depend only on
/// the compiled `model`, not on the dataset — so `ferx check model.ferx` (no
/// `--data`) and `fit()` both surface them. Non-fatal: `fit()` pushes the
/// messages into `FitResult.warnings`; `ferx check` reports them as warnings.
pub fn check_experimental_features(model: &CompiledModel) -> Vec<Diagnostic> {
    let mut diags = Vec::new();

    if model.is_sde() {
        diags.push(Diagnostic::warning(
            "W_EXPERIMENTAL_SDE",
            "Stochastic differential equations ([diffusion] / Extended Kalman \
             Filter) are an EXPERIMENTAL feature: validated only on a small set \
             of toy examples, with estimator support limited to FOCE/FOCEI. \
             Standard errors and convergence behaviour are not yet proven across \
             diverse datasets — validate results carefully before relying on \
             them. The filter corrects its state with each observation: a \
             [diffusion] fit scores the filter's one-step-ahead predictions, which \
             are the sdtab IPRED. It evaluates the individual parameters once per \
             subject, at the baseline covariates. \
             See the Feature Maturity and SDE pages in the documentation.",
        ));
    }
    #[cfg(feature = "nn")]
    if !model.covariate_nns.is_empty() {
        diags.push(Diagnostic::warning(
            "W_EXPERIMENTAL_NN",
            "Neural-network model components ([covariate_nn] / deep compartment \
             models) are an EXPERIMENTAL feature: validated only on a small set \
             of toy examples. Standard errors for network weights are not \
             reliable and the syntax may still change — validate results \
             carefully before relying on them. See the Feature Maturity page in \
             the documentation.",
        ));
    }

    diags
}

/// `W_NN_BARE_OUTPUT_START` (#1561): a `[covariate_nn]` block whose starting `theta`
/// leaves every output-layer bias at 0 while its output-layer weights are live — the
/// parser's start when the block declares no `init`. Each output then begins at
/// `activation(0)` (0.693 for `softplus`) whatever parameter it feeds.
///
/// That start changes the answer, not just the run time. On
/// `tests/fixtures/two_cpt_dcm_regularized.ferx` without its `init` line, the
/// unpenalized FOCEI fit reports `converged = true` at OFV −234, nearly 1000 above
/// the −1252 the same model reaches from a declared `init`, and above the
/// covariate-free point inside its own parameter space (−1185). Nothing at the end of
/// the fit can tell those two apart, so the only place to say it is before the start.
///
/// Reads the start the caller passes rather than `model.default_params`: a warm start
/// from a fitted point has non-zero biases and must not be told to declare `init`.
/// `fit()` passes its initial parameters, `ferx check` the model's defaults.
#[cfg(feature = "nn")]
pub(crate) fn check_nn_bare_output_start(model: &CompiledModel, theta: &[f64]) -> Vec<Diagnostic> {
    let mut diags = Vec::new();
    for nn in &model.covariate_nns {
        use crate::nn::CovariateMapper;
        let mlp = nn.mapper.mlp();
        let Some(w) = theta.get(nn.weights_offset..nn.weights_offset + mlp.n_weights()) else {
            continue;
        };
        let biases_zero = (0..mlp.n_outputs()).all(|k| w[mlp.output_bias_index(k)] == 0.0);
        let weights_live = w[mlp.output_weight_range()].iter().any(|&x| x != 0.0);
        if !(biases_zero && weights_live) {
            continue;
        }
        let act = mlp.output_activation();
        diags.push(Diagnostic::warning(
            "W_NN_BARE_OUTPUT_START",
            format!(
                "W_NN_BARE_OUTPUT_START: [covariate_nn {name}] starts with every output-layer \
                 bias at 0, so each output ({outputs}) begins near {act}(0) = {v:.3} \
                 whatever parameter it feeds. A start that far from the data can end in a \
                 much worse optimum that still reports convergence. Declare `init = [...]` \
                 in the block, one plausible starting value per output on the parameter's \
                 own scale.",
                name = nn.name,
                outputs = nn.mapper.output_names().join(", "),
                act = act.as_str(),
                v = act.apply(0.0),
            ),
        ));
    }
    diags
}

/// `W_NN_UNSCALED_INPUT` (#2549): a `[covariate_nn]` input whose values in the data reach,
/// after the block's own `center`/`scale`, a magnitude that saturates a hidden unit by itself
/// at the first layer's initial weight scale. With Glorot weights of scale
/// `a = √(6 / (fan_in + fan_out))` a pre-activation past `3` puts `tanh` (and the sigmoid,
/// twice as wide) where its derivative is below 1e-2, so an input past `3 / a` does it alone.
/// There the layer is nearly blind to its input, and which optimum a fit reaches depends on
/// the path to it: on `examples/warfarin_dcm.ferx` before it declared `init` (a bare head and no
/// normalisation), starts perturbed by 1e-6 ended at OFV −164 or −1173 depending only on the
/// inner warm-start strategy. Saturating
/// hidden activations only; one warning per block, naming every such input.
#[cfg(feature = "nn")]
pub(crate) fn check_nn_input_scale(
    model: &CompiledModel, population: &crate::types::Population,
) -> Vec<Diagnostic> {
    use crate::nn::Activation;
    let mut diags = Vec::new();
    for nn in &model.covariate_nns {
        let mlp = nn.mapper.mlp();
        let width = match mlp.hidden_activation() {
            Activation::Tanh => 3.0,
            Activation::Sigmoid => 6.0,
            _ => continue,
        };
        let sizes = mlp.layer_sizes();
        if sizes.len() < 3 {
            continue;
        }
        let a = (6.0 / (sizes[0] + sizes[1]) as f64).sqrt();
        let bound = width / a;
        let (center, scale) = (nn.mapper.input_center(), nn.mapper.input_scale());
        let mut flagged: Vec<String> = Vec::new();
        for (i, name) in nn.mapper.input_names().iter().enumerate() {
            // Every value the network can be handed: the subject-static covariates and each
            // record's own snapshot (a time-varying input is read per record). A missing value
            // (non-finite in the data) is not an input; `scale` is finite and non-zero by
            // construction (the block is refused at parse otherwise, `NnError`), so a finite
            // value has a finite `z`.
            let worst = population
                .subjects
                .iter()
                .flat_map(|s| {
                    std::iter::once(&s.covariates)
                        .chain((0..s.obs_times.len()).map(|j| s.obs_cov(j)))
                        .chain((0..s.doses.len()).map(|k| s.dose_cov(k)))
                        .chain((0..s.pk_only_times.len()).map(|m| s.pk_only_cov(m)))
                })
                .filter_map(|c| c.get(name).copied())
                .filter(|x| x.is_finite())
                .map(|x| ((x - center[i]) / scale[i]).abs())
                .fold(0.0f64, f64::max);
            if worst > bound {
                flagged.push(format!("{name} (|z| up to {worst:.3})"));
            }
        }
        if flagged.is_empty() {
            continue;
        }
        diags.push(Diagnostic::warning(
            "W_NN_UNSCALED_INPUT",
            format!(
                "W_NN_UNSCALED_INPUT: [covariate_nn {name}] input {list} reaches past \
                 {bound:.3} after the block's center/scale, where one input alone saturates \
                 a {act} unit at the first layer's initial weight scale. A saturated layer \
                 barely learns, and which optimum the fit reaches can then depend on the path \
                 to it. Declare `center` and `scale` in the block (the input's mean and SD, \
                 or its range) so the inputs land within a few units of 0.",
                name = nn.name,
                list = flagged.join(", "),
                act = mlp.hidden_activation().as_str(),
            ),
        ));
    }
    diags
}

/// Map a free-text parse **warning** to its check-report code.
///
/// Warning sibling of [`parse_error_to_diagnostic`], and split out of
/// `validate_model_file`'s loop for the same reason: the mapping is a pure
/// string→code function, so it is worth testing directly rather than only
/// through a model file on disk. Each arm matches a sentinel the emitting site
/// carries verbatim (the `W_…` token, or a pinned phrase), so a reworded warning
/// falls through to the generic `W_PARSE` rather than silently mislabelling —
/// which is why the codes are asserted at both ends.
/// One parse warning as a check-report [`Diagnostic`]. A deprecated block
/// (#2913) carries its block and line, read back out of the message the way
/// [`parse_error_to_diagnostic`] reads the block-header errors; every other
/// warning keeps its full text under the code [`parse_warning_to_code`] picks.
fn parse_warning_to_diagnostic(w: &str) -> Diagnostic {
    let code = parse_warning_to_code(w);
    match w.strip_prefix(crate::parser::model_parser::DEPRECATED_BLOCK_PREFIX) {
        Some(rest) if code == crate::parser::model_parser::DEPRECATED_BLOCK_CODE => {
            locate(Diagnostic::warning(code, String::new()), w, rest)
        }
        _ => Diagnostic::warning(code, w.to_string()),
    }
}

fn parse_warning_to_code(w: &str) -> &'static str {
    if w.contains("declared in [parameters] but not referenced") {
        "W_UNUSED_PARAM"
    } else if w.contains("W_DERIVED_COVARIATE_SHADOW") {
        "W_DERIVED_COVARIATE_SHADOW"
    } else if w.contains("W_DERIVED_STEP_IGNORED") {
        "W_DERIVED_STEP_IGNORED"
    } else if w.contains("W_DERIVED_GRID_CMT_NAN") {
        "W_DERIVED_GRID_CMT_NAN"
    } else if w.contains("W_ABSORPTION_TWIN_DECLINED") {
        "W_ABSORPTION_TWIN_DECLINED"
    } else if w.contains("W_DENSITY_ADDITIVE") {
        "W_DENSITY_ADDITIVE"
    } else if w.starts_with(crate::types::ZERO_FIX_ETA_TOKEN) {
        crate::types::ZERO_FIX_ETA_TOKEN
    } else if w.contains(crate::parser::model_parser::DEPRECATED_BLOCK_CODE) {
        crate::parser::model_parser::DEPRECATED_BLOCK_CODE
    } else {
        "W_PARSE"
    }
}

/// Map a free-text parser error string to a single structured [`Diagnostic`].
/// Recognises the `"Missing [X] block"` shape (→ `E_MISSING_BLOCK`, with the block
/// name attached), the `--features nn` gate (→ `E_NN_FEATURE_DISABLED`), the
/// dose-attribute double use (→ `E_DOSE_ATTR_DOUBLE_USE`, #993), the
/// single-endpoint sigma order mismatch (→ `E_SIGMA_ORDER_MISMATCH`, #1001), the
/// scale tag on a `block_*` declaration (→ `E_BLOCK_VARIANCE_ONLY`, #1377), and
/// the block-header shapes (→ `E_UNKNOWN_BLOCK` /
/// `E_BLOCK_INSTANCE_NAME` / `E_BLOCK_FEATURE_DISABLED`, #1040); everything else is
/// a generic `E_PARSE`. Each shape is matched on a sentinel the emitting site is
/// pinned to by a test, so a reworded message cannot silently fall through to the
/// catch-all.
pub(crate) fn parse_error_to_diagnostic(err: &str) -> Diagnostic {
    // #1082: a `level` declaration beside `iov_column` / `iov_occasion`, or a kappa with
    // no `at` once levels are declared. The parser writes the code as the message's
    // prefix; the diagnostic carries it as its code and keeps the rest as the message.
    // #1065: the declaration and route halves of a `profile`d θ level block, same shape.
    // #3533: two θ / η / σ names that differ only in case, same shape.
    const MIXED: &str = "E_LEVEL_MIXED_WITH_IOV_COLUMN: ";
    for prefix in [
        MIXED,
        "E_PARAMETERS_CASE_TWINS: ",
        crate::parser::model_parser::PROFILE_SCOPE,
        crate::parser::model_parser::PROFILE_NOT_LINEAR,
    ] {
        if let Some(at) = err.find(prefix) {
            return Diagnostic::error(
                prefix.trim_end_matches(": "),
                err[at + prefix.len()..].to_string(),
            )
            .with_block("parameters");
        }
    }
    // #3165: a count / binary predictor reading a PK state. The message opens with its
    // block (`[count_model]: ` / `[binary_model]: `), so no `.with_block()`.
    #[cfg(feature = "survival")]
    if let Some(at) = err.find(crate::parser::model_parser::ENDPOINT_READS_STATE) {
        let prefix = crate::parser::model_parser::ENDPOINT_READS_STATE;
        return Diagnostic::error(
            prefix.trim_end_matches(": "),
            err[at + prefix.len()..].to_string(),
        );
    }
    if let Some(rest) = err.strip_prefix("Missing [") {
        if let Some(end) = rest.find(']') {
            let block = &rest[..end];
            return Diagnostic::error("E_MISSING_BLOCK", err.to_string()).with_block(block);
        }
    }
    if err.contains("[covariate_nn]") && err.contains("--features nn") {
        return Diagnostic::error("E_NN_FEATURE_DISABLED", err.to_string())
            .with_block("covariate_nn");
    }
    // #993/#1004: a dose attribute applied by the engine *and* read on the
    // prediction path. Worth its own code rather than a generic `E_PARSE` — the
    // fix is mechanical (drop the read, rename, or drop the `pk(...)` mapping),
    // so a consumer (`ferxtranslate`, `ferx-r`) can act on it rather than
    // surfacing prose. Two sentinels, one per remediation clause
    // `check_dose_attr_double_use` emits: the ODE wording ends in the
    // reserved-name clause, the analytical wording (#1004) in the
    // drop-the-mapping clause — renaming is the wrong repair there, since the
    // `f=`/`lagtime=` mapping follows the parameter.
    //
    // No `.with_block()`: the message already opens with the block it came from
    // (`[odes]: ` / `[scaling]: ` / `[adaptive_dosing]: `) like every other
    // block-scoped parse error, and the renderer prefixes the block it is given —
    // setting both prints it twice.
    if err.contains("reserved dose-attribute name")
        || err.contains("mapping from the `pk(...)` call")
    {
        return Diagnostic::error("E_DOSE_ATTR_DOUBLE_USE", err.to_string());
    }
    // #1001: a single-endpoint `[error_model]` naming its sigmas in an order other
    // than the `[parameters]` declaration order — which used to fit silently against
    // the leading slots instead. Its own code for the same reason as #993: the remedy
    // is mechanical (reorder one list), so a consumer can offer it rather than
    // reprinting prose. The sentinel is the rule clause the emitting arm in
    // `build_error_spec` always carries.
    //
    // Matched on a substring rather than a prefix, so it must not overlap the
    // block-header shapes below: this message opens with `[error_model] argument
    // …`, which none of their `strip_prefix` sentinels match, and none of their
    // messages carries this clause. The two families are independent, so their
    // relative order here is not load-bearing.
    //
    // No `.with_block()`: the message already opens with `[error_model] `, and the
    // renderer prefixes whatever block it is given — setting both prints it twice.
    if err.contains("consumed positionally") {
        return Diagnostic::error("E_SIGMA_ORDER_MISMATCH", err.to_string());
    }
    // #1377: a scale tag on a `block_omega` / `block_sigma` / `block_kappa`
    // declaration. Its own code rather than the `E_PARSE` catch-all for the same
    // reason as #993 and #1001: the remedy is mechanical — square each diagonal
    // entry and write the off-diagonals as covariances — so `ferxtranslate` or
    // ferx-r can offer it instead of reprinting prose. Until #1377 the tag was
    // dropped in silence and the file reported VALID, which is why the code is
    // worth having at all.
    //
    // The sentinel is the message's own prefix, ``[parameters]: `block_``, which
    // `reject_block_scale_tag` is the only writer of. Every other unrecognised
    // `[parameters]` line stays `E_PARSE` deliberately, since there is no
    // mechanical repair to offer for arbitrary trailing text.
    //
    // A prefix, not a substring of the whole message. That message quotes the
    // user's line, so `omega ETA_KA ~ 0.30 is variance-only` — an unrecognized
    // line whose text happened to contain the phrase — was raised to this code
    // with a "delete the tag" suggestion for a tag it did not have (#1388 review
    // round 3 #9). One gate: a second condition on the same message (an
    // `is variance-only` filter, an `Offending line:` split) rejected no input
    // the prefix accepts, so no test could see it go (round 4 #3).
    //
    // No `.with_block()`: the message already opens with `[parameters]`, and the
    // renderer prefixes whatever block it is given — setting both prints it
    // twice. Same reasoning as `E_SIGMA_ORDER_MISMATCH` above.
    if let Some(head) = err.strip_prefix("[parameters]: `block_") {
        // The repair travels as a field, not only inside the prose (#1388
        // review): a mechanical remedy is the whole reason this shape has a code
        // of its own, and a consumer that offers a fix should not have to scrape
        // the sentence apart to find it.
        //
        // Which repair applies depends on the tag the author wrote. `(sd)` means
        // the numbers are wrong and have to change; `(variance)` / `(var)` means
        // the numbers were right all along and only the tag has to go. Telling a
        // `(variance)` author to "square each SD" is worse than saying nothing --
        // they wrote variances already, and squaring them would break a correct
        // model. The tag is read back out of the one phrase the emitting arm
        // always carries it in, at its first occurrence: the emitter writes it
        // before the quoted line.
        let tag_is_sd =
            head.split_once("the scale tag `(").is_some_and(|(_, rest)| rest.starts_with("sd)`"));
        let suggestion = if tag_is_sd {
            "square each SD into a variance and write the off-diagonals as covariances"
        } else {
            "delete the tag: the lower triangle is already variances and covariances, \
             so the numbers do not change"
        };
        return Diagnostic::error("E_BLOCK_VARIANCE_ONLY", err.to_string())
            .with_suggestion(suggestion);
    }
    // #1040: the block-header shapes the parser used to drop silently.
    // `check_block_names` writes each offending header as ``[name] (line N)``,
    // so the block / line the check report wants come straight out of the
    // message — this path has no `ParsedModel` to read `block_lines` from,
    // since a parse error is terminal.
    if let Some(rest) = err.strip_prefix("Unknown block `[") {
        let mut d = Diagnostic::error("E_UNKNOWN_BLOCK", String::new());
        if let Some(near) =
            block_type(rest).and_then(|b| crate::parser::model_parser::nearest_block_name(&b))
        {
            d = d.with_suggestion(format!("did you mean `[{near}]`?"));
        }
        return locate(d, err, rest);
    }
    if let Some(rest) = err.strip_prefix("Block `[") {
        // Match each shape on its own sentinel rather than letting one be the
        // `else` of the other: a future ``Block `[…]`` message that is neither
        // must fall through to `E_PARSE`, not be mis-coded as the last branch.
        let code = if err.contains("instance name") {
            "E_BLOCK_INSTANCE_NAME"
        } else if err.contains("requires building ferx-core with `--features") {
            "E_BLOCK_FEATURE_DISABLED"
        } else {
            return Diagnostic::error("E_PARSE", err.to_string());
        };
        return locate(Diagnostic::error(code, String::new()), err, rest);
    }
    Diagnostic::error("E_PARSE", err.to_string())
}

#[cfg(test)]
#[path = "tests/block_name_diagnostic_tests.rs"]
mod block_name_diagnostic_tests;

#[cfg(test)]
#[path = "tests/check_data_read_tests.rs"]
mod check_data_read_tests;

#[cfg(test)]
#[path = "tests/model_name_report_tests.rs"]
mod model_name_report_tests;

/// Give a block-header diagnostic its message plus whatever location the
/// message text carries.
///
/// `err` is the whole parser error; `rest` is its tail, starting just after the
/// opening ``` `[ ```. The block type always transfers to `block`.
///
/// The line is only lifted into `line` when the message names exactly **one**
/// header — the structured field points at a single place, so promoting the
/// first of several would silently mislocate the rest. In that unambiguous case
/// the ` (line N)` is also *removed* from the message, since the renderer
/// already prints `block:line` ahead of it and repeating it reads as
/// `fit_option:16: … (line 16)`. With several headers the message keeps every
/// parenthetical (each finding needs its own) and no `line` is attached.
fn locate(mut d: Diagnostic, err: &str, rest: &str) -> Diagnostic {
    if let Some(b) = block_type(rest) {
        d = d.with_block(b);
    }
    let mut lines = line_spans(err);
    match (lines.next(), lines.next()) {
        (Some((span, n)), None) => {
            let mut message = String::with_capacity(err.len());
            message.push_str(&err[..span.0]);
            message.push_str(&err[span.1..]);
            d.message = message;
            d.with_line(n)
        }
        _ => {
            d.message = err.to_string();
            d
        }
    }
}

/// The block *type* out of the tail of a `check_block_names` message — `rest`
/// starts just after the opening ``` `[ ```, e.g. ``covariate_nn X]` (line 7)
/// requires …``. An instance name, when present, is dropped: `block` names the
/// type, matching every other block-scoped diagnostic.
fn block_type(rest: &str) -> Option<String> {
    rest.find(']')
        .and_then(|end| rest[..end].split_whitespace().next())
        .filter(|b| !b.is_empty())
        .map(str::to_string)
}

/// Every ` (line N)` in `msg`, as `((start, end), N)` byte spans over `msg`.
/// The leading space is part of the span so removing one leaves no double
/// space behind.
fn line_spans(msg: &str) -> impl Iterator<Item = ((usize, usize), usize)> + '_ {
    msg.match_indices(" (line ").filter_map(move |(at, pat)| {
        let digits_at = at + pat.len();
        let digits = &msg[digits_at..];
        let end = digits.find(')')?;
        let n = digits[..end].parse::<usize>().ok()?;
        Some(((at, digits_at + end + 1), n))
    })
}

/// Validate a model file (and optionally a dataset) **without fitting**.
///
/// Runs the parser plus every data-independent and data-dependent check,
/// collecting *all* findings into a [`CheckReport`] (rather than stopping at the
/// first, as `fit()` does). This is the engine behind the `ferx check` CLI
/// command and is the fast `author → diagnose → fix` loop for tools and agents.
///
/// When neither `data_path` nor the model's own `[data]` block (#690) resolve
/// to a path, only parse/structural and model/option compatibility validation
/// runs (no data is read). Otherwise the CSV is read and the covariate /
/// per-CMT / steady-state / lag-time checks run as well. An explicit
/// `data_path` overrides the model's `[data]` block, with a warning
/// diagnostic when the two differ (see [`resolve_data_path`]).
///
/// The checks run against the model file's own `[fit_options]` and
/// `[data_selection]`. To check against the settings a fit with call-time
/// overrides actually uses, call [`validate_model_file_with`].
pub fn validate_model_file(model_path: &str, data_path: Option<&str>) -> CheckReport {
    validate_model_file_with(model_path, data_path, &[])
}

/// [`validate_model_file`], against the options a fit with call-time overrides
/// runs with (#2165).
///
/// `overrides` are `(key, value)` fit-option pairs — the keys of `[fit_options]`
/// and `[data_selection]` (`ignore`, `accept`, `ignore_subjects`) — applied in
/// order on top of the model file's own options with
/// [`apply_fit_option`](crate::parser::model_parser::apply_fit_option) (and
/// `method`, one method or a `[a, b]` chain, as a `[fit_options]` line reads it),
/// the way ferx-r's `ferx_fit(settings = …)` builds the options it fits with: a later
/// value of a scalar key wins, a selection clause is added to the file's. Every
/// check reads the merged options — `check_model_options`, the variance-rail,
/// box and prior checks, the data read's selection filter and `iov_column`,
/// and the `iov_occasion` the model–data checks group occasions by — so a
/// finding the fit would not produce is not reported, and one it would is.
///
/// A pair that cannot be applied — an unknown key, or a value the key does not
/// accept — is an `E_FIT_OPTION` error, one per pair, and like a model file that
/// does not parse it is terminal: the report carries only those diagnostics,
/// since the options every other check would read are not ones any fit runs
/// with. An empty `overrides` is exactly [`validate_model_file`].
pub fn validate_model_file_with(
    model_path: &str, data_path: Option<&str>, overrides: &[(String, String)],
) -> CheckReport {
    use crate::io::model_source::ModelSource;

    if super::run_spec::is_run_spec_path(Path::new(model_path)) {
        return validate_run_spec(model_path, data_path, overrides);
    }

    // 1. Read and parse, once (#1752): the binding step below takes its text from
    //    this read, so nothing reads the file a second time. A failure is terminal —
    //    without an AST there is nothing further to validate, so return a report
    //    carrying just that diagnostic, under the file stem (the declared name is
    //    not recoverable without a parse). A file that cannot be read is
    //    `E_MODEL_READ` with no block; one that does not parse gets the parse's code.
    let (mut parsed, model_text) = match ModelSource::load(Path::new(model_path), None, "") {
        Ok(src) => (src.parsed, src.text),
        Err(e) => {
            let stem = Path::new(model_path)
                .file_stem()
                .and_then(|s| s.to_str())
                .unwrap_or("model")
                .to_string();
            let data = data_path.map(|s| s.to_string());
            return CheckReport::new(stem, data, vec![model_source_diagnostic(e)]);
        }
    };
    // The report's `model` is the name the fit will carry — the declared
    // `model NAME`, else the file stem — resolved by the same function the
    // fit entry points use, so `ferx check` and `ferx run` cannot disagree on
    // it (#1395: the check report used the stem unconditionally).
    super::run::set_model_name(&mut parsed.model, model_path);
    let model_name = parsed.model.name.clone();

    // Call-time overrides (#2165), merged before anything reads the options. A
    // pair that does not apply is terminal, like a parse failure: the checks
    // below would describe options no fit runs with.
    let override_errors = apply_fit_option_overrides(&mut parsed, overrides);
    if !override_errors.is_empty() {
        return CheckReport::new(model_name, data_path.map(|s| s.to_string()), override_errors);
    }

    // Resolve which dataset (if any) to check against: an explicit
    // `data_path` wins over the model's `[data]` block; absence of both just
    // means the data-dependent checks below are skipped, so any `Err` here
    // (neither given) is not itself a diagnostic.
    let (data_path, data_path_warning) =
        match resolve_data_path(parsed.data_path.as_deref(), data_path) {
            Ok((p, w)) => (Some(p), w),
            Err(_) => (None, None),
        };
    let data_path = data_path.as_deref();
    let data = data_path.map(|s| s.to_string());

    let mut diags: Vec<Diagnostic> = Vec::new();
    if let Some(w) = data_path_warning {
        diags.push(Diagnostic::warning("W_DATA_PATH_OVERRIDE", w));
    }

    // 2a. Parse-time warnings collected during parsing (unused parameters,
    //     mu-referencing diagnostics, etc.). Each warning embeds its own block
    //     context in the message text; we use W_PARSE as the generic code here
    //     rather than a narrower code that would mislabel unrelated warnings.
    for w in &parsed.model.parse_warnings {
        diags.push(parse_warning_to_diagnostic(w));
    }

    // 2b. Model / estimation-option compatibility (data-independent): catches
    //    method/model combinations that `fit()` rejects before fitting, so a
    //    clean check and a fit agree. Uses the parsed `[fit_options]`, mirroring
    //    what the CLI fit path (`run_model_with_data`) passes to `fit()`.
    diags.extend(check_model_options(&parsed.model, &parsed.fit_options));
    // The `[mixture]` refusals of `fit()`, which read the starting parameters as well as
    // the options; here the parsed ones (#1788).
    diags.extend(check_mixture_options(
        &parsed.model,
        &parsed.fit_options,
        &parsed.model.default_params,
    ));

    // 2b-bis. Free variances whose initial value lands on the optimizer's lower
    //    rail (#1229). Data-independent, so `ferx check model.ferx` reports it
    //    without `--data`. The fit path evaluates the same predicate on its
    //    *actual* `init_params`; here the parsed inits are all there is, which
    //    is exactly what the model file declares.
    diags.extend(check_variance_init_rails(&parsed.model.default_params, &parsed.fit_options));

    // 2b-ter. Initial estimates strictly outside their own packed box (#1251).
    //    Same inputs, same data-independence: `ferx check model.ferx` reports a
    //    θ outside its declared range without a dataset, exactly as `fit()`
    //    refuses it.
    diags.extend(check_packed_start_in_box(&parsed.model.default_params, &parsed.fit_options));

    // 2b-quater. A `prior(...)` that cannot be applied (#254). Same inputs and
    //    the same data-independence as the two above: a prior resolves against
    //    the packed parameter layout, never against the dataset, so `ferx check
    //    model.ferx` must refuse an unresolvable prior — or a method / covariance
    //    combination that would drop it — exactly as `fit()` does. Without this
    //    a model whose prior names a FIXed or unknown parameter reports clean and
    //    then fails at fit time.
    diags.extend(check_parameter_priors(
        &parsed.model,
        &parsed.model.default_params,
        &parsed.fit_options,
    ));

    // 2c. Experimental-feature notices (data-independent): these depend only on
    //    the model, so they surface from `ferx check model.ferx` even without a
    //    `--data` file.
    diags.extend(check_experimental_features(&parsed.model));
    // Which engine will run the `[odes]` RHS (#2681): the same note `fit()` reports, so a
    // user finds an interpreted RHS before a long run.
    diags.extend(check_ode_rhs_route(&parsed.model));
    // A `[covariate_nn]` with no `init` (#1561): a property of the model's own starting
    // values, so it needs no `--data` either.
    #[cfg(feature = "nn")]
    diags.extend(check_nn_bare_output_start(&parsed.model, &parsed.model.default_params.theta));

    // 2c'. A TIME-dependent disposition on a drug-driven CTMM generator (#1918): a
    //    function of the model alone, so it needs no `--data`; `fit()` refuses it too.
    #[cfg(feature = "markov")]
    diags.extend(check_ctmm_time_dependent_pk_diags(&parsed.model));

    // 2d. Undeclared random effects, *without* a dataset. With data present this
    //    is an `E_ETA_NOT_DECLARED` error from `check_covariates` below (we know
    //    the column is absent); without one we cannot know whether the data
    //    happens to carry an `ETA_CL` column, so it can only be a warning — but
    //    it must still be said. Before #989 a model that dropped its whole
    //    `omega` block was rejected at parse time; now it parses, and a bare
    //    `ferx check model.ferx` would otherwise report "no errors" for a model
    //    whose etas silently became covariate lookups.
    if data_path.is_none() {
        let undeclared = undeclared_random_effect_names(&parsed.model);
        if !undeclared.is_empty() {
            diags.push(
                Diagnostic::warning(
                    "W_ETA_NOT_DECLARED",
                    undeclared_random_effect_message(&undeclared),
                )
                .with_block("parameters")
                .with_suggestion(format!(
                    "re-run with --data to confirm whether the data carries the `{}` column",
                    undeclared[0]
                )),
            );
        }
    }

    // 2e. `[covariate_model]` relations that need data-derived statistics
    //     (#1111), *without* a dataset. With data present this is an
    //     `E_COVSTAT_UNRESOLVED` error from `check_covariate_model_bound` —
    //     the binding should have happened and did not. Without one, the model
    //     is perfectly fine and simply not buildable yet, so it can only be a
    //     warning. It must still be said: the desugared echo below is
    //     suppressed in this state, and a silent "no errors" on a model whose
    //     covariate effects are all still pending reads as "there are none".
    if data_path.is_none() {
        if let Some(spec) = parsed.model.covariate_model.as_ref() {
            let pending: Vec<String> = spec
                .unresolved()
                .iter()
                .map(|r| format!("`{} ~ {}`", r.parameter, r.covariate))
                .collect();
            if !pending.is_empty() {
                diags.push(
                    Diagnostic::warning(
                        "W_COVSTAT_UNBOUND",
                        format!(
                            "[covariate_model]: {} still need data-derived statistics, so the \
                             expression they build cannot be shown or fitted yet",
                            pending.join(", ")
                        ),
                    )
                    .with_block("covariate_model")
                    .with_suggestion(
                        "re-run with --data to resolve them, or state the centring constants \
                         as literals and the θ explicitly (`=> NAME(init, lower, upper)`)"
                            .to_string(),
                    ),
                );
            }
        }
    }

    // 3. Data-dependent checks (only when a dataset is supplied). Read through
    //    the same covariate-aware chokepoint the fit uses, *and* through the same
    //    `[data_selection]` filter, so `ferx check` and the CLI fit apply identical
    //    covariate validation (declared columns present + numeric) to identical
    //    records. A covariate-validation failure surfaces as the matching
    //    diagnostic rather than a generic read error.
    //
    //    The filter is the model file's own clauses plus any the caller passed as
    //    `overrides` (#2165) — the same merged list a fit with those overrides
    //    reads with. Clauses a caller merges in some other way are invisible here
    //    and a check cannot speak for them (#1465).
    if let Some(path) = data_path {
        let iov_col = parsed.fit_options.iov_column.as_deref();
        let read = check_selection_filter(&parsed.fit_options).and_then(|sel_filter| {
            read_population_for(
                &parsed.model,
                &parsed.covariate_decls,
                path,
                None,
                iov_col,
                sel_filter.as_ref(),
                &parsed.column_map,
            )
            .map_err(|e| covariate_read_diagnostic(&e, path))
        });
        match read {
            Ok((mut population, _table)) => {
                // Surface datareader warnings (ADDL missing II, IOV OCC missing)
                // into the check report so `ferx check` sees the same findings as `fit()`.
                // Through the shared filter, or the two would disagree on exactly the
                // warnings `fit()` suppresses — which is the agreement this block exists
                // to keep.
                for w in reported_reader_warnings(&parsed.model, &parsed.fit_options, &population) {
                    diags.push(Diagnostic::warning(reader_warning_code(&w), w.clone()));
                }
                let binding = bind_for_check(&mut parsed, &model_text, &mut population);
                if let Err(d) = binding {
                    diags.push(d);
                } else {
                    // Minus the model-only `TIME`-freeze refusal (#1926): section 2c'
                    // above already reported them, with or without a dataset.
                    diags.extend(
                        check_model_data_rule(
                            &parsed.model,
                            &population,
                            &parsed.fit_options.iov_occasion,
                        )
                        .into_iter()
                        .filter(|d| d.code != "E_ENDPOINT_TIME_DEPENDENT_PK"),
                    );
                    // The AGQ grid under IOV, whose size depends on the occasion count
                    // (#1788).
                    diags.extend(check_agq_grid_iov(
                        &parsed.model,
                        &population,
                        &parsed.fit_options,
                    ));
                    let init_params = parsed.model.default_params.clone();
                    diags.extend(check_model_data_warnings_rule(
                        &parsed.model,
                        &population,
                        &init_params,
                        &parsed.fit_options.iov_occasion,
                    ));
                    // The fit-only half `fit()` adds after that bundle (#2459). No override
                    // to arm: parsing stamped the file's `bloq_method` onto the model (#1824),
                    // so `bloq_in_force` already answers with it — an arm here was measured
                    // inert (deleting it left `zero_dv_check_report` green on both methods).
                    let options = &parsed.fit_options;
                    diags.extend(check_smooth_likelihood(&parsed.model, &population, options));
                    diags.extend(check_zero_dv_magnitude_only(
                        &parsed.model,
                        &population,
                        &init_params,
                    ));
                    // A `[covariate_nn]` input the data saturate (#2549): `fit()` reports it
                    // from the same check, so a clean `ferx check --data` and a fit agree.
                    #[cfg(feature = "nn")]
                    diags.extend(check_nn_input_scale(&parsed.model, &population));
                    // One informational row per nested level (#2035); `fit()` does not
                    // record it.
                    diags.extend(check_level_summary(&parsed.model, &population));
                    // Surface the structural absorption-closed-form rejects (IOV / SS / CMT≠1 /
                    // infusion / reset) so a clean `ferx check` and a `fit()` agree on transit /
                    // IG models — previously only `fit()` reported these (#776 review, IG #790).
                    // Model-family-specific code so an IG model reads `E_IG_*` not `E_TRANSIT_*`.
                    diags.extend(check_absorption_closed_form_support_diags(
                        &parsed.model,
                        &population,
                    ));
                    // Twin-less flip-flop is a hard error, not a warning (#776): surface it the
                    // same way `fit()` does, so `ferx check` catches it up front.
                    diags.extend(check_absorption_flip_flop_no_twin_diags(
                        &parsed.model,
                        &population,
                        &init_params.theta,
                    ));
                }
            }
            Err(d) => {
                diags.push(d);
            }
        }
    }

    // 4. Attach block-level line numbers to any diagnostic that named a block.
    for d in &mut diags {
        if d.line.is_none() {
            if let Some(block) = &d.block {
                if let Some(&ln) = parsed.block_lines.get(block) {
                    d.line = Some(ln);
                }
            }
        }
    }

    let mut report = CheckReport::new(model_name, data, diags);
    // #1111: echo the expression the `[covariate_model]` block actually built.
    // A declarative covariate model is otherwise unauditable — nothing in the
    // file states the resolved centring constant, the missing-value guard, or
    // where in the product the factor landed.
    // Suppressed while any relation is still unresolved: those lines are the
    // block *without* the pending covariate effects, so printing them under
    // "as built from [covariate_model]" would state the opposite of the truth.
    // `W_COVSTAT_UNBOUND` (or `E_COVSTAT_UNRESOLVED`, with data) says so.
    if let Some(spec) = parsed.model.covariate_model.as_ref() {
        if spec.unresolved().is_empty() {
            report
                .desugared_individual_parameters
                .clone_from(&spec.desugared_individual_parameters);
        }
    }
    report
}

/// [`validate_model_file_with`] on a run spec (`.ferxsim`, #948): every refusal a run raises
/// before it simulates. The checks only a fit runs are the model file's own, reported by a
/// check of that file.
fn validate_run_spec(
    path: &str, data_path: Option<&str>, overrides: &[(String, String)],
) -> CheckReport {
    let stem = Path::new(path).file_stem().and_then(|s| s.to_str()).unwrap_or("run").to_string();
    let explicit = data_path.map(str::to_string);
    use crate::diagnostics::EngineError;
    let refused = |e: EngineError| {
        e.diagnostic().cloned().unwrap_or_else(|| Diagnostic::error("E_PARSE", e.to_string()))
    };
    if !overrides.is_empty() {
        let d = Diagnostic::error(
            "E_FIT_OPTION",
            "fit option overrides do not apply to a run spec, which runs no fit",
        );
        return CheckReport::new(stem, explicit, vec![d]);
    }
    let mut spec = match super::RunSpec::load(path) {
        Ok(spec) => spec,
        Err(e) => return CheckReport::new(stem, explicit, vec![refused(e)]),
    };

    let stated_data = spec.parsed.data_path.clone();
    let mut args = super::RunArguments::default();
    args.data = explicit.clone();
    let resolved = match spec.parsed.adaptive_dosing {
        Some(_) => spec.resolve_adaptive(&args),
        None => spec.resolve_static(&args),
    };
    let mut diags: Vec<Diagnostic> = Vec::new();
    let mut run_options = super::AdaptiveSimulateOptions::default();
    match resolved {
        Ok(run) => {
            run_options = super::run_spec::adaptive_options(&run.options);
            diags.extend(run.warnings.into_iter().map(|w| Diagnostic::warning("W_RUN_SPEC", w)))
        }
        Err(e) => diags.push(refused(e)),
    }
    super::run::set_model_name(&mut spec.parsed.model, &spec.model_path.to_string_lossy());
    let name = spec.parsed.model.name.clone();
    diags.extend(spec.parsed.model.parse_warnings.iter().map(|w| parse_warning_to_diagnostic(w)));

    let data = match resolve_data_path(stated_data.as_deref(), data_path) {
        Ok((data, warning)) => {
            diags.extend(warning.map(|w| Diagnostic::warning("W_DATA_PATH_OVERRIDE", w)));
            Some(data)
        }
        Err(_) => None,
    };
    let population = data.as_deref().and_then(|data| {
        let parsed = &mut spec.parsed;
        let read = check_selection_filter(&parsed.fit_options).and_then(|filter| {
            super::run::read_population_for_simulation(
                &parsed.model,
                &parsed.covariate_decls,
                data,
                None,
                parsed.fit_options.iov_column.as_deref(),
                filter.as_ref(),
                &parsed.column_map,
            )
            .map_err(|e| covariate_read_diagnostic(&e, data))
        });
        let bound = read.and_then(|(mut population, _)| {
            for w in reported_reader_warnings(&parsed.model, &parsed.fit_options, &population) {
                // The policy gives the doses (#1645), as `non_fit_diagnostics` has it.
                if parsed.adaptive_dosing.is_none() || !w.starts_with("W_NO_DOSES") {
                    diags.push(Diagnostic::warning(reader_warning_code(&w), w.clone()));
                }
            }
            bind_for_check(parsed, &spec.text, &mut population)?;
            Ok(population)
        });
        bound.map_err(|d| diags.push(d)).ok()
    });

    let model = &spec.parsed.model;
    if let Some(policy) = &spec.parsed.adaptive_dosing {
        let checked = match &population {
            // The run itself with no replicate: it raises every refusal it has before the
            // first subject, and simulates nothing.
            Some(population) => super::simulate_adaptive_from_spec(
                model,
                population,
                &model.default_params,
                0,
                policy,
                &run_options,
            )
            .map(drop),
            None => crate::sim::adaptive_control::compile_adaptive(model, policy)
                .map(drop)
                .map_err(EngineError::from_diagnostic),
        };
        diags.extend(checked.err().map(refused));
    } else if let Some(population) = &population {
        diags.extend(check_simulation_data(model, population));
    }

    // A block with design keys can run as that design. On a dataset the same file can also run
    // there, so what stops the design is then a warning. Last: it binds the model to the design.
    if data_path.is_none()
        && spec.parsed.adaptive_dosing.is_none()
        && !spec.design_keys().is_empty()
    {
        let checked = super::run::check_simulation_design(&mut spec.parsed, &spec.text);
        diags.extend(checked.err().map(refused).map(|d| match &data {
            None => d,
            Some(_) => Diagnostic::warning(
                "W_RUN_SPEC",
                format!(
                    "[simulation]: the block's own design cannot be simulated \
                     (`run_model_simulate`): {}",
                    d.message
                ),
            ),
        }));
    }
    for d in &mut diags {
        if let (None, Some(block)) = (d.line, &d.block) {
            d.line = spec.parsed.block_lines.get(block).copied();
        }
        // The report is on the spec: a line of the other file says so.
        if d.line.is_some() && d.block.as_ref().is_some_and(|block| !spec.spec_has(block)) {
            super::run_spec::name_model_file(&spec.model_path, d);
        }
    }
    CheckReport::new(name, data, diags)
}

/// Apply `overrides` onto `parsed.fit_options` in order, with the parser's own
/// [`apply_fit_option`](crate::parser::model_parser::apply_fit_option) (`method`
/// through `apply_method_option`, as a `[fit_options]` line). Returns one
/// `E_FIT_OPTION` error per pair that could not be applied; on any error
/// `parsed.fit_options` is left partially updated, which the caller does not read
/// further.
///
/// Only the options are updated, not the copies the parser stamped on the model
/// (`bloq_method`, the ODE solver settings): no check reads those — every M3 gate
/// a check reaches sits behind `check_model_options`, which arms
/// `options.bloq_method` itself — and `fit()` resolves both from its options too.
fn apply_fit_option_overrides(
    parsed: &mut crate::types::ParsedModel, overrides: &[(String, String)],
) -> Vec<Diagnostic> {
    let mut errors = Vec::new();
    for (key, value) in overrides {
        let key = key.trim();
        // `method` is parsed beside `apply_fit_option` rather than by it, so it is
        // routed to the same helper `[fit_options]` uses.
        let applied = if key == "method" {
            crate::parser::model_parser::apply_method_option(&mut parsed.fit_options, value)
                .map(|()| true)
        } else {
            crate::parser::model_parser::apply_fit_option(&mut parsed.fit_options, key, value)
        };
        match applied {
            Ok(true) => {}
            Ok(false) => errors.push(
                Diagnostic::error(
                    "E_FIT_OPTION",
                    format!("fit option override `{key}` is not a known fit option"),
                )
                .with_suggestion(
                    "use a `[fit_options]` or `[data_selection]` key; see the fit options \
                     reference"
                        .to_string(),
                ),
            ),
            Err(e) => errors.push(Diagnostic::error(
                "E_FIT_OPTION",
                format!("fit option override `{key} = {value}`: {e}"),
            )),
        }
    }
    errors
}

/// The binding step of [`validate_model_file`]: bind `parsed` to `population`
/// from `model_text`, the text of the same read of the model file that was parsed
/// (#1752), so the file is never read a second time.
///
/// Each failure keeps its own code, since each points somewhere else (#1739):
/// a level block that cannot bind is a `[parameters]` error; a statistic that
/// cannot bind is a `[covariate_model]` one. The binders assign the code (#1773),
/// so `check` reports the diagnostic a caller of the binder gets.
pub(crate) fn bind_for_check(
    parsed: &mut crate::types::ParsedModel, model_text: &str, population: &mut Population,
) -> Result<(), Diagnostic> {
    crate::levels::bind_theta_levels_diag(parsed, model_text, population)?;
    crate::covariate_stats::bind_covariate_stats_diag(parsed, model_text, population)
}

/// `W_DOSE_CLOCK_NO_DOSE` (#3612): the `[odes]` RHS reads `TAFD` or `TAD` and some subject has
/// an observation in a dose history with no dose: a subject with no dose at all, or a restart
/// period (from a reset that restarts `TIME` to the next) with none, a washout. Both clocks have
/// no value there, so every engine reads them as `NaN` and the predictions there are `NaN`. A
/// warning, not a refusal: a model that reads the clock only in a branch the data never take
/// is fine (#1534), and a comparison on `NaN` answers one way rather than failing, so the
/// message claims nothing about the objective.
fn dose_clock_without_a_dose(model: &CompiledModel, population: &Population) -> Option<Diagnostic> {
    let prog = model.ode_spec.as_ref()?.rhs_program.as_ref()?;
    let clocks = match (prog.pk_reads_tafd(), prog.pk_reads_tad()) {
        (true, true) => "TAFD and TAD",
        (true, false) => "TAFD",
        (false, true) => "TAD",
        (false, false) => return None,
    };
    let (mut no_dose, mut washout) = (Vec::new(), Vec::new());
    for s in population.subjects.iter().filter(|s| s.observes_a_dose_free_period()) {
        if s.doses.is_empty() { &mut no_dose } else { &mut washout }.push(s.id.as_str());
    }
    let ids = |v: &[&str]| {
        let shown: Vec<&str> = v.iter().take(5).copied().collect();
        let more = if v.len() > 5 { format!(" and {} more", v.len() - 5) } else { String::new() };
        format!("{} ({}{more})", v.len(), shown.join(", "))
    };
    let mut cases = Vec::new();
    if !no_dose.is_empty() {
        cases.push(format!("subject(s) with no dose: {}", ids(&no_dose)));
    }
    if !washout.is_empty() {
        cases.push(format!(
            "subject(s) with an observation in a period that has no dose, before their first \
             dose or after a reset that restarts TIME (an EVID=3/4 row written before the \
             record above it) and before the next: {}",
            ids(&washout)
        ));
    }
    if cases.is_empty() {
        return None;
    }
    Some(Diagnostic::warning(
        "W_DOSE_CLOCK_NO_DOSE",
        format!(
            "W_DOSE_CLOCK_NO_DOSE: the [odes] right-hand side reads {clocks}, which counts from \
             the doses of the current dose history; a reset that restarts TIME starts a new one. \
             Where that history has no dose the clock has no value and reads NaN: arithmetic \
             on it there is NaN, and a comparison with it picks one side: {}.",
            cases.join("; ")
        ),
    ))
}

/// `W_OUTPUT_MIXNUM_IS_CLASS` (#2784): `[output] MIXNUM` on a `[mixture]` model whose
/// data also carry a `MIXNUM` column. The sdtab column is the class, so a user who listed
/// it expecting their covariate is told. A data column of that name is unreachable from
/// the model already (an expression reads the built-in). In the warning bundle
/// ([`check_model_data_warnings`]) so `fit()` reports it as `ferx check` does.
pub(crate) fn output_mixnum_is_class(
    model: &CompiledModel, population: &Population,
) -> Option<Diagnostic> {
    let col = model
        .output_columns
        .iter()
        .find(|c| super::output_columns::is_mixture_class_column(model, c))?;
    let data_col = population.covariate_names.iter().find(|c| c.eq_ignore_ascii_case(col))?;
    Some(Diagnostic::warning(
        "W_OUTPUT_MIXNUM_IS_CLASS",
        format!(
            "W_OUTPUT_MIXNUM_IS_CLASS: [output] column `{col}` on a [mixture] model is the \
             mixture class (the simulated class where the data were drawn under one, else \
             the fitted MIXEST), as NONMEM's `$TABLE MIXNUM` is; it is not the data column \
             `{data_col}`. Rename that column to write it to sdtab"
        ),
    ))
}

/// Validate `model.output_columns` against known quantities, emitting
/// `W_OUTPUT_DUPLICATE`, `E_OUTPUT_UNKNOWN_COLUMN` and `E_OUTPUT_AMBIGUOUS_COLUMN`
/// diagnostics. A covariate or individual-parameter name matches by
/// `column_read_resolves` (#3476), the rule the echo reads it by; a `[derived]`
/// name in any case.
pub fn validate_output_columns(model: &CompiledModel, population: &Population) -> Vec<Diagnostic> {
    let mut diags = Vec::new();
    let derived_names: Vec<&str> = model.derived_exprs.iter().map(|s| s.name.as_str()).collect();
    let cov_names = &population.covariate_names;
    let indiv_names: Vec<&String> = model
        .indiv_param_names
        .iter()
        .filter(|p| !crate::parser::model_parser::is_synthetic_readout_param(p))
        .collect();

    for col in &model.output_columns {
        // Already in mandatory minimum, or an ETA (reported via ebe_etas, not sdtab)?
        let is_eta = model.eta_names.iter().any(|e| e.eq_ignore_ascii_case(col));
        if OUTPUT_MANDATORY.iter().any(|m| m.eq_ignore_ascii_case(col)) || is_eta {
            let msg = if col.eq_ignore_ascii_case(crate::io::output::ROW_COLUMN) {
                // Before #3591 `[output] ROW` echoed a data column of that name, which a
                // dataset often carries from its master file. Say what replaced it.
                format!(
                    "[output] column `{col}` is reserved for the record's data-file row \
                     (#3591), which sdtab writes when the data come from a file; a data \
                     column named `{col}` is not echoed. To keep it, rename it in `[data]` \
                     (e.g. `SRCROW = {col}`) and list the new name; the declaration is ignored"
                )
            } else if is_eta {
                // sdtab is per-observation only; per-subject EBEs live in
                // `ebe_etas` on the R side, so an ETA can't be an sdtab column.
                format!(
                    "[output] column `{col}` is an ETA estimate, reported via `ebe_etas` \
                     rather than as an sdtab column; the declaration is ignored"
                )
            } else {
                format!(
                    "[output] column `{col}` is already written to sdtab automatically; \
                     the declaration is ignored"
                )
            };
            diags.push(Diagnostic::warning("W_OUTPUT_DUPLICATE", msg));
            continue;
        }
        // `MIXNUM` on a `[mixture]` model is the class (#2784), whatever the data carry;
        // a data column of that name is reported by `output_mixnum_is_class`, from the
        // warning bundle `fit()` reports, not from this list `fit()` reads error-first.
        if super::output_columns::is_mixture_class_column(model, col) {
            continue;
        }
        // A `[derived]` column of that name (any case) is written in place of the echo.
        if derived_names.iter().any(|d| d.eq_ignore_ascii_case(col)) {
            continue;
        }
        // An echo of a covariate or individual parameter, matched as `[derived]` reads
        // are (#3476). Synthetic readout parameters (`__ferx_ro_*`, #486) are internal —
        // not user-requestable.
        let resolves = |n: &&String| crate::columns::column_read_resolves(n, col);
        let known = cov_names.iter().any(|c| resolves(&c)) || indiv_names.iter().any(resolves);
        if known {
            diags.extend(output_ambiguous_column(population, &indiv_names, col));
            continue;
        }
        if let Some(d) = output_wrong_case_column(cov_names, &indiv_names, col) {
            diags.push(d);
            continue;
        }
        let mut candidates: Vec<&str> = cov_names.iter().map(|s| s.as_str()).collect();
        candidates.extend(indiv_names.iter().map(|s| s.as_str()));
        candidates.extend(derived_names.iter().copied());
        candidates.extend(OUTPUT_MANDATORY.iter().copied());
        if model.mixture.is_some() {
            candidates.push(super::output_columns::MIXNUM_COLUMN);
        }
        diags.push(Diagnostic::error(
            "E_OUTPUT_UNKNOWN_COLUMN",
            format!(
                "[output] column `{col}` is not recognised as a covariate, individual \
                 parameter, or derived expression. Known: {}",
                candidates.join(", ")
            ),
        ));
    }
    diags
}

/// `E_OUTPUT_AMBIGUOUS_COLUMN` (#3476) for the echo `col` where two or more names of
/// one source resolve it and none is spelt as written: the echo would read `NaN`
/// there. The data are checked per subject map, as the echo reads one map per row
/// (`Wt` on one subject and `wT` on another are each unique), one diagnostic per
/// distinct set of names; then the individual parameters, but only when no map was
/// ambiguous and some map has no match: the echo falls through to them only there.
fn output_ambiguous_column(
    population: &Population, indiv_names: &[&String], col: &str,
) -> Vec<Diagnostic> {
    use crate::columns::{ambiguous_column_message, column_match, ColumnMatch};
    let mut sets: Vec<(Vec<&str>, &str)> = Vec::new();
    // The echo reads an individual parameter only on a map that has no match.
    let mut indiv_reached = false;
    for (map, id) in population.subjects.iter().flat_map(|s| {
        std::iter::once(&s.covariates).chain(s.record_maps()).map(move |m| (m, s.id.as_str()))
    }) {
        match column_match(map.keys().map(|k| (k.as_str(), ())), col) {
            ColumnMatch::Ambiguous(names) => {
                if !sets.iter().any(|(n, _)| *n == names) {
                    sets.push((names, id));
                }
            }
            ColumnMatch::None => indiv_reached = true,
            ColumnMatch::One(()) => {}
        }
    }
    let ambiguous = |head: String, noun: &str, names: &[&str]| {
        Diagnostic::error(
            "E_OUTPUT_AMBIGUOUS_COLUMN",
            format!("{}.", ambiguous_column_message(&head, noun, names)),
        )
        .with_block("output")
        .with_suggestion(format!("write one of {} as it is spelt", crate::levels::and_list(names)))
    };
    if !sets.is_empty() {
        return sets
            .into_iter()
            .map(|(names, id)| {
                ambiguous(
                    format!("[output] column `{col}` at subject `{id}`"),
                    "data columns",
                    &names,
                )
            })
            .collect();
    }
    if !indiv_reached {
        return Vec::new();
    }
    match column_match(indiv_names.iter().map(|n| (n.as_str(), ())), col) {
        ColumnMatch::Ambiguous(names) => {
            vec![ambiguous(format!("[output] column `{col}`"), "individual parameters", &names)]
        }
        _ => Vec::new(),
    }
}

/// `E_OUTPUT_UNKNOWN_COLUMN` for an `[output]` name that matches covariates or
/// individual parameters only in case (#3476), naming each; `None` when none does.
fn output_wrong_case_column(
    cov_names: &[String], indiv_names: &[&String], col: &str,
) -> Option<Diagnostic> {
    let same = |n: &&str| n.eq_ignore_ascii_case(col);
    let covs: Vec<&str> = cov_names.iter().map(String::as_str).filter(same).collect();
    let params: Vec<&str> = indiv_names.iter().map(|s| s.as_str()).filter(same).collect();
    let phrase = |one: &str, many: &str, names: &[&str]| match names.len() {
        0 => None,
        1 => Some(format!("{one} {}", crate::levels::and_list(names))),
        _ => Some(format!("{many} {}", crate::levels::and_list(names))),
    };
    let what: Vec<String> = [
        phrase("data column", "data columns", &covs),
        phrase("individual parameter", "individual parameters", &params),
    ]
    .into_iter()
    .flatten()
    .collect();
    if what.is_empty() {
        return None;
    }
    let remedy = match (covs.len() + params.len(), covs.first().or(params.first())) {
        (1, Some(name)) => format!("write `{name}`"),
        _ => "write one of them as it is spelt".to_string(),
    };
    Some(
        Diagnostic::error(
            "E_OUTPUT_UNKNOWN_COLUMN",
            format!(
                "[output] column `{col}` matches the {} only in case: a name reads a column \
                 as written, in all upper case or in all lower case. {}{}.",
                what.join(" and the "),
                remedy[..1].to_uppercase(),
                &remedy[1..]
            ),
        )
        .with_block("output")
        .with_suggestion(remedy),
    )
}
