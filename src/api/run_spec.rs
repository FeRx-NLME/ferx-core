//! The run-spec file (`.ferxsim`, #948): what to simulate, apart from the model.
//!
//! A run spec names its model in `[model] path = …` and holds the blocks that describe a run:
//! `[data]`, `[data_selection]`, `[simulation]` and `[adaptive_dosing]`. Its blocks are read
//! by the model parser itself, on the model's text followed by the spec's, so a model and a
//! spec give the run one file holding both would give.

use std::path::{Path, PathBuf};

use super::{AdaptiveInputs, AdaptiveSimulateOptions, AdaptiveSimulationResult};
use super::{VerificationCheck, VerificationRow};
use crate::diagnostics::{Diagnostic, EngineError};
use crate::edit::ModelText;
use crate::io::hash::sha256_bytes;
use crate::io::model_source::{ModelSource, ModelSourceError};
use crate::parser::model_parser::{
    apply_fit_option, block_header, known_block_names, parse_data_block, parse_fit_options,
    parse_full_model_source, parse_priors_block, resolve_against, strip_line_comment,
    RUN_SPEC_MODEL_BLOCK,
};
use crate::sim::adaptive::{
    AdaptiveDosingSpec, AdaptiveReference, DecisionCovariates, DoseKnowledge,
};
use crate::types::{
    CompiledModel, FitOptions, ModelParameters, ParsedModel, Population, RunOptions,
};
#[allow(unused_imports)]
use ferx_model::internal::*;

/// The blocks of a run spec besides `[model]`.
const RUN_BLOCKS: [&str; 4] = ["data", "data_selection", "simulation", "adaptive_dosing"];

/// The blocks that describe one dataset. A model file states them for the data it was fitted
/// to, so they do not follow the model to another dataset. Neither does a selection rule in
/// its `[fit_options]` ([`is_selection_rule`]), which belongs with `[data_selection]`.
const DATASET_BLOCKS: [&str; 2] = ["data", "data_selection"];

/// The `[simulation]` keys that set the ODE solver.
const SOLVER_KEYS: [&str; 3] = ["ode_method", "ode_reltol", "ode_abstol"];

/// A run as a file describes it: a `.ferxsim` run spec with the model it names, or a model
/// file that holds the run's blocks itself. [`resolve_adaptive`](Self::resolve_adaptive) and
/// [`resolve_static`](Self::resolve_static) turn it into a run.
#[non_exhaustive]
pub struct RunSpec {
    /// The file [`load`](Self::load) was given.
    pub path: PathBuf,
    /// The model file; `path` itself when that holds the run's blocks.
    pub model_path: PathBuf,
    /// The model file's own text, for a result that stores it.
    pub model_text: String,
    /// The SHA-256 of the model file's bytes.
    pub model_hash: String,
    /// The model and the run's blocks as one parse. `data_path` is relative to the file that
    /// states it, and a `block_lines` entry is a line of the file that holds the block.
    pub parsed: ParsedModel,
    /// The text `parsed` is the parse of: the model's, then the spec's. Hand this one to
    /// [`bind_theta_levels`](crate::bind_theta_levels) and `bind_covariate_stats`.
    pub text: String,
    /// The run-spec file's own text and hash; `None` when a model file was loaded.
    spec: Option<(String, String)>,
    /// The dataset the files name.
    stated_data: Option<String>,
    /// The model's dataset blocks that `parsed` was read without.
    without: &'static [&'static str],
    /// The rules of the model's dataset blocks the run does not use, for its warnings.
    left_out: Vec<String>,
}

/// What a caller passes beside a run spec. A value given here wins over the spec's and is a
/// row of the verification table.
#[derive(Debug, Clone, Default)]
#[non_exhaustive]
pub struct RunArguments {
    /// The run options named by the caller.
    pub options: RunOptions,
    /// The dataset.
    pub data: Option<String>,
    /// The reference arm. It is part of the policy, so it is refused
    /// (`E_ADAPTIVE_OPTIONS`) when the `[adaptive_dosing]` block has one.
    pub reference: Option<AdaptiveReference>,
}

/// A run spec with its arguments and defaults filled in: everything that steers the run.
#[derive(Debug, Clone)]
#[non_exhaustive]
pub struct ResolvedRun {
    /// Every option, stated.
    pub options: RunOptions,
    /// The dataset, when an argument or a `[data]` block names one.
    pub data: Option<String>,
    /// The reference arm, if the run has one.
    pub reference: Option<AdaptiveReference>,
    /// What the run's result keeps of it.
    pub record: RunRecord,
    /// Notes for the run's warnings: a solver setting that wins over the model's, a
    /// `[simulation]` key a run on a dataset does not read, a run that cannot be written out.
    pub warnings: Vec<String>,
    /// The solver settings the file or an argument states. `options` holds the model's for the
    /// others, which stay the model's: a default the engine scales to the data is not pinned.
    stated_solver: RunOptions,
}

/// The files a run was described by, its verification table and its resolved text.
#[derive(Debug, Clone, PartialEq)]
#[non_exhaustive]
pub struct RunRecord {
    /// The run-spec file; `None` when a model file held the run's blocks.
    pub spec_path: Option<String>,
    /// Its SHA-256.
    pub spec_hash: Option<String>,
    /// The model file.
    pub model_path: String,
    /// Its SHA-256.
    pub model_hash: String,
    /// The verification table.
    pub verification: Vec<VerificationRow>,
    /// The file with every argument and default written in and its paths absolute: running it
    /// without arguments repeats the run bit for bit. It is a run spec when it has a
    /// `[model]` block and a model file otherwise. `None` when no file can state the run: one
    /// at supplied η, under parameter uncertainty or at other parameters than the model's, or
    /// with a value the block syntax cannot hold.
    pub resolved_text: Option<String>,
}

/// Whether `path` is named as a run spec.
pub(crate) fn is_run_spec_path(path: &Path) -> bool {
    path.extension().is_some_and(|e| e.eq_ignore_ascii_case("ferxsim"))
}

/// The absolute form of `path`, without touching the file system beyond the working directory.
fn absolute(path: &str) -> String {
    std::path::absolute(path).map_or_else(|_| path.to_string(), |p| p.to_string_lossy().into())
}

/// `[block]` headers of `text`: name, instance and 1-based line.
fn headers(text: &str) -> Vec<(String, Option<String>, usize)> {
    text.lines()
        .enumerate()
        .filter_map(|(i, l)| {
            block_header(strip_line_comment(l).trim()).map(|(name, inst)| (name, inst, i + 1))
        })
        .collect()
}

/// The lines of `[block]` in `text`, as the model parser reads them.
fn block_lines(text: &str, block: &str) -> Vec<String> {
    let mut inside = false;
    let mut lines = Vec::new();
    for line in text.lines() {
        let code = strip_line_comment(line).trim();
        if let Some((name, _)) = block_header(code) {
            inside = name == block;
        } else if inside && !code.is_empty() && code != "end" {
            lines.push(code.to_string());
        }
    }
    lines
}

/// Whether a `[fit_options]` line selects records: that block takes the keys of
/// `[data_selection]` too. What the parser makes of the line decides.
fn is_selection_rule(line: &str) -> bool {
    parse_fit_options(&[line.to_string()]).is_ok_and(|o| {
        !(o.ignore_exprs.is_empty() && o.accept_exprs.is_empty() && o.ignore_subjects.is_empty())
    })
}

/// The refusal `message` of a text whose first `before` lines are another file's, with the
/// line it names counted in its own file.
fn own_line_number(message: &str, before: usize) -> String {
    let number = |rest: &str| rest.split(')').next()?.parse::<usize>().ok();
    let Some((head, rest)) = message.split_once("(line ") else { return message.to_string() };
    match number(rest).filter(|n| *n > before) {
        Some(n) => format!("{head}(line {}{}", n - before, &rest[n.to_string().len()..]),
        None => message.to_string(),
    }
}

/// Say in the message of `d` that its line is one of the model file.
pub(super) fn name_model_file(path: &Path, d: &mut Diagnostic) {
    d.message = format!("in the model file {}: {}", path.display(), d.message);
}

/// A refusal of the spec file at `line`: the diagnostic carries the block and line, the
/// message also names the file.
fn refuse(path: &Path, line: Option<usize>, mut d: Diagnostic) -> EngineError {
    d.line = line;
    let at = line.map(|l| format!(":{l}")).unwrap_or_default();
    let text = format!("{}{at}: {}", path.display(), d.message);
    EngineError::from_diagnostic_keeping_text(d, text)
}

/// Read the spec's own structure: every block one of a run spec's, once, with nothing before
/// the first. Returns the `[model] path` with its line, and the text with the `[model]`
/// block blanked, so its line numbers stay the file's.
fn read_structure(path: &Path, text: &str) -> Result<(String, usize, String), EngineError> {
    let refuse_at = |line: usize, block: Option<&str>, message: String| {
        refuse(path, Some(line), crate::entry_refusals::run_spec_diag(block, message))
    };
    let mut seen: Vec<(String, usize)> = Vec::new();
    for (name, instance, line) in headers(text) {
        let is_run_block = name == RUN_SPEC_MODEL_BLOCK || RUN_BLOCKS.contains(&name.as_str());
        if !is_run_block {
            let message = if name == "fit_options" {
                "a run spec cannot hold `[fit_options]`: they belong to the model file. The ODE \
                 solver settings of a run are the `[simulation]` keys `ode_method`, \
                 `ode_reltol` and `ode_abstol`"
                    .to_string()
            } else if known_block_names().contains(&name.as_str()) {
                format!("`[{name}]` belongs to the model file, not to a run spec")
            } else {
                format!(
                    "unknown block `[{name}]`: a run spec holds `[model]`, `[data]`, \
                     `[data_selection]`, `[simulation]` and `[adaptive_dosing]`"
                )
            };
            return Err(refuse_at(line, Some(&name), message));
        }
        if let Some(instance) = instance {
            let message =
                format!("`[{name} {instance}]` does not take an instance name: write `[{name}]`");
            return Err(refuse_at(line, Some(&name), message));
        }
        if let Some((_, first)) = seen.iter().find(|(n, _)| *n == name) {
            let message = format!("`[{name}]` is already on line {first}: write it once");
            return Err(refuse_at(line, Some(&name), message));
        }
        seen.push((name, line));
    }

    let mut model: Option<(String, usize)> = None;
    let mut block: Option<String> = None;
    let mut rest = String::with_capacity(text.len());
    for (i, line) in text.lines().enumerate() {
        let code = strip_line_comment(line).trim();
        let header = block_header(code).map(|(name, _)| name);
        let is_header = header.is_some();
        block = header.or(block);
        let in_model = block.as_deref() == Some(RUN_SPEC_MODEL_BLOCK);
        if !in_model {
            rest.push_str(line);
        }
        rest.push('\n');
        if is_header || code.is_empty() {
            continue;
        }
        if block.is_none() {
            return Err(refuse_at(i + 1, None, format!("`{code}` is outside any block")));
        }
        if !in_model {
            continue;
        }
        let refuse_model = |message| Err(refuse_at(i + 1, Some(RUN_SPEC_MODEL_BLOCK), message));
        match code.split_once('=').map(|(k, v)| (k.trim(), v.trim())) {
            Some(("path", value)) => {
                let value = value.trim_matches(|c| c == '"' || c == '\'');
                if value.is_empty() || model.is_some() {
                    return refuse_model("`[model]` takes one `path = <model>.ferx`".to_string());
                }
                model = Some((value.to_string(), i + 1));
            }
            Some((key, _)) => {
                return refuse_model(format!("unknown `[model]` key `{key}`: it takes `path`"))
            }
            None => return refuse_model(format!("`{code}` is not a `key = value` line")),
        }
    }
    let Some((model, line)) = model else {
        let line = seen.iter().find(|(n, _)| n == RUN_SPEC_MODEL_BLOCK).map(|(_, l)| *l);
        let message = "a run spec names its model: add `[model]` with `path = <model>.ferx`";
        return Err(refuse(
            path,
            line,
            crate::entry_refusals::run_spec_diag(Some(RUN_SPEC_MODEL_BLOCK), message),
        ));
    };
    Ok((model, line, rest))
}

/// The block and line of the spec a parse error of its text is about: the first `[block]` the
/// message names, and in it the line the message quotes, else the one whose key it names,
/// else the header.
fn locate_in_spec(spec: &str, message: &str) -> (Option<String>, Option<usize>) {
    let Some((_, name, header)) = headers(spec)
        .into_iter()
        .filter_map(|(name, _, line)| Some((message.find(&format!("[{name}]"))?, name, line)))
        .min()
    else {
        return (None, None);
    };
    let words: Vec<&str> =
        message.split(|c: char| !(c.is_ascii_alphanumeric() || c == '_')).collect();
    let body: Vec<(usize, &str)> = spec
        .lines()
        .enumerate()
        .skip(header)
        .map(|(i, l)| (i + 1, strip_line_comment(l).trim()))
        .take_while(|(_, code)| block_header(code).is_none())
        .filter(|(_, code)| !code.is_empty())
        .collect();
    let line = body
        .iter()
        .find(|(_, code)| message.contains(code))
        // The key mentioned first: a later word can be a key by chance, such as `at`.
        .or_else(|| {
            let mention = |code: &str| {
                let (key, _) = code.split_once('=')?;
                words.iter().position(|word| *word == key.trim())
            };
            body.iter()
                .filter_map(|line| Some((mention(line.1)?, line)))
                .min_by_key(|(at, _)| *at)
                .map(|(_, line)| line)
        })
        .map_or(header, |(line, _)| *line);
    (Some(name), Some(line))
}

impl RunSpec {
    /// Read a run spec and its model, or a model file that holds the run's blocks itself. A
    /// file is a run spec when it is named `.ferxsim` or has a `[model]` block.
    ///
    /// # Errors
    ///
    /// `E_RUN_SPEC` for a spec that does not describe a run: no `[model]`, a `[simulation]` or
    /// `[adaptive_dosing]` block that is also in the model file, `[fit_options]` or another block of the model file, an unknown
    /// block or `[model]` key, a block written twice, a line outside any block. A file that
    /// cannot be read is `E_MODEL_READ`; one that does not parse has the parse's code. A
    /// refusal of the spec names the spec's path and line.
    pub fn load(path: impl AsRef<Path>) -> Result<Self, EngineError> {
        let path = path.as_ref();
        let model_refusal = crate::api::model_source_refusal;
        let bytes = std::fs::read(path).map_err(|e| {
            let shown = path.display();
            let what = if is_run_spec_path(path) { "run spec" } else { "model file" };
            model_refusal(ModelSourceError::Read(format!("cannot read the {what} {shown}: {e}.")))
        })?;
        let is_spec = is_run_spec_path(path)
            || std::str::from_utf8(&bytes)
                .is_ok_and(|t| headers(t).iter().any(|(n, ..)| n == RUN_SPEC_MODEL_BLOCK));
        if !is_spec {
            let source = ModelSource::from_bytes(path, bytes, None, "").map_err(model_refusal)?;
            return Ok(Self {
                stated_data: source.parsed.data_path.clone(),
                path: path.to_path_buf(),
                model_path: source.path,
                model_text: source.text.clone(),
                model_hash: source.hash,
                parsed: source.parsed,
                text: source.text,
                spec: None,
                without: &[],
                left_out: Vec::new(),
            });
        }

        let hash = sha256_bytes(&bytes);
        let spec_text = String::from_utf8(bytes).map_err(|e| {
            let message = format!("the run spec {} is not UTF-8: {e}", path.display());
            model_refusal(ModelSourceError::Read(message))
        })?;
        let (named, named_line, blocks) = read_structure(path, &spec_text)?;
        let dir = path.parent().filter(|d| !d.as_os_str().is_empty());
        let model_path = PathBuf::from(resolve_against(&named, dir));
        let model = ModelSource::load(&model_path, None, "").map_err(|e| match e {
            ModelSourceError::Read(m) => refuse(
                path,
                Some(named_line),
                Diagnostic::error("E_MODEL_READ", m).with_block(RUN_SPEC_MODEL_BLOCK),
            ),
            // The refusal's own text names the model file and the line; its diagnostic, which
            // `ferx check` prints beside the spec's name, does not name the file.
            e => {
                let e = model_refusal(e);
                match e.diagnostic().cloned() {
                    Some(mut d) => {
                        name_model_file(&model_path, &mut d);
                        EngineError::from_diagnostic_keeping_text(d, e.to_string())
                    }
                    None => e,
                }
            }
        })?;

        let spec_headers = headers(&blocks);
        for (name, _, line) in &spec_headers {
            if DATASET_BLOCKS.contains(&name.as_str()) {
                continue;
            }
            if let Some((_, _, in_model)) = headers(&model.text).iter().find(|(n, ..)| n == name) {
                let message = format!(
                    "`[{name}]` is also in the model file {} (line {in_model}): keep it in one \
                     of the two files",
                    model_path.display()
                );
                let d = crate::entry_refusals::run_spec_diag(Some(name), message);
                return Err(refuse(path, Some(*line), d));
            }
        }

        let mut run = Self {
            path: path.to_path_buf(),
            model_path,
            model_text: model.text,
            model_hash: model.hash,
            parsed: model.parsed,
            text: String::new(),
            spec: Some((spec_text, hash)),
            stated_data: None,
            without: &[],
            left_out: Vec::new(),
        };
        run.merge(run.replaced_blocks())?;
        run.stated_data = run.parsed.data_path.clone();
        Ok(run)
    }

    /// The model's dataset blocks the spec's own replace: its dataset brings its own
    /// selection, a selection alone replaces the model's.
    fn replaced_blocks(&self) -> &'static [&'static str] {
        match (self.spec_has("data"), self.spec_has("data_selection")) {
            (true, _) => &DATASET_BLOCKS,
            (false, true) => &DATASET_BLOCKS[1..],
            (false, false) => &[],
        }
    }

    /// Parse the model without its `leave_out` blocks, followed by the spec's blocks, as one
    /// text: the split run is the run of one file. The model parsed alone, so what fails here
    /// is the spec's.
    fn merge(&mut self, leave_out: &'static [&'static str]) -> Result<(), EngineError> {
        let Some((spec_text, _)) = &self.spec else { return Ok(()) };
        let path = self.path.as_path();
        let (_, _, blocks) = read_structure(path, spec_text)?;
        let spec_headers = headers(&blocks);
        let mut text = without_rules(&self.model_text, leave_out);
        let model_lines = text.lines().count();
        text.push_str(&blocks);
        let mut parsed = parse_full_model_source(&text, &self.model_path).map_err(|e| {
            let e = own_line_number(&e, model_lines);
            let (block, line) = locate_in_spec(&blocks, &e);
            let mut d = super::validation::parse_error_to_diagnostic(&e);
            d.block = block.or(d.block);
            refuse(path, line, d)
        })?;
        for (name, _, line) in &spec_headers {
            debug_assert_eq!(parsed.block_lines.get(name), Some(&(line + model_lines)));
            parsed.block_lines.insert(name.clone(), *line);
        }
        if spec_headers.iter().any(|(n, ..)| n == "data") {
            let (data, _) =
                parse_data_block(&block_lines(&blocks, "data")).map_err(EngineError::uncoded)?;
            let dir = path.parent().filter(|d| !d.as_os_str().is_empty());
            parsed.data_path = data.map(|d| resolve_against(&d, dir));
        }
        self.left_out = left_out_rules(&self.model_text, spec_text, leave_out);
        self.parsed = parsed;
        self.text = text;
        self.without = leave_out;
        Ok(())
    }

    /// The run as an adaptive simulation of its `[adaptive_dosing]` policy.
    ///
    /// Resolve before reading the data: when `args` give a run spec without a `[data]` block
    /// another dataset than the model's, [`parsed`](Self::parsed) and [`text`](Self::text)
    /// lose the model's `[data]` and `[data_selection]`, which describe the model's data.
    ///
    /// # Errors
    ///
    /// `E_RUN_SPEC` when neither file has an `[adaptive_dosing]` block, or for an argument the
    /// option does not accept; `E_ADAPTIVE_OPTIONS` for a reference arm given twice.
    pub fn resolve_adaptive(&mut self, args: &RunArguments) -> Result<ResolvedRun, EngineError> {
        let Some(policy) = self.parsed.adaptive_dosing.clone() else {
            return Err(self.missing_policy());
        };
        if policy.reference.is_some() && args.reference.is_some() {
            return Err(crate::entry_refusals::adaptive_options(
                "the [adaptive_dosing] block has a reference arm (`reference = fixed`); leave \
                 the `reference` and `arm_labels` arguments empty",
            ));
        }
        self.resolve(args, Some(&policy))
    }

    /// The run as a simulation of the dataset's own doses. As
    /// [`resolve_adaptive`](Self::resolve_adaptive), call it before reading the data.
    ///
    /// # Errors
    ///
    /// `E_RUN_SPEC` when the run has an `[adaptive_dosing]` policy, which a static simulation
    /// would leave out in silence, or for an argument only an adaptive run reads.
    pub fn resolve_static(&mut self, args: &RunArguments) -> Result<ResolvedRun, EngineError> {
        self.refuse_policy()?;
        let adaptive_only = RunOptions::ADAPTIVE_KEYS
            .into_iter()
            .find(|key| args.options.get(key).is_some())
            .or(args.reference.is_some().then_some("reference"));
        if let Some(key) = adaptive_only {
            let message = format!("the argument `{key}` steers an adaptive run only");
            let d = crate::entry_refusals::run_spec_diag(None, message);
            return Err(refuse(&self.path, None, d));
        }
        self.resolve(args, None)
    }

    /// `E_RUN_SPEC` when the run has a policy, which a static simulation would leave out.
    fn refuse_policy(&self) -> Result<(), EngineError> {
        if self.parsed.adaptive_dosing.is_none() {
            return Ok(());
        }
        let message = "the run has an `[adaptive_dosing]` policy: run it as an adaptive simulation";
        Err(refuse(&self.path, None, crate::entry_refusals::run_spec_diag(None, message)))
    }

    /// Notes on the blocks a run of the `[simulation]` design does not read. A policy is
    /// refused in a run spec, which has no other use for it, and a note for a model file.
    pub(super) fn unused_by_design(&self) -> Result<Vec<String>, EngineError> {
        if self.spec.is_some() {
            self.refuse_policy()?;
        }
        let mut notes = Vec::new();
        if self.parsed.adaptive_dosing.is_some() {
            notes.push(
                "[simulation]: the simulated design gets the block's own dose; the model file's \
                 `[adaptive_dosing]` policy is not applied"
                    .to_string(),
            );
        }
        for block in DATASET_BLOCKS.into_iter().filter(|block| self.spec_has(block)) {
            notes.push(format!(
                "[simulation]: the simulated design makes its own subjects; the run spec's \
                 `[{block}]` is not read"
            ));
        }
        Ok(notes)
    }

    fn missing_policy(&self) -> EngineError {
        let mut message = "an adaptive run needs an `[adaptive_dosing]` block, and ".to_string();
        message += &match &self.spec {
            Some(_) => format!(
                "neither the run spec nor its model file {} has one",
                self.model_path.display()
            ),
            None => "the model file has none".to_string(),
        };
        refuse(&self.path, None, crate::entry_refusals::run_spec_diag(None, message))
    }

    fn resolve(
        &mut self, args: &RunArguments, policy: Option<&AdaptiveDosingSpec>,
    ) -> Result<ResolvedRun, EngineError> {
        let stated = self.stated_data.clone();
        let new_data = args
            .data
            .as_ref()
            .filter(|d| !stated.as_ref().is_some_and(|s| super::run::paths_equivalent(s, d)));
        // From the files, not from what an earlier call left in `parsed`.
        let without = if new_data.is_some() { &DATASET_BLOCKS[..] } else { self.replaced_blocks() };
        if self.spec.is_some() && without != self.without {
            self.merge(without)?;
        }

        let shown = self.path.display().to_string();
        let model_shown = self.model_path.display().to_string();
        let mut verification = Vec::new();
        if let Some((_, hash)) = &self.spec {
            let check = VerificationCheck::SpecHash;
            verification.push(VerificationRow::recorded("spec", &shown, check, None, hash.clone()));
        }
        verification.push(VerificationRow::recorded(
            "model",
            &model_shown,
            VerificationCheck::ModelHash,
            None,
            self.model_hash.clone(),
        ));
        let mut overrides = |key: &str, from: Option<String>, to: String| {
            let check = VerificationCheck::Override(key.to_string());
            verification.push(VerificationRow::recorded("run", &shown, check, from, to));
        };

        let mut options =
            self.parsed.simulation.as_ref().map(|s| s.run.clone()).unwrap_or_default();
        for key in RunOptions::KEYS {
            let Some(value) = args.options.get(key) else { continue };
            let stated = options.get(key);
            options.set(key, &value).map_err(|e| {
                let message = format!("argument `{key}`: {e}");
                EngineError::from_diagnostic(crate::entry_refusals::run_spec_diag(None, message))
            })?;
            if stated.as_ref() != Some(&value) {
                overrides(key, stated, value);
            }
        }
        let mut warnings = solver_conflicts(&options, &self.parsed.fit_options);
        let mut stated_solver = RunOptions::default();
        stated_solver.ode_method = options.ode_method;
        stated_solver.ode_reltol = options.ode_reltol;
        stated_solver.ode_abstol = options.ode_abstol;

        let defaults = AdaptiveSimulateOptions::default();
        options.seed.get_or_insert(RunOptions::DEFAULT_SEED);
        options.n_sim.get_or_insert(1);
        if policy.is_some() {
            options.n_reps.get_or_insert(defaults.n_reps);
            options.verify.get_or_insert(defaults.verify);
            options.max_decisions.get_or_insert(defaults.max_decisions);
        }
        let fit_options = &self.parsed.fit_options;
        options.ode_method.get_or_insert(fit_options.ode_method);
        options.ode_reltol.get_or_insert(fit_options.ode_reltol);
        options.ode_abstol.get_or_insert(fit_options.ode_abstol);

        let data = args.data.clone().or_else(|| stated.clone());
        if let Some(new) = new_data {
            overrides("data", stated, new.clone());
        }
        if let Some(reference) = &args.reference {
            overrides("reference", None, "fixed".to_string());
            if let Some(labels) = &reference.arm_labels {
                overrides("arm_labels", None, arm_labels_text(labels));
            }
        }
        let reference = args.reference.clone().or_else(|| policy.and_then(|p| p.reference.clone()));

        let new_data = new_data.map(String::as_str);
        if data.is_some() || policy.is_some() {
            warnings.extend(self.unused_design_keys());
            warnings.extend(self.left_out.iter().cloned());
        }
        if data.is_none() && self.spec_has("data") && self.model_names_data()? {
            warnings.push(
                "the run spec's `[data]` has no `path`, and it replaces the model file's \
                 `[data]`: the run has no dataset"
                    .to_string(),
            );
        }
        // A value the block syntax cannot hold, such as a path with a `#`, does not stop the
        // run. Only the user of a run spec is told: another run never asked for the text.
        let resolved_text = self
            .resolved_text(&options, new_data, &reference, policy)
            .map_err(|e| warnings.extend(self.spec.is_some().then(|| e.to_string())))
            .ok();
        Ok(ResolvedRun {
            stated_solver,
            options,
            data,
            reference,
            record: RunRecord {
                spec_path: self.spec.is_some().then_some(shown),
                spec_hash: self.spec.as_ref().map(|(_, h)| h.clone()),
                model_path: model_shown,
                model_hash: self.model_hash.clone(),
                verification,
                resolved_text,
            },
            warnings,
        })
    }

    /// Whether the run was loaded from a run spec that holds `block`.
    pub(super) fn spec_has(&self, block: &str) -> bool {
        self.spec.as_ref().is_some_and(|(text, _)| headers(text).iter().any(|(n, ..)| n == block))
    }

    fn model_names_data(&self) -> Result<bool, EngineError> {
        let lines = block_lines(&self.model_text, "data");
        Ok(parse_data_block(&lines).map_err(EngineError::uncoded)?.0.is_some())
    }

    /// The `[simulation]` keys that describe a synthetic design.
    pub(super) fn design_keys(&self) -> Vec<String> {
        block_lines(&self.text, "simulation")
            .iter()
            .filter_map(|l| Some(l.split_once('=')?.0.trim()))
            .filter(|key| !RunOptions::KEYS.contains(key))
            .map(|key| format!("`{key}`"))
            .collect()
    }

    /// The design keys, which a run on a dataset does not read.
    fn unused_design_keys(&self) -> Option<String> {
        let unused = self.design_keys();
        (!unused.is_empty()).then(|| {
            format!(
                "[simulation]: a run on a dataset takes its subjects from there and does not read {}",
                unused.join(", ")
            )
        })
    }

    /// The file with everything written in (see [`RunRecord::resolved_text`]). It is the run
    /// spec, unless a block to write sits in the model file: then it is the model's text with
    /// the run's blocks.
    fn resolved_text(
        &self, options: &RunOptions, new_data: Option<&str>, reference: &Option<AdaptiveReference>,
        policy: Option<&AdaptiveDosingSpec>,
    ) -> Result<String, EngineError> {
        let model_headers = headers(&self.model_text);
        let in_model = |block: &str| model_headers.iter().any(|(n, ..)| n == block);
        let spec = self.spec.as_ref().map(|(text, _)| text).filter(|_| {
            !in_model("simulation") && !(policy.is_some() && in_model("adaptive_dosing"))
        });
        let mut out = edit(spec.unwrap_or(&self.text))?;
        let mut set = |block: &str, key: &str, value: &str| {
            out.set_option(block, key, value).map_err(|e| unwritable(&e))
        };
        // Reading a path drops its outer quotes and spaces.
        let absolute = |path: &str| {
            let path = absolute(path);
            let read = path.trim().trim_matches(|c| c == '"' || c == '\'').len();
            (read == path.len())
                .then_some(path)
                .ok_or_else(|| unwritable("a path ends in a quote or a space"))
        };
        match spec {
            Some(_) => {
                let model = absolute(&self.model_path.to_string_lossy())?;
                set(RUN_SPEC_MODEL_BLOCK, "path", &model)?;
            }
            None => {
                let priors = block_lines(&self.text, "priors");
                if !priors.is_empty() {
                    let from = parse_priors_block(&priors).map_err(EngineError::uncoded)?;
                    let from = resolve_against(&from, self.model_path.parent());
                    set("priors", "from_fit", &format!("\"{}\"", absolute(&from)?))?;
                }
            }
        }
        // A run spec on the model's own data leaves the dataset to the model file: a `[data]`
        // block in the spec would leave the model's selection out.
        let data = new_data.or(self.stated_data.as_deref());
        let keep_models = spec.is_some() && new_data.is_none() && !self.spec_has("data");
        if let Some(data) = data.filter(|_| !keep_models) {
            set("data", "path", &absolute(data)?)?;
        }
        for key in RunOptions::KEYS {
            if let Some(value) = options.get(key) {
                set("simulation", key, &value)?;
            }
        }
        if let Some(policy) = policy {
            let block = "adaptive_dosing";
            set(block, "with_assay_error", &policy.with_assay_error.to_string())?;
            set(block, "confirm", &policy.confirm.to_string())?;
            let knowledge = match policy.dose_knowledge {
                DoseKnowledge::Oracle => "oracle",
                _ => "known",
            };
            set(block, "dose_knowledge", knowledge)?;
            let covariates = match policy.decision_covariates {
                DecisionCovariates::Nocb => "nocb",
                _ => "locf",
            };
            set(block, "decision_covariates", covariates)?;
            if let Some(reference) = reference {
                set(block, "reference", "fixed")?;
                if let Some(labels) = &reference.arm_labels {
                    if labels.0.contains('"') || labels.1.contains('"') {
                        return Err(unwritable("an arm label holds a quote"));
                    }
                    set(block, "arm_labels", &arm_labels_text(labels))?;
                }
            }
        }
        Ok(out.render())
    }
}

/// `text` with the lines of the dataset `blocks` emptied, so the others keep their line
/// numbers. The selection rules of `[fit_options]` go with `[data_selection]`.
fn without_rules(text: &str, blocks: &[&str]) -> String {
    let mut block = String::new();
    let mut out = String::with_capacity(text.len() + 1);
    for line in text.lines() {
        let code = strip_line_comment(line).trim();
        if let Some((name, _)) = block_header(code) {
            block = name;
        }
        let rule =
            block == "fit_options" && blocks.contains(&"data_selection") && is_selection_rule(code);
        if !(rule || blocks.contains(&block.as_str())) {
            out.push_str(line);
        }
        out.push('\n');
    }
    out
}

/// One note per block of `blocks` with a rule the model file states and the run spec does not
/// repeat. The dataset's path is no rule: another one replaces it by design.
fn left_out_rules(model: &str, spec: &str, blocks: &[&str]) -> Vec<String> {
    let squeezed = |line: &str| line.split_whitespace().collect::<String>();
    let is_path = |line: &str| {
        line.split_once('=').is_some_and(|(key, _)| key.trim().eq_ignore_ascii_case("path"))
    };
    let mut notes = Vec::new();
    for block in blocks {
        let repeated: Vec<String> = block_lines(spec, block).iter().map(|l| squeezed(l)).collect();
        let mut note = |what: &str, lines: Vec<String>| {
            let rules: Vec<String> = lines
                .into_iter()
                .filter(|l| !repeated.contains(&squeezed(l)))
                .map(|l| format!("`{l}`"))
                .collect();
            if !rules.is_empty() {
                notes.push(format!(
                    "the run does not use {what}, which describes the model's own data: {}. To \
                     keep a line, repeat it in the run spec's `[{block}]`",
                    rules.join(", ")
                ));
            }
        };
        let mut lines = block_lines(model, block);
        lines.retain(|l| *block != "data" || !is_path(l));
        note(&format!("the model file's `[{block}]`"), lines);
        if *block == "data_selection" {
            let mut lines = block_lines(model, "fit_options");
            lines.retain(|l| is_selection_rule(l));
            note("the data selection in the model file's `[fit_options]`", lines);
        }
    }
    notes
}

/// Why the resolved run cannot be written as a file.
fn unwritable(why: &str) -> EngineError {
    let why = why.trim_start_matches("ferx-core::edit: ");
    EngineError::uncoded(format!("this run has no resolved spec: {why}"))
}

fn arm_labels_text((adaptive, reference): &(String, String)) -> String {
    format!("[\"{adaptive}\", \"{reference}\"]")
}

/// `text` for editing block by block. It parsed, so it has a block.
fn edit(text: &str) -> Result<ModelText, EngineError> {
    ModelText::parse(text).map_err(EngineError::uncoded)
}

/// `fit_options` with the solver settings `run` states, read by `[fit_options]`' own parser.
pub(super) fn solver_options(
    run: &RunOptions, fit_options: &FitOptions,
) -> Result<FitOptions, EngineError> {
    let mut opts = fit_options.clone();
    for key in SOLVER_KEYS {
        if let Some(value) = run.get(key) {
            apply_fit_option(&mut opts, key, &value).map_err(EngineError::uncoded)?;
        }
    }
    Ok(opts)
}

/// One note per solver setting the run states that wins over another value the model's
/// `[fit_options]` states.
pub(super) fn solver_conflicts(run: &RunOptions, fit_options: &FitOptions) -> Vec<String> {
    let mut model = RunOptions::default();
    model.ode_method = Some(fit_options.ode_method);
    model.ode_reltol = Some(fit_options.ode_reltol);
    model.ode_abstol = Some(fit_options.ode_abstol);
    SOLVER_KEYS
        .into_iter()
        .filter(|key| fit_options.user_set_keys.iter().any(|k| k == key))
        .filter_map(|key| {
            let (run, model) = (run.get(key)?, model.get(key)?);
            (run != model).then(|| {
                format!("the run's `{key} = {run}` is used instead of the model's `[fit_options] {key} = {model}`")
            })
        })
        .collect()
}

impl ResolvedRun {
    /// Put the ODE solver settings the run states on `model`, over those of `fit_options`,
    /// the model's own ([`ParsedModel::fit_options`]). Binding a model to its data builds it
    /// anew, so call this after the last binding step and before the simulation.
    pub fn apply_solver(
        &self, model: &mut CompiledModel, fit_options: &FitOptions,
    ) -> Result<(), EngineError> {
        model.sync_ode_solver_opts(&solver_options(&self.stated_solver, fit_options)?);
        Ok(())
    }
}

/// Simulate one arm of an adaptive run described by a [`RunSpec`]:
/// [`simulate_adaptive_from_spec_with_inputs`](super::simulate_adaptive_from_spec_with_inputs)
/// with the options of `run`, whose record the result keeps in
/// [`AdaptiveRunManifest::run`](super::AdaptiveRunManifest::run).
///
/// `policy` is the block's own spec, or its
/// [`fixed_reference`](AdaptiveDosingSpec::fixed_reference) for the second arm.
///
/// # Errors
///
/// As the function above, and `E_RUN_SPEC` for a model without the run's solver settings
/// ([`ResolvedRun::apply_solver`]), or for a run that states solver settings while `inputs`
/// take η or parameter draws from a fit, which simulates at the fit's settings (#3565).
pub fn simulate_adaptive_run(
    run: &ResolvedRun, model: &CompiledModel, population: &Population, inputs: &AdaptiveInputs<'_>,
    policy: &AdaptiveDosingSpec,
) -> Result<AdaptiveSimulationResult, EngineError> {
    let o = &run.options;
    let at_fit_settings = inputs.uncertainty.is_some()
        || inputs.etas.is_some_and(|etas| etas.fit_ode_settings().is_some());
    let stated = SOLVER_KEYS.into_iter().find(|key| run.stated_solver.get(key).is_some());
    if let Some(key) = stated.filter(|_| at_fit_settings) {
        return Err(EngineError::from_diagnostic(crate::entry_refusals::run_spec_diag(
            Some("simulation"),
            format!(
                "`{key}` cannot be used here: a run that takes η or parameter draws from a fit \
                 simulates at the ODE solver settings of that fit"
            ),
        )));
    }
    if let Some(ode) = &model.ode_spec {
        let s = ode.requested_solver_opts();
        if o.ode_method.is_some_and(|v| v != s.method)
            || o.ode_reltol.is_some_and(|v| v != s.reltol)
            || o.ode_abstol.is_some_and(|v| v != s.abstol)
        {
            return Err(EngineError::from_diagnostic(crate::entry_refusals::run_spec_diag(
                None,
                "the model does not have the run's ODE solver settings: call \
                 `ResolvedRun::apply_solver` on it after binding it to the data",
            )));
        }
    }
    let mut result = super::simulate_adaptive_from_spec_with_inputs(
        model,
        population,
        inputs,
        o.n_sim.unwrap_or(1),
        policy,
        &adaptive_options(o),
    )?;
    let mut record = run.record.clone();
    if inputs.etas.is_some()
        || inputs.uncertainty.is_some()
        || !same_parameters(inputs.params, &model.default_params)
    {
        record.resolved_text = None;
    }
    result.manifest.run = Some(record);
    result.warnings.extend(run.warnings.iter().cloned());
    Ok(result)
}

/// The options of an adaptive run at `run`.
pub(super) fn adaptive_options(run: &RunOptions) -> AdaptiveSimulateOptions {
    let mut opts = AdaptiveSimulateOptions { seed: run.seed, ..Default::default() };
    opts.n_reps = run.n_reps.unwrap_or(opts.n_reps);
    opts.verify = run.verify.unwrap_or(opts.verify);
    opts.max_decisions = run.max_decisions.unwrap_or(opts.max_decisions);
    opts
}

/// Whether two parameter sets are equal to the bit. `Debug` prints every field, a float in
/// the shortest form that reads back to it.
fn same_parameters(a: &ModelParameters, b: &ModelParameters) -> bool {
    format!("{a:?}") == format!("{b:?}")
}

#[cfg(test)]
#[path = "tests/run_spec_tests.rs"]
mod tests;
