use crate::cold_sort::ColdSort;
use crate::columns::{
    ambiguous_column_message, case_only_hint, column_match, record_column, ColumnMatch,
};
use crate::io::filter_expr::{FilterClause, RowContext};
use crate::types::{
    CovariateDecl, CovariateRow, CovariateTable, DoseEvent, ExclusionSummary, ObsRecord,
    Population, RateMode, Subject,
};
use std::collections::{HashMap, HashSet};
use std::path::Path;

/// Opens the message of a dataset file that cannot be opened or read, whichever of
/// the reader or `DataSource::read` reads it.
pub const ERR_OPEN_CSV: &str = "Failed to open CSV: ";

/// Compiled data-selection filter built from `FitOptions` ignore/accept fields.
/// Passed into `read_nonmem_csv_impl` so filtering happens at read time.
pub struct SelectionFilter {
    pub ignore: Vec<FilterClause>,
    pub accept: Vec<FilterClause>,
    /// Subject IDs to exclude wholesale (from `ignore_subjects`).
    pub ignore_subject_ids: Vec<String>,
}

impl SelectionFilter {
    /// Build from the raw expression strings stored in `FitOptions`.
    /// Returns `Err` if any expression fails to parse.
    pub fn from_opts(
        ignore_exprs: &[String], accept_exprs: &[String], ignore_subjects: &[String],
    ) -> Result<Self, String> {
        let ignore =
            ignore_exprs.iter().map(|s| FilterClause::parse(s)).collect::<Result<Vec<_>, _>>()?;
        let accept =
            accept_exprs.iter().map(|s| FilterClause::parse(s)).collect::<Result<Vec<_>, _>>()?;
        Ok(SelectionFilter { ignore, accept, ignore_subject_ids: ignore_subjects.to_vec() })
    }

    pub fn is_empty(&self) -> bool {
        self.ignore.is_empty() && self.accept.is_empty() && self.ignore_subject_ids.is_empty()
    }

    /// De-duplicated covariate columns referenced by any ignore/accept clause, as
    /// written (standard NONMEM columns excluded).
    pub fn referenced_covariate_columns(&self) -> Vec<String> {
        covariate_columns_of(self.ignore.iter().chain(self.accept.iter()))
    }

    /// True when any ignore/accept clause reads `col` (case-insensitive; standard
    /// columns included). Asked for `cmt` by `api::validation`: a clause naming a
    /// defaulted `CMT` must raise `W_CMT_DEFAULTED` (#1409). `col` is a reader role
    /// name, not a data header a read resolves to, so it stays case-insensitive
    /// (#3493).
    pub(crate) fn references_column(&self, col: &str) -> bool {
        self.ignore
            .iter()
            .chain(self.accept.iter())
            .flat_map(|c| c.columns())
            .any(|c| c.eq_ignore_ascii_case(col))
    }

    /// True when any ignore/accept clause compares the data header `col` as a
    /// number. Gates `W_COVARIATE_MISSING`: a string comparison reads the raw text,
    /// so a non-numeric label is not a missing value (#2599). Exact: the reader
    /// asks a [`Self::resolve`]d filter, whose columns are headers, so a filter on
    /// `BW` does not make a `bw` header's missing cells a warning (#3493).
    pub(crate) fn reads_column_numerically(&self, col: &str) -> bool {
        self.ignore
            .iter()
            .chain(self.accept.iter())
            .flat_map(|c| c.numeric_columns())
            .any(|c| c == col)
    }

    /// This filter with every covariate column resolved to the data header it reads
    /// (#3493), by `columns::column_match` over the `headers` (after the `[data]`
    /// remap): the header spelt as written, else the single header the read is the
    /// all-upper- or all-lower-case spelling of. A read no header matches is left as
    /// written (`W_FILTER_COLUMN_ABSENT`); one two or more headers match by case
    /// alone is `E_FILTER_AMBIGUOUS_COLUMN`. Never `HashMap` order or header order.
    /// Only covariate reads resolve, and a match has the read's letters, so a
    /// standard column is never a match. The covariate reads are the filter's own
    /// non-standard columns, not `RECORD_COLUMNS`: `FREMTYPE`, `TENTRY` and `L2` are
    /// covariate reads to a filter.
    pub(crate) fn resolve(&self, headers: &[String]) -> Result<SelectionFilter, String> {
        use crate::columns::{ambiguous_column_message, column_match, ColumnMatch};
        let candidates = || headers.iter().map(|h| (h.as_str(), h));
        let resolve_all =
            |clauses: &[FilterClause], key: &str| -> Result<Vec<FilterClause>, String> {
                clauses
                    .iter()
                    .map(|clause| {
                        clause.resolve_columns(|col| match column_match(candidates(), col) {
                            ColumnMatch::None => Ok(None),
                            ColumnMatch::One(h) => Ok(Some(h.clone())),
                            ColumnMatch::Ambiguous(names) => {
                                let head = format!(
                                    "[data_selection] {key} condition \"{}\" reads `{col}`",
                                    clause.source
                                );
                                Err(format!(
                                    "E_FILTER_AMBIGUOUS_COLUMN: {}.",
                                    ambiguous_column_message(&head, "data columns", &names)
                                ))
                            }
                        })
                    })
                    .collect()
            };
        Ok(SelectionFilter {
            ignore: resolve_all(&self.ignore, "ignore")?,
            accept: resolve_all(&self.accept, "accept")?,
            ignore_subject_ids: self.ignore_subject_ids.clone(),
        })
    }

    /// Refuses an ordered comparison on `ID` (`ID > 1200`, NONMEM's
    /// `IGNORE=(ID.GT.1200)`, #3641) unless every ID in `ids` is a number, since it
    /// compares IDs numerically. The message names the clause and the first
    /// non-numeric ID.
    pub(crate) fn check_numeric_ids<'a>(
        &self, mut ids: impl Iterator<Item = &'a str>,
    ) -> Result<(), String> {
        let clause = [("ignore", &self.ignore), ("accept", &self.accept)].into_iter().find_map(
            |(key, cs)| cs.iter().find(|c| c.compares_id_numerically()).map(|c| (key, c)),
        );
        let Some((key, clause)) = clause else { return Ok(()) };
        match ids.find(|id| !id.parse::<f64>().is_ok_and(f64::is_finite)) {
            None => Ok(()),
            Some(id) => Err(format!(
                "E_FILTER_ID_NOT_NUMERIC: [data_selection] {key} condition \"{}\" compares \
                 ID as a number, but ID '{id}' in the data is not a number. Ordered comparisons \
                 (<, <=, >, >=) on ID need every ID to be numeric; use == / != or \
                 ignore_subjects.",
                clause.source
            )),
        }
    }

    /// True when any ignore/accept clause compares a covariate column as a raw
    /// string, so the reader must build the per-row `str_covariates` map. Lets a
    /// purely numeric filter (the common case) skip that per-row allocation.
    pub fn needs_str_covariates(&self) -> bool {
        self.ignore.iter().chain(self.accept.iter()).any(|c| c.needs_str_covariates())
    }

    /// Returns `(excluded, which)`: whether the row is dropped, and the source of
    /// the first clause that fired. Short-circuits, so a record is attributed to
    /// the first excluding rule (see `docs/model-file/data-selection.qmd`).
    /// Wraps the crate-internal `first_excluding_rule` so the two cannot disagree.
    /// A covariate column is looked up in `ctx` exactly as written: the reader
    /// first resolves each one to the data header it reads (#3493), so `bw >= 30`
    /// against a key `BW` does not fire here.
    pub fn should_exclude(&self, ctx: &RowContext<'_>) -> (bool, Option<String>) {
        match self.first_excluding_rule(ctx) {
            None => (false, None),
            Some(rule) => (true, Some(rule.source(ctx.id))),
        }
    }

    /// The first rule that excludes this record, in the documented order, or `None`
    /// when the record survives.
    pub(crate) fn first_excluding_rule(&self, ctx: &RowContext<'_>) -> Option<Excluder<'_>> {
        // 1. ignore_subjects shorthand.
        if self.ignore_subject_ids.iter().any(|id| id == ctx.id) {
            return Some(Excluder::Subject);
        }
        // 2. ignore clauses (any match → excluded).
        for clause in &self.ignore {
            if clause.eval(ctx) {
                return Some(Excluder::Ignore(clause));
            }
        }
        // 3. accept clauses (all must pass → if any fails, excluded).
        for clause in &self.accept {
            if !clause.eval(ctx) {
                return Some(Excluder::Accept(clause));
            }
        }
        None
    }

    /// The first ignore/accept clause, in the documented order, whose outcome on
    /// `ctx` rests on any of `cols` (`FilterClause::depends_on`). A record the
    /// filter keeps was kept by every clause, so this is the clause that first
    /// decided it on those columns (#1501).
    pub(crate) fn first_clause_depending_on(
        &self, ctx: &RowContext<'_>, cols: &[&str],
    ) -> Option<Excluder<'_>> {
        let depends = |c: &&FilterClause| c.depends_on(ctx, cols);
        self.ignore
            .iter()
            .find(depends)
            .map(Excluder::Ignore)
            .or_else(|| self.accept.iter().find(depends).map(Excluder::Accept))
    }
}

/// De-duplicated covariate columns `clauses` reference, as written, in first-appearance order.
fn covariate_columns_of<'a>(clauses: impl Iterator<Item = &'a FilterClause>) -> Vec<String> {
    let mut cols: Vec<String> = Vec::new();
    for c in clauses.flat_map(FilterClause::covariate_columns) {
        if !cols.iter().any(|existing| existing == c) {
            cols.push(c.to_string());
        }
    }
    cols
}

/// Which rule removed a record — the answer `SelectionFilter::first_excluding_rule`
/// gives, carried as the rule itself rather than as its rendered message so a caller
/// can ask what the rule *reads* as well as what it says (#1409).
pub enum Excluder<'a> {
    /// The `ignore_subjects` shorthand: an `ID` match, which reads no row column.
    Subject,
    /// An `ignore` clause that matched.
    Ignore(&'a FilterClause),
    /// An `accept` clause that failed.
    Accept(&'a FilterClause),
}

impl Excluder<'_> {
    /// Whether the rule that fired reads `col` (case-insensitive: `col` is a reader
    /// role name, not a data header, #3493). Asked for `cmt`: a record removed on a
    /// defaulted compartment counts toward `W_CMT_DEFAULTED`; scoped to the firing
    /// rule only.
    pub fn reads_column(&self, col: &str) -> bool {
        match self {
            Excluder::Subject => false,
            Excluder::Ignore(c) | Excluder::Accept(c) => {
                c.columns().any(|x| x.eq_ignore_ascii_case(col))
            }
        }
    }

    /// Whether the rule's outcome on `ctx` rests on any of `cols`
    /// (`FilterClause::depends_on`). The `ignore_subjects` shorthand reads no row
    /// column.
    pub fn depends_on(&self, ctx: &RowContext<'_>, cols: &[&str]) -> bool {
        match self {
            Excluder::Subject => false,
            Excluder::Ignore(c) | Excluder::Accept(c) => c.depends_on(ctx, cols),
        }
    }

    /// The fired-condition string the exclusion summary logs.
    fn source(&self, id: &str) -> String {
        match self {
            Excluder::Subject => format!("ignore_subjects: {id}"),
            Excluder::Ignore(c) => format!("ignore: {}", c.source),
            Excluder::Accept(c) => format!("accept: {}", c.source),
        }
    }
}

/// Per-subject exclusion counts returned by `parse_subject` when a filter is active.
pub struct SubjectExclusion {
    pub n_obs_excluded: usize,
    /// The **resolved** compartments of the excluded rows counted in
    /// [`Self::n_obs_excluded`] (defaulted values, as `Subject::obs_cmts`). See
    /// `ExclusionSummary::obs_cmts_excluded`.
    pub obs_cmts: std::collections::BTreeSet<usize>,
    pub n_dose_excluded: usize,
    /// Records excluded that are neither scored obs nor doses (EVID 2/3, missing-DV
    /// obs), or whose type the reader could not read (#1501, #1541).
    pub n_other_excluded: usize,
    /// Sources that matched at least one row ("ignore: DV < 0.001", etc.).
    pub fired: Vec<String>,
    /// Positions (in the subject's `rows`) of the records the filter removed, so the
    /// covariate table can mark them (#3369).
    pub rows: Vec<usize>,
}

/// The clause the `W_CMT_DEFAULTED` summary uses when a `[data_selection]` rule
/// reading `CMT` deleted rows (#1409). Shared because `api::validation` matches on
/// it: such a warning is never suppressed, even on entry points with no `FitOptions`.
pub const CMT_FILTER_DELETED_MARKER: &str =
    "row(s) were removed from the fit by a [data_selection] condition that reads CMT";

/// Leading text of the "declared covariate column absent from data" error.
/// Shared so the `ferx check` layer can classify the reader's error into the
/// right diagnostic code without matching on the full (formatted) message.
pub const ERR_COV_MISSING_COLUMNS: &str =
    "[covariates]: declared covariate column(s) not found in data";
/// Prefix of the refusal of a user-written column name (`iov_column`, #3529; a
/// `[data]` remap source, #3530; a name in a reader's `covariate_columns` list,
/// #3531) that two or more headers match only by case, none as written.
const ERR_DATA_AMBIGUOUS_COLUMN: &str = "E_DATA_AMBIGUOUS_COLUMN";
/// Leading text of the "declared covariate value is not numeric" error.
pub const ERR_COV_NON_NUMERIC: &str = "[covariates]: non-numeric value";

/// Wall-clock gap between reset-delimited occasion segments when an EVID=3/4 reset's
/// TIME is before an earlier record's (a restart). The reset zeros every compartment, so
/// the magnitude is numerically irrelevant; it only keeps the occasions from colliding on
/// the sorted timeline.
const RESET_SEGMENT_GAP: f64 = 1.0;

/// Engine-time gap between an EVID=3/4 reset and the earlier record whose TIME it ties
/// (#3470). NONMEM runs such a reset at its written TIME, after the tied records; the gap
/// orders it after them without moving it past a running infusion or `ADDL` train. It is
/// 100× `EVENT_MATCH_TOL` (1e-12) and far above the 1e-15 break dedup, so no engine matches
/// the reset to the tied record's break. One ULP is too small: measured on
/// `nonmem_anchor/reset_tie`, the dual walk and the adaptive driver then fired the reset
/// before a co-timed observation (err up to 4.8). The `$DES` `T` cost against 1 ULP is
/// ≤ 7e-13 there. The part of a tie before a dose listed after a co-timed record that
/// must not see it moves down by the same gap, for the same reason (#2568,
/// `order_dose_after_record_ties`).
const RESET_TIE_GAP: f64 = 1e-10;

/// Keep the elements of `v` whose entry in the parallel `keep` is true.
fn retain_by<T>(v: &mut Vec<T>, keep: &[bool]) {
    let mut k = keep.iter();
    v.retain(|_| *k.next().expect("`keep` is parallel to `v`"));
}

/// Order each `ADDL` dose against a written record at its time as NONMEM does: given before
/// the records there when its computed `TIME` is at or below theirs, after them otherwise.
/// `dose_raw` and the second time of a `records` pair are on the written clock, since the
/// offset of a restarted clock can absorb the rounding; the rest are engine times.
///
/// A dose that rounds to just below a record moves onto it. ferx runs the records listed
/// before a co-timed dose or reset slightly early, so left below the tie the dose would land
/// behind them. The rounding of `TIME`, of `k * II` and of their sum is at most two units in
/// the last place. A dose just below a reset stays there: at the reset's time it would
/// survive it.
fn order_implied_doses(
    doses: &mut [DoseEvent], dose_raw: &[f64], implied: &[bool], resets: &[f64],
    records: impl Iterator<Item = (f64, f64)>,
) {
    if !implied.contains(&true) {
        return;
    }
    let explicit = (0..doses.len()).filter(|&i| !implied[i]).map(|i| (doses[i].time, dose_raw[i]));
    let mut written: Vec<(f64, f64)> =
        explicit.chain(records).filter(|(t, _)| !resets.contains(t)).collect();
    written.sort_by(|a, b| a.0.total_cmp(&b.0));
    for i in (0..doses.len()).filter(|&i| implied[i]) {
        let d = &mut doses[i];
        let next = written.get(written.partition_point(|&(t, _)| t < d.time));
        if let Some(&(t, raw)) = next.filter(|(t, _)| d.time >= t.next_down().next_down()) {
            d.time = if dose_raw[i] <= raw { t } else { t.next_up() };
        }
    }
}

/// Which doses an `SS=1` record cancels here (#3762): the `ADDL` doses due after it,
/// of every dose row before it, both in `(TIME, file order)`. As in NONMEM, the record
/// decides, never a lagged arrival, and the compartment does not matter
/// (`nonmem_anchor/addl_ss1`). An explicit dose, or an implied one due earlier or at that
/// `TIME`, is kept: the engines cancel it at the record (`dosing::ss_reset_live`), and a
/// record listed before a co-timed `SS=1` row still sees it. One due at that `TIME` whose row
/// comes later in the file (a file not sorted by time) sorts behind the `SS=1` dose, where
/// the engines would keep it, so it goes here too. An `SS=1` row without an `II`
/// is an ordinary dose there, so it cancels nothing here. The three slices are parallel, in
/// file order, each train behind its own row.
fn cancelled_by_steady_state(doses: &[DoseEvent], rec: &[usize], implied: &[bool]) -> Vec<bool> {
    let ss: Vec<usize> = (0..doses.len()).filter(|&s| doses[s].ss && doses[s].ii > 0.0).collect();
    let mut head = 0;
    (0..doses.len())
        .map(|i| {
            if !implied[i] {
                head = i;
                return false;
            }
            ss.iter().any(|&s| {
                (doses[head].time, rec[head]) < (doses[s].time, rec[s])
                    && (doses[s].time, rec[s]) < (doses[i].time, rec[i])
            })
        })
        .collect()
}

/// True when a CSV cell represents a missing value (blank / `.` / `NA` / `NaN`).
/// NONMEM convention uses `.` for missing.
fn is_missing_cell(s: &str) -> bool {
    let t = s.trim();
    t.is_empty() || t == "." || t.eq_ignore_ascii_case("na") || t.eq_ignore_ascii_case("nan")
}

/// Read a NONMEM-format CSV file into a Population.
///
/// Columns (case-insensitive): ID, TIME, DV, EVID, AMT, CMT, RATE, MDV, II, SS,
/// CENS, [covariates...]. EVID: 0=obs, 1=dose, 2=other, 3=reset, 4=reset+dose.
/// CENS: 1 = below LLOQ, -1 = above ULOQ (DV carries the limit).
///
/// `iov_column`: read as the occasion index into `Subject::occasions` /
/// `Subject::dose_occasions`, and excluded from covariate auto-detection.
///
/// **Model-blind — no endpoint routing**: every `EVID=0` row is Gaussian. Models
/// with non-Gaussian endpoints need
/// `read_population_for`; `fit()` /
/// `simulate()` / `predict()` reject such a population with `E_ENDPOINT_UNROUTED`
/// (#1199).
pub fn read_nonmem_csv(
    path: &Path, covariate_columns: Option<&[&str]>, iov_column: Option<&str>,
) -> Result<Population, String> {
    read_nonmem_csv_mapped(path, covariate_columns, iov_column, &[])
}

/// The record columns (matched case-insensitively): read into dose and observation
/// records, never into the covariate map, unless the model references one (#1936).
/// `[derived]` names one of them when refusing a read of it (#3445).
pub const RECORD_COLUMNS: &[&str] = &[
    "id", "time", "dv", "evid", "amt", "cmt", "rate", "mdv", "ii", "ss", "cens", "addl", "tentry",
    "fremtype", "l2",
];

/// Like [`read_nonmem_csv`] (model-blind: no endpoint routing, see there) but with
/// a `[data]` canonical-role → header remapping (#730). `column_map` entries are `(canonical_role, actual_header)`;
/// an empty slice is the no-remap identity used by the public wrapper.
pub fn read_nonmem_csv_mapped(
    path: &Path, covariate_columns: Option<&[&str]>, iov_column: Option<&str>,
    column_map: &[(String, String)],
) -> Result<Population, String> {
    read_nonmem_csv_routed(
        path,
        covariate_columns,
        None,
        &[],
        iov_column,
        None,
        &ObsRouting::default(),
        column_map,
    )
    .map(|(pop, _)| pop)
}

/// Read a NONMEM-format CSV with a `[covariates]` declaration.
///
/// `decls` must exist as numerically coded columns (non-numeric is a hard error)
/// and populate the returned [`CovariateTable`] (one row per input record, `NaN`
/// for missing). `extra_columns` (used but undeclared) are read leniently into
/// the [`Population`] only.
pub fn read_nonmem_csv_with_covariates(
    path: &Path, decls: &[CovariateDecl], extra_columns: &[String], iov_column: Option<&str>,
) -> Result<(Population, CovariateTable), String> {
    read_nonmem_csv_with_covariates_mapped(path, decls, extra_columns, iov_column, &[])
}

/// Build the covariate-column read set: declared names first (so the covariate
/// table's column order matches the declaration), then each `extra` column not
/// already present. Dedup is case-sensitive, matching the declared spelling.
fn declared_union(decls: &[CovariateDecl], extra: &[String]) -> Vec<String> {
    union_exact(decls.iter().map(|d| d.name.clone()).collect(), extra)
}

/// `base` followed by each `extra` column not already in it (case-sensitive).
fn union_exact(mut union: Vec<String>, extra: &[String]) -> Vec<String> {
    for c in extra {
        if !union.iter().any(|n| n == c) {
            union.push(c.clone());
        }
    }
    union
}

/// Like [`read_nonmem_csv_with_covariates`] but with a `[data]` column
/// remapping (#730). See [`read_nonmem_csv_mapped`].
pub fn read_nonmem_csv_with_covariates_mapped(
    path: &Path, decls: &[CovariateDecl], extra_columns: &[String], iov_column: Option<&str>,
    column_map: &[(String, String)],
) -> Result<(Population, CovariateTable), String> {
    // Population reads the union of declared + referenced-but-undeclared columns,
    // declared first so the table's column order matches the declaration.
    let (pop, table) = read_nonmem_csv_routed(
        path,
        None,
        Some(decls),
        extra_columns,
        iov_column,
        None,
        &ObsRouting::default(),
        column_map,
    )?;
    Ok((pop, table.expect("covariate table is built whenever table_decls is Some")))
}

/// Like [`read_nonmem_csv`] (model-blind: no endpoint routing, see there) but
/// applies `[data_selection]` filtering at read time. Called from
/// `api::read_population_for` when `FitOptions` carries selection rules.
pub fn read_nonmem_csv_filtered(
    path: &Path, covariate_columns: Option<&[&str]>, iov_column: Option<&str>,
    filter: &SelectionFilter,
) -> Result<Population, String> {
    read_nonmem_csv_filtered_mapped(path, covariate_columns, iov_column, filter, &[])
}

/// Like [`read_nonmem_csv_filtered`] but with a `[data]` column remapping
/// (#730). See [`read_nonmem_csv_mapped`].
pub fn read_nonmem_csv_filtered_mapped(
    path: &Path, covariate_columns: Option<&[&str]>, iov_column: Option<&str>,
    filter: &SelectionFilter, column_map: &[(String, String)],
) -> Result<Population, String> {
    // `read_nonmem_csv_impl` adds the headers filter columns resolve to to an
    // explicit list (auto-detect already reads every non-standard column).
    read_nonmem_csv_routed(
        path,
        covariate_columns,
        None,
        &[],
        iov_column,
        Some(filter),
        &ObsRouting::default(),
        column_map,
    )
    .map(|(pop, _)| pop)
}

/// Like [`read_nonmem_csv_with_covariates`] (model-blind: no endpoint routing, see
/// [`read_nonmem_csv`]) but applies `[data_selection]` filtering.
#[cfg(test)]
pub fn read_nonmem_csv_with_covariates_filtered(
    path: &Path, decls: &[CovariateDecl], extra_columns: &[String], iov_column: Option<&str>,
    filter: &SelectionFilter,
) -> Result<(Population, CovariateTable), String> {
    read_nonmem_csv_with_covariates_filtered_mapped(
        path,
        decls,
        extra_columns,
        iov_column,
        filter,
        &[],
    )
}

/// Like `read_nonmem_csv_with_covariates_filtered` but with a `[data]` column
/// remapping (#730). See [`read_nonmem_csv_mapped`].
#[cfg(test)]
pub fn read_nonmem_csv_with_covariates_filtered_mapped(
    path: &Path, decls: &[CovariateDecl], extra_columns: &[String], iov_column: Option<&str>,
    filter: &SelectionFilter, column_map: &[(String, String)],
) -> Result<(Population, CovariateTable), String> {
    // `read_nonmem_csv_routed` also reads filter-referenced undeclared columns.
    let (pop, table) = read_nonmem_csv_routed(
        path,
        None,
        Some(decls),
        extra_columns,
        iov_column,
        Some(filter),
        &ObsRouting::default(),
        column_map,
    )?;
    Ok((pop, table.expect("covariate table is built whenever table_decls is Some")))
}

/// How an `EVID=0`, `MDV=0` record with a missing `DV` (`.` / `NA` / blank) is
/// read: for fitting it means "nothing to score", for simulation "produce a
/// value here" (#957).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum MissingDvPolicy {
    /// Skip the row and count it for the single `W_MISSING_DV` summary (#258) —
    /// a forgotten `MDV=1` must never inject a phantom `DV=0` into the
    /// likelihood. The default, and the only policy on every fitting path.
    #[default]
    Skip,
    /// Keep the row as a design point with a placeholder DV (`NaN` Gaussian, `0`
    /// integer-coded) that simulation overwrites (#957). `MDV=1` still excludes it.
    KeepAsDesign,
}

/// How each `EVID=0` row becomes an observation record: the non-Gaussian
/// [`ObsRecord`] variant its CMT routes to, plus the
/// missing-DV policy. Empty sets ⇒ every row is Gaussian.
///
/// The sets must be pairwise disjoint (§8.1: routing is by the CMT's declared
/// endpoint, never guessed from the DV); `ObsRouting::validate` enforces it.
#[derive(Debug, Clone, Default)]
pub struct ObsRouting {
    /// CMTs whose rows become `ObsRecord::Event` (TTE / RTTE; `survival` feature).
    pub tte: HashSet<usize>,
    /// CMTs whose integer-DV rows become `ObsRecord::DiscreteState`
    /// (binary / ordinal / Markov state index).
    pub discrete: HashSet<usize>,
    /// The CMTs of `discrete` that are Markov (DTMM / CTMM) endpoints, whose likelihood
    /// scores transitions, so a chain needs two records to score anything (#3207).
    pub markov: HashSet<usize>,
    /// CMTs whose non-negative-integer-DV rows become `ObsRecord::Count`
    /// (Poisson / negative-binomial).
    pub count: HashSet<usize>,
    /// What a missing `DV` on a scored row means — see [`MissingDvPolicy`].
    pub missing_dv: MissingDvPolicy,
    /// Placeholder DV code per CMT for integer-coded design-point rows under
    /// [`MissingDvPolicy::KeepAsDesign`] (default `0`), so endpoints whose
    /// `state_codes` are not 0-based get a decodable placeholder (#957).
    pub design_states: HashMap<usize, usize>,
    /// Covariate columns a missing cell is **not** carried forward in (#1082): the
    /// snapshot holds `NaN`. Used for nested-level columns, where a blank must not
    /// silently join the previous group.
    pub no_carry_forward: HashSet<String>,
    /// The covariate columns `W_COVARIATE_MISSING` may be raised for (#2599).
    /// `None` (model-blind) warns for every column; `Some(reads)` only for a
    /// column `reads` names or the `[data_selection]` filter reads.
    pub warn_missing_covariates: Option<CovariateReads>,
}

/// The data columns a model reads, for the `W_COVARIATE_MISSING` gate (#2599), split
/// by how each consumer resolves a name against the dataset header.
#[derive(Debug, Clone, Default)]
pub struct CovariateReads {
    /// Matched exactly: a model covariate is case-sensitive, so reading `WT` says
    /// nothing about an unread `wt` column beside it.
    pub exact: HashSet<String>,
    /// `[derived]` reads and the `[output]` echo, matched as both resolve a name: a
    /// column `K` is read by `K`, its all-uppercase or its all-lowercase spelling,
    /// nothing else (`column_read_resolves`; the echo since #3476).
    pub derived: HashSet<String>,
}

impl CovariateReads {
    /// Whether a consumer reads the dataset column `name`.
    fn reads(&self, name: &str) -> bool {
        self.exact.contains(name)
            || self.derived.iter().any(|r| crate::columns::column_read_resolves(name, r))
    }
}

impl ObsRouting {
    /// Routing for TTE (`ObsRecord::Event`) and binary/categorical
    /// (`ObsRecord::DiscreteState`, #760) CMTs. Count CMTs: [`Self::with_count`].
    pub fn tte_and_discrete(tte: &HashSet<usize>, discrete: &HashSet<usize>) -> Self {
        Self { tte: tte.clone(), discrete: discrete.clone(), ..Default::default() }
    }

    /// Route `count` CMTs' rows to `ObsRecord::Count` (builder form) — the `[count_model]`
    /// endpoints (#2877).
    pub fn with_count(mut self, count: HashSet<usize>) -> Self {
        self.count = count;
        self
    }

    /// Mark `markov` CMTs (a subset of `discrete`) as Markov endpoints (builder form;
    /// see [`ObsRouting::markov`]).
    pub(crate) fn with_markov(mut self, markov: HashSet<usize>) -> Self {
        self.markov = markov;
        self
    }

    /// Register the per-CMT placeholder DV for integer-coded design rows under
    /// [`MissingDvPolicy::KeepAsDesign`] — normally the endpoint's first declared
    /// state code. CMTs left out keep `0`.
    pub fn with_design_states(mut self, codes: HashMap<usize, usize>) -> Self {
        self.design_states = codes;
        self
    }

    /// Name the covariate columns whose missing cells read as `NaN` rather than being
    /// carried forward (builder form; see [`ObsRouting::no_carry_forward`]).
    pub fn with_no_carry_forward(mut self, columns: HashSet<String>) -> Self {
        self.no_carry_forward = columns;
        self
    }

    /// Restrict `W_COVARIATE_MISSING` to the covariates `columns` (builder form;
    /// see [`ObsRouting::warn_missing_covariates`]).
    pub fn with_warn_missing_covariates(mut self, reads: CovariateReads) -> Self {
        self.warn_missing_covariates = Some(reads);
        self
    }

    /// Whether `W_COVARIATE_MISSING` may be raised for column `name`; `filter`'s
    /// numeric comparisons count as readers, of the header each resolved to (exact,
    /// #3493).
    fn warns_missing_covariate(&self, name: &str, filter: Option<&SelectionFilter>) -> bool {
        self.warn_missing_covariates.as_ref().map_or(true, |reads| {
            reads.reads(name) || filter.is_some_and(|f| f.reads_column_numerically(name))
        })
    }

    /// Set the missing-DV policy (builder form), leaving the routing sets alone.
    /// `api::read_population_for_simulation` uses this to read a `DV = .` design
    /// template as sampling times rather than as skipped rows (#957).
    pub fn with_missing_dv(mut self, policy: MissingDvPolicy) -> Self {
        self.missing_dv = policy;
        self
    }

    /// Whether any observation row's endpoint is chosen by its `CMT` (any routing
    /// set non-empty). Backs `api::validation::CmtConsumer::EndpointRouting` for
    /// the `W_CMT_DEFAULTED` scope (#1409).
    pub fn routes_by_cmt(&self) -> bool {
        !self.tte.is_empty() || !self.discrete.is_empty() || !self.count.is_empty()
    }

    /// Whether every routed CMT is `cmt`. Asked with [`DEFAULT_CMT`]: a model
    /// routing only the fallback compartment makes the default unambiguous (#1409).
    pub fn routes_only(&self, cmt: usize) -> bool {
        let only = |set: &HashSet<usize>| set.iter().all(|c| *c == cmt);
        self.routes_by_cmt() && only(&self.tte) && only(&self.discrete) && only(&self.count)
    }

    /// The integer-coded non-Gaussian endpoint kind (discrete-state or count) a
    /// CMT routes to, if any. `None` ⇒ the CMT is TTE or Gaussian. The routing
    /// sets are pairwise disjoint (validated up front), so this is unambiguous.
    fn integer_kind(&self, cmt: usize) -> Option<IntDvKind> {
        if self.discrete.contains(&cmt) {
            Some(IntDvKind::DiscreteState)
        } else if self.count.contains(&cmt) {
            Some(IntDvKind::Count)
        } else {
            None
        }
    }

    /// Reject a CMT declared under more than one endpoint kind — that would make
    /// row routing ambiguous (one endpoint per CMT, §8.1).
    fn validate(&self) -> Result<(), String> {
        let overlap =
            |a: &HashSet<usize>, b: &HashSet<usize>| a.iter().find(|c| b.contains(c)).copied();
        if let Some(cmt) = overlap(&self.tte, &self.discrete) {
            return Err(format!(
                "CMT={cmt} is routed to both a TTE and a discrete-state endpoint; \
                 each CMT may have only one endpoint type"
            ));
        }
        if let Some(cmt) = overlap(&self.tte, &self.count) {
            return Err(format!(
                "CMT={cmt} is routed to both a TTE and a count endpoint; \
                 each CMT may have only one endpoint type"
            ));
        }
        if let Some(cmt) = overlap(&self.discrete, &self.count) {
            return Err(format!(
                "CMT={cmt} is routed to both a discrete-state and a count endpoint; \
                 each CMT may have only one endpoint type"
            ));
        }
        Ok(())
    }
}

/// An integer-coded non-Gaussian endpoint: a discrete-state index (`usize`) or a
/// count (`u32`). Selects the DV bound and error wording in [`checked_integer_dv`].
#[derive(Debug, Clone, Copy)]
enum IntDvKind {
    DiscreteState,
    Count,
}

impl IntDvKind {
    pub fn label(self) -> &'static str {
        match self {
            IntDvKind::DiscreteState => "discrete-state",
            IntDvKind::Count => "count",
        }
    }

    fn unit(self) -> &'static str {
        match self {
            IntDvKind::DiscreteState => "state index",
            IntDvKind::Count => "count",
        }
    }

    /// Exclusive upper bound on the rounded DV (values the cast cannot represent).
    /// `type::MAX as f64 + 1.0` is exact on 32- and 64-bit: either the `+1` lands
    /// on the next integer or (`usize::MAX` → `2^64`) is absorbed, so `MAX` itself
    /// is accepted and only overflow rejected.
    fn exclusive_max(self) -> f64 {
        match self {
            IntDvKind::DiscreteState => usize::MAX as f64 + 1.0,
            IntDvKind::Count => u32::MAX as f64 + 1.0,
        }
    }

    /// Human-readable valid-range suffix for the out-of-range message; empty for
    /// the state index (its `usize::MAX` bound is not a meaningful domain limit).
    fn range_hint(self) -> &'static str {
        match self {
            IntDvKind::DiscreteState => "",
            IntDvKind::Count => " (0..=4294967295)",
        }
    }
}

/// Validate a non-Gaussian integer-coded DV and return its rounded magnitude.
/// Rejects non-finite, fractional, negative and cast-overflowing DVs (§8.1, #192)
/// that a raw `as usize`/`as u32` cast would silently mis-record. Missing DVs are
/// skipped by the caller as MDV=1 (#258).
fn checked_integer_dv(
    dv: f64, kind: IntDvKind, id: &str, cmt: usize, time: f64,
) -> Result<f64, String> {
    let (label, unit) = (kind.label(), kind.unit());
    if !dv.is_finite() {
        return Err(format!(
            "Subject {id}: {label} endpoint CMT={cmt} has non-finite DV={dv} at \
             TIME={time}; the DV must be a non-negative integer {unit}"
        ));
    }
    let dv_rounded = dv.round();
    if (dv - dv_rounded).abs() > 1e-9 {
        return Err(format!(
            "Subject {id}: {label} endpoint CMT={cmt} has non-integer DV={dv} at \
             TIME={time}; the DV must be a non-negative integer {unit}"
        ));
    }
    if dv_rounded < 0.0 || dv_rounded >= kind.exclusive_max() {
        return Err(format!(
            "Subject {id}: {label} endpoint CMT={cmt} has out-of-range DV={dv} at \
             TIME={time}; the DV must be a non-negative integer {unit}{hint}",
            hint = kind.range_hint()
        ));
    }
    Ok(dv_rounded)
}

/// Covariate-free shorthand for [`read_nonmem_csv_routed`], for unit tests of the
/// discrete-state / count routing.
#[cfg(test)]
pub fn read_nonmem_csv_filtered_routed(
    path: &Path, routing: &ObsRouting,
) -> Result<Population, String> {
    read_nonmem_csv_impl(CsvInput::Path(path), None, &[], &[], None, None, None, routing, &[])
        .map(|(pop, _)| pop)
}

/// The one reader every wrapper delegates to: builds the covariate read set
/// (declared union or the explicit lenient list), adds filter-referenced columns,
/// and calls `read_nonmem_csv_impl`.
///
/// `decls = Some` is the strict `[covariates]` path (validated, returns a
/// [`CovariateTable`]); `None` reads `covariate_columns` leniently (`None` =
/// auto-detect). `routing` carries endpoint routing and the missing-DV policy.
#[allow(clippy::too_many_arguments)]
pub fn read_nonmem_csv_routed(
    path: &Path, covariate_columns: Option<&[&str]>, decls: Option<&[CovariateDecl]>,
    extra_columns: &[String], iov_column: Option<&str>, filter: Option<&SelectionFilter>,
    routing: &ObsRouting, column_map: &[(String, String)],
) -> Result<(Population, Option<CovariateTable>), String> {
    read_nonmem_csv_routed_from(
        CsvInput::Path(path),
        covariate_columns,
        decls,
        extra_columns,
        iov_column,
        filter,
        routing,
        column_map,
    )
}

/// Where the CSV reader takes its bytes from: a file it opens itself, or bytes a
/// caller already read (#2140), so the population and the `data_hash` stamped
/// beside it can describe the same read of the file.
#[derive(Clone, Copy)]
pub enum CsvInput<'a> {
    Path(&'a Path),
    Bytes(&'a [u8]),
}

/// [`read_nonmem_csv_routed`] over a [`CsvInput`]; the one body both spellings
/// share, so a read of bytes and a read of the file holding them agree.
#[allow(clippy::too_many_arguments)]
pub fn read_nonmem_csv_routed_from(
    input: CsvInput<'_>, covariate_columns: Option<&[&str]>, decls: Option<&[CovariateDecl]>,
    extra_columns: &[String], iov_column: Option<&str>, filter: Option<&SelectionFilter>,
    routing: &ObsRouting, column_map: &[(String, String)],
) -> Result<(Population, Option<CovariateTable>), String> {
    // Declared covariates first (table column order); else the explicit list or
    // `None` for auto-detect. `read_nonmem_csv_impl` adds the filter's columns once
    // it has resolved them against the headers (#3493).
    let cols: Option<Vec<String>> = match decls {
        Some(d) => Some(declared_union(d, extra_columns)),
        // An explicit list is read as list ∪ extras (#1936): a model-aware caller's
        // extras are columns the model reads, which a narrower list must not drop.
        None => covariate_columns.map(|cols| {
            let base: Vec<String> = cols.iter().map(|s| s.to_string()).collect();
            union_exact(base, extra_columns)
        }),
    };
    let cols_ref: Option<Vec<&str>> = cols.as_ref().map(|v| v.iter().map(|s| s.as_str()).collect());
    let exact = exact_case_extras(
        // The declared branch ignores the caller's list, so it exempts nothing there.
        covariate_columns.filter(|_| decls.is_none()),
        extra_columns,
    );
    read_nonmem_csv_impl(
        input,
        cols_ref.as_deref(),
        extra_columns,
        &exact,
        iov_column,
        decls,
        filter,
        routing,
        column_map,
    )
}

/// The model extras that must bind a header by exact case (#1946): `extra_columns`
/// entries not named in the caller's list. A column the model references binds
/// only the header it spells exactly, so a case-differing reference stays unread
/// (`check_covariates` reports it). A filter's columns join the read set as the
/// headers they resolve to (`SelectionFilter::resolve`, #3493), so they need no
/// exemption here. Inert
/// on the auto-detect path. On the `[covariates]` path the extras are the
/// referenced-but-*undeclared* columns, so no declared name is among them, and the
/// caller passes `None` for `covariate_columns` (declarations take precedence).
fn exact_case_extras(covariate_columns: Option<&[&str]>, extra_columns: &[String]) -> Vec<String> {
    extra_columns
        .iter()
        .filter(|e| !covariate_columns.is_some_and(|l| l.iter().any(|c| c == *e)))
        .cloned()
        .collect()
}

/// Shared CSV reader. `table_decls = Some` builds a [`CovariateTable`] over those
/// declared (strictly numeric) covariates; `covariate_columns` (a superset) is
/// read leniently. `None` on both is the auto-detect [`read_nonmem_csv`] path.
///
/// `auto_extras`: on auto-detect, columns the model reads that detection would
/// skip (role / `iov_column`, #1936), matched exactly. `exact_extras`: listed
/// names that must match a header by exact case (see [`exact_case_extras`]).
/// Whether the likelihood scores any of `subject`'s rows: a Gaussian observation, a
/// non-Markov endpoint record, or a Markov chain (CMT in `markov`) of two records or more.
/// A chain scores transitions, so one record scores nothing (`markov/dtmm.rs`,
/// `markov/endpoint.rs`), unlike `Subject::n_scored_rows`, which counts it (#3207).
fn scores_a_row(subject: &Subject, markov: &HashSet<usize>) -> bool {
    let on =
        |r: &ObsRecord, c: usize| matches!(r, ObsRecord::DiscreteState { cmt, .. } if *cmt == c);
    let records = &subject.obs_records;
    !subject.observations.is_empty()
        || records.iter().any(|r| !markov.iter().any(|&c| on(r, c)))
        || markov.iter().any(|&c| records.iter().filter(|r| on(r, c)).count() >= 2)
}

/// Which header a name reads, by `columns::column_match` over `headers` (#3529).
fn header_match<'h>(headers: &'h [String], name: &str) -> ColumnMatch<'h, usize> {
    column_match(headers.iter().enumerate().map(|(i, h)| (h.as_str(), i)), name)
}

/// `routing`: per-CMT endpoint routing, validated for disjointness up front.
fn read_nonmem_csv_impl(
    input: CsvInput<'_>, covariate_columns: Option<&[&str]>, auto_extras: &[String],
    exact_extras: &[String], iov_column: Option<&str>, table_decls: Option<&[CovariateDecl]>,
    filter: Option<&SelectionFilter>, routing: &ObsRouting, column_map: &[(String, String)],
) -> Result<(Population, Option<CovariateTable>), String> {
    routing.validate()?;
    // `ReaderBuilder::from_path` is `File::open` + `from_reader`, and a csv I/O
    // error displays as the I/O error itself, so opening the file here keeps the
    // message `from_path` gave, byte for byte.
    let source: Box<dyn std::io::Read + '_> = match input {
        CsvInput::Path(path) => {
            Box::new(std::fs::File::open(path).map_err(|e| format!("{ERR_OPEN_CSV}{}", e))?)
        }
        CsvInput::Bytes(bytes) => Box::new(bytes),
    };
    let mut rdr = csv::ReaderBuilder::new().flexible(true).has_headers(true).from_reader(source);

    // Preserve original header casing for covariate names. Standard NONMEM
    // columns are matched case-insensitively so that legacy CSVs (e.g. `Id`,
    // `TIME`) keep working; covariate lookups remain case-sensitive.
    let mut headers: Vec<String> = rdr
        .headers()
        .map_err(|e| format!("Failed to read headers: {}", e))?
        .iter()
        .map(|h| h.trim().to_string())
        .collect();

    // `[data]` column remapping (#730, #742): rename each mapped header to its
    // target, so canonical lookups and covariate auto-detection treat it as that
    // role. The source is a user-written name, so it reads by `column_match`
    // (#3530): the header spelt as written, else the single header it is the
    // all-upper- or all-lower-case spelling of. All lookups resolve against the
    // original headers first, so one mapping cannot shadow another.
    if !column_map.is_empty() {
        let mut planned: Vec<(usize, String)> = Vec::with_capacity(column_map.len());
        for (target, actual) in column_map {
            let idx = match header_match(&headers, actual) {
                ColumnMatch::One(idx) => idx,
                // A mapped header that is absent is a hard error — the mapping would
                // silently do nothing (e.g. TIME would still be reported missing).
                ColumnMatch::None => {
                    return Err(format!(
                        "[data]: mapped column `{actual}` (renamed to `{target}`) not found in \
                         dataset headers: {}{}",
                        headers.join(", "),
                        case_only_hint(headers.iter().map(String::as_str), actual)
                    ));
                }
                ColumnMatch::Ambiguous(names) => {
                    let head = format!("[data]: mapped column `{actual}` (renamed to `{target}`)");
                    return Err(format!(
                        "{ERR_DATA_AMBIGUOUS_COLUMN}: {}.",
                        ambiguous_column_message(&head, "data columns", &names)
                    ));
                }
            };
            // Reject clobbering the IOV occasion column: renaming it would make
            // the later `iov_column` lookup fail with a misleading "not found".
            // Compared by the header each name resolves to (#3529), not by name.
            // An `iov_column` two headers match by case alone counts both as it:
            // renaming one would leave the other to read as the occasion column.
            if let Some(iov) = iov_column {
                let clobbers = match header_match(&headers, iov) {
                    ColumnMatch::One(iov_idx) => iov_idx == idx,
                    ColumnMatch::Ambiguous(names) => names.contains(&headers[idx].as_str()),
                    ColumnMatch::None => false,
                };
                if clobbers {
                    return Err(format!(
                        "[data]: mapped column `{actual}` (renamed to `{target}`) is also the \
                         iov_column `{iov}`"
                    ));
                }
            }
            planned.push((idx, target.clone()));
        }
        // A column being renamed *away* frees its old name — the raw `dv` column
        // renamed to `ODV` no longer collides with a `DV = lndv` mapping (#742).
        // So a target may collide only with a *surviving* (non-source) header.
        // An existence test over every header, in any case (#3530): stopping at the
        // first case match let a source `WT` ahead of a surviving `wt` hide it, so
        // the header order decided whether `WT = Bw` was refused.
        let sources: std::collections::HashSet<usize> = planned.iter().map(|(i, _)| *i).collect();
        for (_, target) in &planned {
            // The header being renamed is itself a source, so it is skipped too.
            let survivor = headers
                .iter()
                .enumerate()
                .find(|&(o, h)| !sources.contains(&o) && h.eq_ignore_ascii_case(target));
            if let Some((_, other)) = survivor {
                return Err(format!(
                    "[data]: renaming to `{target}` collides — the dataset already has a `{other}` \
                     column"
                ));
            }
        }
        for (idx, name) in planned {
            headers[idx] = name;
        }
    }

    // Every filter column read as the header it resolves to (#3493), from here on.
    let resolved_filter = filter.map(|f| f.resolve(&headers)).transpose()?;
    let filter = resolved_filter.as_ref();

    let col_idx_cs = |name: &str| -> Option<usize> { headers.iter().position(|h| h == name) };

    let id_col = record_column(&headers, "ID")?.ok_or("Missing ID column")?;
    let time_col = record_column(&headers, "TIME")?.ok_or("Missing TIME column")?;
    let dv_col = record_column(&headers, "DV")?.ok_or("Missing DV column")?;
    let evid_col = record_column(&headers, "EVID")?;
    let amt_col = record_column(&headers, "AMT")?;
    let cmt_col = record_column(&headers, "CMT")?;
    let rate_col = record_column(&headers, "RATE")?;
    let mdv_col = record_column(&headers, "MDV")?;
    let ii_col = record_column(&headers, "II")?;
    let ss_col = record_column(&headers, "SS")?;
    let cens_col = record_column(&headers, "CENS")?;
    let addl_col = record_column(&headers, "ADDL")?;
    // TENTRY column: left-truncation / delayed-entry time for TTE rows.
    // Absent in Gaussian-only datasets; only read for `routing.tte` (Event) rows.
    let tentry_col = record_column(&headers, "TENTRY")?;
    // L2 column: NONMEM level-2 grouping id. Records sharing an L2 value form one
    // correlated observation unit (`block_sigma` cross covariance). Optional.
    let l2_col = record_column(&headers, "L2")?;
    let fremtype_col = record_column(&headers, "FREMTYPE")?;

    // IOV occasion column: a user-written name, so it reads by `column_match`
    // (#3529): the header spelt as written, else the single header it is the
    // all-upper- or all-lower-case spelling of.
    let occ_col: Option<usize> = match iov_column {
        None => None,
        Some(iov) => match header_match(&headers, iov) {
            ColumnMatch::One(idx) => Some(idx),
            ColumnMatch::None => {
                return Err(format!(
                    "iov_column '{iov}' not found in dataset headers{}",
                    case_only_hint(headers.iter().map(String::as_str), iov)
                ));
            }
            ColumnMatch::Ambiguous(names) => {
                let head = format!("iov_column `{iov}`");
                return Err(format!(
                    "{ERR_DATA_AMBIGUOUS_COLUMN}: {}.",
                    ambiguous_column_message(&head, "data columns", &names)
                ));
            }
        },
    };

    let is_standard = |h: &str| {
        RECORD_COLUMNS.iter().any(|s| h.eq_ignore_ascii_case(s))
            || occ_col.map_or(false, |idx| h == headers[idx])
    };

    // Identify covariate columns (names preserved in their original case).
    let cov_names: Vec<String> = match covariate_columns {
        Some(cols) => cols.iter().map(|c| c.to_string()).collect(),
        None => headers
            .iter()
            // Header order; a referenced role / `iov_column` header joins the
            // set in place, so no column can appear twice (#1936).
            .filter(|h| !is_standard(h) || auto_extras.iter().any(|e| e == *h))
            .cloned()
            .collect(),
    };
    let mut cov_indices: Vec<(String, usize)> = Vec::with_capacity(cov_names.len());
    for name in &cov_names {
        // A listed name reads by `column_match` (#3531): the header spelt as
        // written, else the single header it is the all-upper- or all-lower-case
        // spelling of, never the first case match in header order. Model extras
        // the caller did not name stay exact (#1946), and so do declared
        // `[covariates]` names: the strict table check below refuses one not spelt
        // as a header (`ERR_COV_MISSING_COLUMNS`), whatever its case twins. A
        // listed name no header resolves is dropped.
        let exact_only = exact_extras.iter().any(|e| e == name)
            || table_decls.is_some_and(|d| d.iter().any(|d| d.name == *name));
        let idx = if exact_only {
            col_idx_cs(name)
        } else {
            match header_match(&headers, name) {
                ColumnMatch::One(idx) => Some(idx),
                ColumnMatch::None => None,
                ColumnMatch::Ambiguous(names) => {
                    let head = format!("covariate column `{name}`");
                    return Err(format!(
                        "{ERR_DATA_AMBIGUOUS_COLUMN}: {}.",
                        ambiguous_column_message(&head, "data columns", &names)
                    ));
                }
            }
        };
        // Store the actual header name.
        if let Some(idx) = idx {
            cov_indices.push((headers[idx].clone(), idx));
        }
    }
    // A listed read set also reads every header a filter column resolved to, so a
    // filter on an undeclared column still fires. Deduplicated by header index: a
    // declared `WT` bound to header `wt` is not read twice. (Auto-detect already
    // reads every non-record header.)
    if let (Some(_), Some(f)) = (covariate_columns, filter) {
        for c in f.referenced_covariate_columns() {
            if let Some(idx) = col_idx_cs(&c) {
                if !cov_indices.iter().any(|(_, i)| *i == idx) {
                    cov_indices.push((c, idx));
                }
            }
        }
    }

    // A filter on a covariate column absent from the data can never fire (often a
    // typo, e.g. `ignore = Coment`); collect those names and warn once below, per key:
    // a clause that never fires excludes nothing under `ignore` and every record under
    // `accept` (#1492).
    // A resolved column is a header, so a read still not spelt as one matched none.
    let absent_in = |clauses: &[FilterClause]| -> Vec<String> {
        let mut cols = covariate_columns_of(clauses.iter());
        cols.retain(|c| col_idx_cs(c).is_none());
        cols
    };
    let (absent_ignore, absent_accept) =
        filter.map_or_else(Default::default, |f| (absent_in(&f.ignore), absent_in(&f.accept)));

    // Optional covariate table over the *declared* covariates. Every declared
    // column must exist — otherwise it would silently vanish and evaluate to
    // nothing — so resolve indices up front and fail loudly on any miss.
    let table_indices: Vec<(String, usize)> = if let Some(decls) = table_decls {
        let missing: Vec<&str> = decls
            .iter()
            .filter(|d| col_idx_cs(&d.name).is_none())
            .map(|d| d.name.as_str())
            .collect();
        if !missing.is_empty() {
            return Err(format!(
                "{ERR_COV_MISSING_COLUMNS} (case-sensitive): {}. Available columns: {}.",
                missing.join(", "),
                headers.join(", ")
            ));
        }
        decls.iter().map(|d| (d.name.clone(), col_idx_cs(&d.name).unwrap())).collect()
    } else {
        Vec::new()
    };

    // Covariate table: one row per input record, in file order. Only built when
    // declarations were supplied (authoritative `[covariates]` path).
    let build_table = table_decls.is_some();
    let mut table_rows: Vec<CovariateRow> = Vec::new();

    // Parse rows grouped by ID
    let mut rows_by_id: Vec<(String, Vec<Vec<String>>)> = Vec::new();
    let mut current_id = String::new();

    for result in rdr.records() {
        let record = result.map_err(|e| format!("CSV parse error: {}", e))?;
        let fields: Vec<String> = record.iter().map(|f| f.trim().to_string()).collect();

        let id = fields.get(id_col).cloned().unwrap_or_default();

        if build_table {
            // The table echoes every input record, including filter-removed ones the
            // reader never checks (#1501): an unreadable `TIME` is echoed as `NaN`;
            // an unreadable `EVID` as `effective_evid`'s fallback, 0.
            let time = if unreadable_cell(&fields, Some(time_col), &TIME_CELL).is_some() {
                f64::NAN
            } else {
                parse_f64(fields.get(time_col).map(|s| s.as_str()).unwrap_or("0"))
            };
            // Mirror `parse_subject`'s EVID computation (incl. AMT-based dose
            // inference when EVID is absent) so the table's EVID agrees with how
            // each row was classified. #262
            let evid = effective_evid(&fields, evid_col, amt_col);
            let mut values = Vec::with_capacity(table_indices.len());
            for (name, idx) in &table_indices {
                let cell = fields.get(*idx).map(|s| s.as_str()).unwrap_or("");
                if is_missing_cell(cell) {
                    values.push(f64::NAN);
                } else {
                    match cell.trim().parse::<f64>() {
                        Ok(v) => values.push(v),
                        Err(_) => {
                            return Err(format!(
                                "{ERR_COV_NON_NUMERIC} '{}' for covariate '{}' (ID {}, TIME {}). \
                                 Covariates must be numerically coded — encode categoricals as \
                                 integer levels.",
                                cell.trim(),
                                name,
                                id,
                                time
                            ));
                        }
                    }
                }
            }
            // `used` is cleared below for records the selection filter removes.
            table_rows.push(CovariateRow { id: id.clone(), time, evid, values, used: true });
        }

        if id != current_id {
            current_id = id.clone();
            rows_by_id.push((id, Vec::new()));
        }
        rows_by_id.last_mut().unwrap().1.push(fields);
    }

    if let Some(f) = filter {
        f.check_numeric_ids(rows_by_id.iter().map(|(id, _)| id.as_str()))?;
    }

    // Build subjects, applying selection filter if present.
    let mut subjects = Vec::new();
    let mut total_occ_failures: usize = 0;
    let mut total_missing_dv: usize = 0;
    // Rows whose compartment the reader chose, summed across subjects (#1009).
    let mut total_cmt_defaults = CmtDefaults::default();
    // Rows dropped despite a nonzero AMT, summed across subjects (#262).
    let mut total_amt_ignored: usize = 0;
    let mut subjects_with_amt_ignored: usize = 0;
    let mut population_warnings: Vec<String> = Vec::new();
    let mut absent = absent_ignore.clone();
    absent.extend(absent_accept.iter().filter(|c| !absent_ignore.contains(c)).cloned());
    if !absent.is_empty() {
        let mut effects = String::new();
        for (cols, key, what) in
            [(&absent_ignore, "ignore", "nothing"), (&absent_accept, "accept", "every record")]
        {
            if !cols.is_empty() {
                let cols = cols.join(", ");
                effects += &format!(
                    " The `{key}` conditions on {cols} never match, so they exclude {what}."
                );
            }
        }
        population_warnings.push(format!(
            "W_FILTER_COLUMN_ABSENT: data-selection filter references column(s) not found in the \
             data: {}.{effects} Check for a typo in the column name. Available columns: {}.",
            absent.join(", "),
            headers.join(", ")
        ));
    }
    let n_records_total: usize = rows_by_id.iter().map(|(_, rows)| rows.len()).sum();
    let mut excl_summary = ExclusionSummary { n_records_total, ..Default::default() };
    // Union across subjects, sorted and deduplicated by the set; assigned once after
    // the loop rather than pushed into the summary's `Vec` per subject.
    let mut excl_obs_cmts_all: std::collections::BTreeSet<usize> =
        std::collections::BTreeSet::new();
    // Position in `table_rows` of each subject's first record: `rows_by_id` groups
    // consecutive records in file order, the order the table was built in.
    let mut table_offset: usize = 0;
    for (id, rows) in &rows_by_id {
        let first_row = table_offset;
        table_offset += rows.len();
        let (
            subject,
            occ_failures,
            missing_dv,
            subj_excl,
            subj_warnings,
            amt_ignored,
            subj_cmt_defaults,
        ) = parse_subject(
            id,
            rows,
            time_col,
            dv_col,
            evid_col,
            amt_col,
            cmt_col,
            rate_col,
            mdv_col,
            ii_col,
            ss_col,
            cens_col,
            occ_col,
            addl_col,
            fremtype_col,
            l2_col,
            &cov_indices,
            filter,
            routing,
            tentry_col,
            first_row,
        )?;
        total_occ_failures += occ_failures;
        total_missing_dv += missing_dv;
        total_cmt_defaults.absorb(subj_cmt_defaults);
        total_amt_ignored += amt_ignored;
        if amt_ignored > 0 {
            subjects_with_amt_ignored += 1;
        }
        population_warnings.extend(subj_warnings);

        // Accumulate filter statistics.
        excl_summary.n_obs_excluded += subj_excl.n_obs_excluded;
        excl_obs_cmts_all.extend(subj_excl.obs_cmts.iter().copied());
        excl_summary.n_dose_excluded += subj_excl.n_dose_excluded;
        excl_summary.n_other_excluded += subj_excl.n_other_excluded;
        for src in subj_excl.fired {
            if !excl_summary.fired_ignore.contains(&src)
                && !excl_summary.fired_accept.contains(&src)
            {
                if src.starts_with("accept:") {
                    excl_summary.fired_accept.push(src);
                } else {
                    excl_summary.fired_ignore.push(src);
                }
            }
        }

        // Warn about pathological partial exclusions. Collected into
        // `population_warnings` (not printed) per the warning convention —
        // they surface via `FitResult.warnings`.
        let has_doses = !subject.doses.is_empty();
        // Rows: Gaussian observations and endpoint records (binary, TTE, count, state). Whether
        // any of them is scored (a lone Markov record is not) is `scores_a_row`'s question.
        let has_obs = subject.n_scored_rows() > 0;
        let excluded_doses = subj_excl.n_dose_excluded > 0;
        let excluded_obs = subj_excl.n_obs_excluded > 0;

        if excluded_doses && !has_doses && has_obs {
            population_warnings.push(format!(
                "subject {id}: all dose records were excluded by [data_selection] but \
                 observations remain — predictions will be undefined."
            ));
        }
        if excluded_obs && !scores_a_row(&subject, &routing.markov) && has_doses {
            population_warnings.push(format!(
                "subject {id}: all observation records were excluded by [data_selection] but \
                 dose records remain — subject contributes nothing to the likelihood."
            ));
        }

        // Drop a subject as "excluded by data selection" only when the filter
        // removed at least one of its records and left it empty (no doses, no
        // observations, no endpoint records, #3148); subjects empty for other
        // reasons (only EVID=2/3) are kept as before.
        let had_exclusions =
            subj_excl.n_obs_excluded + subj_excl.n_dose_excluded + subj_excl.n_other_excluded > 0;
        let subject_dropped = had_exclusions && subject.doses.is_empty() && !has_obs;
        if build_table {
            let table = &mut table_rows[first_row..table_offset];
            if subject_dropped {
                table.iter_mut().for_each(|r| r.used = false);
            } else {
                subj_excl.rows.iter().for_each(|&i| table[i].used = false);
            }
        }
        if subject_dropped {
            // Subject entirely excluded by the filter — do not add to the list.
            excl_summary.excluded_subject_ids.push(id.clone());
            continue;
        }
        subjects.push(subject);
    }

    // Hard error (#753): dose rows but no `AMT` column, so every dose has
    // `amt = 0` and the fit would silently pin every parameter. Usually the
    // amount column has another name (e.g. `DOSE`). Dose-free models (#262) and
    // TTE never trip this.
    if amt_col.is_none() && subjects.iter().any(|s| !s.doses.is_empty()) {
        return Err(
            "E_DOSE_NO_AMT: the dataset has dose records (EVID=1/4) but no `AMT` column, so \
             every dose amount is zero and the fit would run with no drug in the system. If the \
             amount column has a different name (e.g. `DOSE`), rename it to `AMT` in the CSV \
             header or via a rename in the [data] block."
                .to_string(),
        );
    }

    // Accumulate OCC warning into population_warnings (surfaced via FitResult.warnings).
    if let Some(name) = iov_column {
        if total_occ_failures > 0 {
            population_warnings.push(format!(
                "W_IOV_OCC_MISSING: {} row(s) had missing or unparseable values in \
                 iov_column '{}'; these rows were assigned occasion=0 and may be grouped \
                 with valid occ=0 rows. Consider cleaning the dataset.",
                total_occ_failures, name
            ));
        }
    }

    // Missing-DV summary: scored observation rows (EVID=0, MDV=0) whose DV cell
    // was missing. Both readings change the row count relative to a dataset with
    // no missing cells, so both get a summary line — under `Skip` the rows are
    // dropped (issue #258), under `KeepAsDesign` they are kept as extra design
    // points (#957). A simulation run off an *observed* dataset (a VPC, say)
    // silently carries more rows than the fit did without this second line.
    // Surfaced via FitResult.warnings and `ferx check` (data path).
    if total_missing_dv > 0 {
        population_warnings.push(match routing.missing_dv {
            MissingDvPolicy::Skip => format!(
                "W_MISSING_DV: {} observation row(s) (EVID=0) had a missing DV (`.`/`NA`/blank) \
                 but were not marked MDV=1; they were skipped (not scored as DV=0) and read as \
                 MDV=1 rows, which are kept as records. Setting MDV=1 on intentionally-missing \
                 observations silences this. Otherwise, check for data errors.",
                total_missing_dv
            ),
            MissingDvPolicy::KeepAsDesign => format!(
                "W_DESIGN_DV: {} observation row(s) (EVID=0) had a missing DV (`.`/`NA`/blank) \
                 and were kept as design points to simulate at. A fit of the same dataset would \
                 skip these rows (W_MISSING_DV), so the simulated dataset has more rows than the \
                 fitted one. Set MDV=1 on rows that are not sampling times.",
                total_missing_dv
            ),
        });
    }

    // Compartment-defaulting summary (#1009). The reader is model-blind, so it
    // reports only *how many* rows it had to choose a compartment for; whether
    // choosing was ambiguous depends on how many states the model addresses, and
    // that call belongs to `reader_warning_suppressed`, which `fit()` and
    // `ferx check` share. Counted rows are post-filter and post-missing-DV, so
    // the numbers match the rows the fit actually uses.
    if total_cmt_defaults.any() {
        let CmtDefaults {
            n_dose,
            n_dose_events,
            n_obs,
            n_filtered,
            n_missing_cell,
            n_unparseable_cell,
            // Both are the business of `example_list`, which owns the quoting and
            // the "was anything withheld" decision; destructured exhaustively so a
            // field added to `CmtDefaults` has to be answered for here.
            examples: _,
            examples_capped: _,
        } = &total_cmt_defaults;
        // An `ADDL` row is one cell to fix but many doses delivered, so name both
        // when they differ — the row count alone understates how much drug went to
        // the guessed compartment (`ADDL = 30` reads as "1 dose row").
        let expanded = if n_dose_events > n_dose {
            format!(" ({n_dose_events} doses after ADDL expansion)")
        } else {
            String::new()
        };
        // With no column there is no cell to blame, so the cause is the header
        // itself; the per-row counters cannot tell an absent column from a column
        // of missing cells, which is why this reads `cmt_col` directly. A row
        // *shorter* than the header is a missing cell, not an absent column — see
        // `resolve_row_cmt`.
        let cause = if cmt_col.is_none() {
            "the dataset has no CMT column".to_string()
        } else {
            let mut parts: Vec<String> = Vec::new();
            if *n_missing_cell > 0 {
                parts.push(format!(
                    "{n_missing_cell} row(s) had a missing CMT cell (`.`/blank/`NA`)"
                ));
            }
            if *n_unparseable_cell > 0 {
                parts.push(format!(
                    "{n_unparseable_cell} row(s) had a CMT cell that is not a compartment index ({})",
                    total_cmt_defaults.example_list()
                ));
            }
            parts.join(" and ")
        };
        // Filter-deleted rows are named separately: they are not in the fit at all.
        // Silent when no `[data_selection]` rule reads CMT.
        let filtered = if *n_filtered > 0 {
            format!(
                ", and {n_filtered} {CMT_FILTER_DELETED_MARKER} — had the compartment been \
                 written out, those rows would have been kept"
            )
        } else {
            String::new()
        };
        population_warnings.push(format!(
            "W_CMT_DEFAULTED: {cause}, so {n_dose} dose row(s){expanded} and {n_obs} observation \
             row(s) were assigned compartment 1{filtered}. Wherever CMT selects something this is a guess \
             rather than a default, and a wrong guess changes the numbers with no error: which \
             compartment a dose lands in (an `[odes]` model with several states, or a `pk` model \
             whose CMT=2 is a real target — an oral model's central bolus, a multi-compartment \
             model's peripheral), and which readout, scale or error model an observation uses. \
             Give the dataset a 1-based CMT column ordered like the model's compartments, or map \
             an existing header onto it with `CMT = <header>` in the [data] block. Writing CMT=1 \
             explicitly on every row silences this."
        ));
    }

    // Dose-coverage warnings (#262). Most specific wins: W_AMT_NOT_DOSED for
    // dropped AMT, else the generic W_NO_DOSES backstop.
    if total_amt_ignored > 0 {
        population_warnings.push(format!(
            "W_AMT_NOT_DOSED: {} record(s) across {} subject(s) carry AMT != 0 but were not \
             treated as dose events (EVID is not 1 or 4); their AMT was ignored. If the dataset \
             has no EVID column, a dose row must carry a nonzero AMT to be inferred as a dose; \
             otherwise code dose rows as EVID=1 (or EVID=4).",
            total_amt_ignored, subjects_with_amt_ignored
        ));
    } else if subjects.iter().all(|s| s.doses.is_empty()) {
        // Zero dose events: warn only with scored observations and no non-Gaussian
        // observations (TTE / discrete / count endpoints legitimately have no doses).
        let total_scored_obs: usize = subjects.iter().map(|s| s.observations.len()).sum();
        let any_nongaussian_obs = subjects.iter().any(|s| !s.obs_records.is_empty());
        if total_scored_obs > 0 && !any_nongaussian_obs {
            population_warnings.push(format!(
                "W_NO_DOSES: parsed zero dose events across all {} subject(s) although scored \
                 observations are present. If this is a PK model, check that the dataset has an \
                 AMT column with EVID=1/4 dose rows (or a nonzero AMT when EVID is absent).",
                subjects.len()
            ));
        }
    }

    // All-zero-dose warning (#753): an `AMT` column exists but every dose amount is
    // zero — a flat objective like `E_DOSE_NO_AMT`, but only a warning since the
    // column is present. Fires only when a dose event exists.
    if amt_col.is_some() {
        let any_dose = subjects.iter().any(|s| !s.doses.is_empty());
        let all_zero = subjects.iter().all(|s| s.doses.iter().all(|d| d.amt == 0.0));
        if any_dose && all_zero {
            population_warnings.push(
                "W_ALL_DOSES_ZERO: every dose record has AMT = 0, so no drug enters the system \
                 and the objective is flat (parameters will not move from their initial values). \
                 Check the `AMT` column values and scaling."
                    .to_string(),
            );
        }
    }

    excl_summary.obs_cmts_excluded = excl_obs_cmts_all.into_iter().collect();
    let exclusions = if filter.is_some() { Some(excl_summary) } else { None };

    let table = if let Some(decls) = table_decls {
        // `table_indices` (and hence each row's `values`) is in declaration
        // order, so names/kinds taken from `decls` stay aligned.
        Some(CovariateTable {
            names: decls.iter().map(|d| d.name.clone()).collect(),
            kinds: decls.iter().map(|d| d.kind).collect(),
            rows: table_rows,
        })
    } else {
        None
    };

    // Report only columns that exist in the data: an absent requested column must
    // fail `check_covariates` with E_MISSING_COVARIATE, not run at 0.0.
    let existing_cov_names: Vec<String> = cov_indices.iter().map(|(n, _)| n.clone()).collect();

    // A column with no finite value for some subjects is stored as `NaN`; report
    // it once per covariate. Not every relation propagates `NaN` (`log`, `min`,
    // comparisons stay finite), so this may be the only sign (#2041).
    let mut population_warnings = population_warnings;
    // Only for a column the model reads (#2599): on a model-aware read an unread
    // column with gaps is not a problem, and the warning's claim would be false.
    for name in existing_cov_names.iter().filter(|n| routing.warns_missing_covariate(n, filter)) {
        let missing: Vec<&str> = subjects
            .iter()
            .filter(|s| s.covariates.get(name).is_some_and(|v| v.is_nan()))
            .map(|s| s.id.as_str())
            .collect();
        if missing.is_empty() {
            continue;
        }
        population_warnings.push(covariate_missing_warning(name, &missing, subjects.len()));
    }

    Ok((
        Population {
            subjects,
            covariate_names: existing_cov_names,
            dv_column: "dv".to_string(),
            input_columns: headers,
            exclusions,
            warnings: population_warnings,
        },
        table,
    ))
}

/// The `W_COVARIATE_MISSING` warning for covariate `name`, which has no finite
/// value for the subjects `missing` out of `n_subjects`. At most five IDs are
/// listed; a longer list ends in `...`.
pub fn covariate_missing_warning(name: &str, missing: &[&str], n_subjects: usize) -> String {
    format!(
        "W_COVARIATE_MISSING: covariate {name} has no value for {} of {n_subjects} subjects \
         ({}{}), so it is NaN for them. A relation that reads it is then NaN, which makes \
         the objective non-finite, or, through `log`, `sqrt`, `min`, `max` or a comparison, \
         a finite value with no further warning. Impute the column, exclude the subjects, \
         or guard the relation with `present({name})`.",
        missing.len(),
        missing[..missing.len().min(5)].join(", "),
        if missing.len() > 5 { ", ..." } else { "" },
    )
}

/// A numeric cell, with every missing spelling (`.`, blank, `NA`, `NaN`) read as
/// `0.0` (#1501). A non-number also reads as `0.0`; callers that read the column
/// reject it first (`unreadable_cell`).
fn parse_f64(s: &str) -> f64 {
    if is_missing_cell(s) {
        return 0.0;
    }
    s.trim().parse::<f64>().unwrap_or(0.0)
}

/// Parse a numeric cell for the data-selection filter, mapping missing cells to
/// `NaN` so a condition on a missing value never matches (`ignore = DV < 0.001`
/// skips dose rows with `DV = .`).
fn parse_f64_or_nan(s: &str) -> f64 {
    let t = s.trim();
    if is_missing_cell(t) {
        f64::NAN
    } else {
        t.parse::<f64>().unwrap_or(f64::NAN)
    }
}

/// Parse an `L2` grouping-id cell: an integer or a float-formatted integer
/// (`"10.0"`, pandas exports, #830). A fractional, out-of-range, blank or
/// unparseable value means "ungrouped" (`None`) rather than being rounded into a
/// group.
fn parse_l2_id(s: &str) -> Option<i64> {
    let t = s.trim();
    if is_missing_cell(t) {
        return None;
    }
    if let Ok(i) = t.parse::<i64>() {
        return Some(i);
    }
    let f = parse_float_formatted_integer(t)?;
    if f >= i64::MIN as f64 && f <= i64::MAX as f64 {
        Some(f as i64)
    } else {
        None
    }
}

/// A whole number written with a fractional part (`"10.0"`, `"2e0"`), as pandas
/// does once an integer column has a blank. Shared by [`parse_l2_id`] (#830) and
/// [`parse_cmt_cell`] (#1009); each caller applies its own range and sign policy.
/// `None` for a fractional value, an infinity, or a non-number.
fn parse_float_formatted_integer(t: &str) -> Option<f64> {
    let f = t.parse::<f64>().ok()?;
    (f.is_finite() && f.fract() == 0.0).then_some(f)
}

/// A cell of an integer-typed column, classified, so every integer column reads
/// `"1.0"` as 1 rather than 0 (#1496). What each class means stays with the caller.
#[derive(Debug, Clone, Copy, PartialEq)]
enum WholeCell {
    /// A whole number, however it was spelled: `"1"`, `"+1"`, `"1.0"`, `"1e0"`,
    /// `"-0.0"`.
    Value(f64),
    /// Blank / `.` / `NA` / `NaN` — the NONMEM missing spellings.
    Missing,
    /// Present, but not a whole number: `"1.5"`, `"inf"`, `"abc"`.
    NotWhole,
}

/// Classify a cell of an integer-typed column. Range, sign, and the value a
/// `Missing` or `NotWhole` cell stands for are each caller's own policy, as
/// [`parse_float_formatted_integer`] prescribes.
fn parse_whole_number_cell(s: &str) -> WholeCell {
    let t = s.trim();
    if is_missing_cell(t) {
        return WholeCell::Missing;
    }
    parse_float_formatted_integer(t).map_or(WholeCell::NotWhole, WholeCell::Value)
}

/// Read a cell of an unsigned integer column (`EVID`, `MDV`, `ADDL`, occasion,
/// filter-context `SS`, `FREMTYPE`) as a `T`. The integer parse runs first (no
/// `f64` rounding past 2^53); only a rejected cell may still read as a whole number
/// in range (#1496). `None` for missing, fractional, negative (incl. `"-0"`) or
/// out-of-range cells.
fn parse_unsigned_cell<T: std::str::FromStr + TryFrom<u64>>(s: &str) -> Option<T> {
    let t = s.trim();
    if let Ok(n) = t.parse::<T>() {
        return Some(n);
    }
    match parse_whole_number_cell(t) {
        // `u64::MAX as f64` rounds up to 2^64, so the strict `<` keeps `f as u64`
        // exact; `try_from` then applies `T`'s own range.
        WholeCell::Value(f) if !f.is_sign_negative() && f < u64::MAX as f64 => {
            T::try_from(f as u64).ok()
        }
        _ => None,
    }
}

/// The compartment a row falls back to when the dataset does not say which one.
/// 1-based; the value all three `CMT` sites already used before #1009 made the
/// fallback visible.
pub const DEFAULT_CMT: usize = 1;

/// At most this many distinct unparseable `CMT` spellings are quoted back in the
/// `W_CMT_DEFAULTED` summary.
const MAX_CMT_EXAMPLES: usize = 3;

/// A `CMT` cell, resolved.
#[derive(Debug, Clone, PartialEq, Eq)]
enum CmtCell {
    /// A 1-based compartment index.
    Value(usize),
    /// Blank / `.` / `NA` / `NaN` — the NONMEM missing spellings.
    Missing,
    /// Present, but not a compartment index (`"-1"`, `"2.5"`, `"x"`).
    Unparseable,
}

/// Parse a `CMT` cell. Accepts an integer literal or a *float-formatted integer*
/// (`"2.0"`), for the same reason [`parse_l2_id`] does (#830): the three `CMT`
/// sites used a bare `parse::<usize>()` that fell through to compartment 1 —
/// silently dosing the wrong compartment rather than failing (#1009).
///
/// A negative, fractional or out-of-range value is `Unparseable` rather than
/// rounded: the caller defaults it *and reports it*, so a mistyped compartment is
/// loud instead of wrong.
///
/// A whole negative number does not get that far on a record that uses it: it is an
/// on/off row or `E_NEGATIVE_CMT` ([`negative_cmt`], #2732).
///
/// Two range traps, both measured, both closed by the guard below rather than by a
/// `contains` range:
///
/// - **`-0`.** `(0.0..=usize::MAX as f64).contains(&-0.0)` is `true`, because IEEE
///   says `-0.0 == 0.0`, and `(-0.0f64) as usize` is `0`. So `-0` used to read as
///   compartment 0 — the *default dose compartment*, silently accepted — while
///   `-1` in the same column was reported. `is_sign_negative()` rejects both alike.
/// - **2^64.** `usize::MAX as f64` rounds *up* to 18446744073709551616.0, so an
///   inclusive range against it admits a value one past the end, which `as usize`
///   then saturates to `usize::MAX`. The strict `<` rejects it. (`f as u64 as f64
///   == f` does **not** close this: the saturated `u64::MAX` rounds back to 2^64
///   and compares equal.)
///
/// That rounding makes the strict `<` reject `usize::MAX` written in float form too
/// — `"18446744073709551615"` is `Value`, `"18446744073709551615.0"` is
/// `Unparseable` — since the literal rounds to the same 2^64. Measured, and left
/// as it is: the two spellings disagree only for a compartment index 1.8e19 past
/// anything a model can declare, and both ends of the disagreement are reported
/// rather than silently defaulted.
fn parse_cmt_cell(s: &str) -> CmtCell {
    let t = s.trim();
    if is_missing_cell(t) {
        return CmtCell::Missing;
    }
    if let Ok(n) = t.parse::<usize>() {
        return CmtCell::Value(n);
    }
    match parse_float_formatted_integer(t) {
        Some(f) if !f.is_sign_negative() && f < usize::MAX as f64 => CmtCell::Value(f as usize),
        _ => CmtCell::Unparseable,
    }
}

/// The compartment a `CMT` cell turns off (`-2`, `-2.0`), if it is a negative compartment
/// number (#2732). `-0` is not one, nor is `-1.5`: those stay [`CmtCell::Unparseable`].
fn negative_cmt(row: &[String], cmt_col: Option<usize>) -> Option<usize> {
    let cell = row.get(cmt_col?)?.trim().strip_prefix('-')?;
    match parse_cmt_cell(cell) {
        CmtCell::Value(n) if n > 0 => Some(n),
        _ => None,
    }
}

/// Put records sharing a `TIME` with a compartment on/off row into file order on
/// the engines' timeline (#2732), by moving them one ULP as #614 and #1810 do (the
/// engines order a tie by kind, `Dose < PkOnly < Obs`). Doses never move here; an
/// on/off row always leaves a dose's `TIME` so `cmt_off_times` can order them by
/// time alone. A non-Gaussian record reads the state as an observation does, and is
/// placed like one (#2568).
///
/// `Err` holds the time of a tie no such move can order: an on/off row between two
/// doses, or between a reset and a dose.
fn order_cmt_toggle_ties(
    toggles: &[crate::types::CmtToggle], doses: &[(f64, usize)], resets: &[f64],
    (obs_times, obs_rec): (&mut [f64], &[usize]),
    (pk_only_times, pk_only_rec): (&mut [f64], &[usize]),
    (records, record_rec): (&mut [crate::types::ObsRecord], &[usize]),
) -> Result<(), f64> {
    #[derive(Clone, Copy)]
    enum Item {
        Dose,
        PkOnly(usize),
        Obs(usize),
        Record(usize),
    }
    let rank = |item: Item| match item {
        Item::Dose => 0,
        Item::PkOnly(_) => 1,
        Item::Obs(_) | Item::Record(_) => 2,
    };
    let is_toggle =
        |item: Item| matches!(item, Item::PkOnly(m) if toggles.iter().any(|c| c.pk_only == m));
    let mut tie_times: Vec<f64> = toggles.iter().map(|c| pk_only_times[c.pk_only]).collect();
    tie_times.sort_by(f64::total_cmp);
    tie_times.dedup();
    for t in tie_times {
        let mut tie: Vec<(usize, Item)> =
            doses.iter().filter(|d| d.0 == t).map(|d| (d.1, Item::Dose)).collect();
        tie.extend(
            (0..pk_only_times.len())
                .filter(|&m| pk_only_times[m] == t)
                .map(|m| (pk_only_rec[m], Item::PkOnly(m))),
        );
        tie.extend(
            (0..obs_times.len()).filter(|&j| obs_times[j] == t).map(|j| (obs_rec[j], Item::Obs(j))),
        );
        tie.extend(
            (0..records.len())
                .filter(|&i| record_time(&records[i]) == t)
                .map(|i| (record_rec[i], Item::Record(i))),
        );
        tie.sort_by_key(|e| e.0);
        let items: Vec<Item> = tie.into_iter().map(|e| e.1).collect();
        let is_dose = |i: &Item| matches!(i, Item::Dose);
        let first_dose = items.iter().position(is_dose);
        let last_dose = items.iter().rposition(is_dose);
        let between = first_dose
            .zip(last_dose)
            .is_some_and(|(a, b)| items[a..b].iter().any(|&i| is_toggle(i)));
        let below_a_reset = resets.contains(&t)
            && first_dose.is_some_and(|a| items[..a].iter().any(|&i| is_toggle(i)));
        if between || below_a_reset {
            return Err(t);
        }
        let mut place = |item: Item, at: f64| match item {
            Item::PkOnly(m) => pk_only_times[m] = at,
            Item::Obs(j) => obs_times[j] = at,
            Item::Record(i) => set_record_time(&mut records[i], at),
            Item::Dose => {}
        };
        // Upward from the last dose, or from the tie's own time without one.
        let (mut at, mut last_rank) = (t, 0);
        for &item in &items[last_dose.map_or(0, |b| b + 1)..] {
            let leaves_dose = last_dose.is_some() && at == t && is_toggle(item);
            if leaves_dose || rank(item) < last_rank {
                at = at.next_up();
            }
            place(item, at);
            last_rank = rank(item);
        }
        // Downward from the first dose, but not past a reset: #614 moves a reset
        // with its observations (#2728), and `below_a_reset` already refused an
        // on/off row at a reset tie.
        if resets.contains(&t) {
            continue;
        }
        let (mut at, mut next_rank) = (t, 0);
        for &item in items[..first_dose.unwrap_or(0)].iter().rev() {
            if at == t || rank(item) > next_rank {
                at = at.next_down();
            }
            place(item, at);
            next_rank = rank(item);
        }
    }
    Ok(())
}

/// Order a tie in which a dose is listed after a record that reads the state (an
/// observation or a non-Gaussian record) but would sort before it on the engines'
/// timeline, which order a tie by kind (`Dose < Obs`) (#2568). The tie splits into
/// groups at each such dose; the last group stays at the tie and each earlier one runs
/// [`RESET_TIE_GAP`] below the next. The groups move **down**, not up, so no dose
/// arrives later than its written `TIME` plus its lagtime: a record written at exactly
/// that arrival still sees it, as in NONMEM (`nonmem_anchor/lagged_tie.ctl`). An
/// `ADDL`-implied dose lands before every co-timed record (#1909), as its parent row
/// precedes them.
///
/// A record listed before **every** co-timed dose goes one ULP below the tie's lowest
/// group: an observation already sits one ULP below the tie (#614), and so does a
/// non-Gaussian record at a tie without a reset (#3593), a pk-only row (#1810) and a
/// reset moved with an observation (#2728). A reset or pk-only row left at the tie moves
/// to the lowest group, where the engines' kind order already placed it. So a dose moves
/// only for a record after the first dose, or for a non-Gaussian record at a reset tie,
/// which opens a group here with the reset. Ties carrying a compartment on/off row are left to
/// `order_cmt_toggle_ties`, and refused when they need a move.
///
/// Returns `(tie time, new engine time)` per moved engine time, for the `$PK` rows of
/// `Subject::reset_period_times`; the tie time itself is among them, so later events
/// keep their offset. `doses` stays ascending: within one time it is in file order (an
/// implied dose at its parent's row).
///
/// `Err` holds a tie whose groups would reach another event of the subject
/// (observation, non-Gaussian record, pk-only row, reset, dose or known infusion end)
/// below the tie, so the move would reorder two events; or a toggle tie that would need
/// a group.
fn order_dose_after_record_ties(
    doses: &mut [DoseEvent], dose_rec: &[usize], skip: &[f64],
    (pk_only_times, reset_times): (&mut [f64], &mut [f64]),
    (obs_times, obs_rec): (&mut [f64], &[usize]),
    (records, record_rec): (&mut [crate::types::ObsRecord], &[usize]),
) -> Result<Vec<(f64, f64)>, TieRefusal> {
    #[derive(Clone, Copy)]
    enum Item {
        Dose(usize),
        Obs(usize),
        Record(usize),
    }
    let mut ties: Vec<f64> = doses.iter().map(|d| d.time).collect();
    ties.dedup();
    // Every event time before any move, for the bounds on how far a group may go.
    let mut events: Vec<f64> = pk_only_times.iter().chain(reset_times.iter()).copied().collect();
    events.extend(doses.iter().map(|d| d.time));
    events.extend(doses.iter().filter(|d| d.duration > 0.0).map(|d| d.time + d.duration));
    events.extend(obs_times.iter());
    events.extend(records.iter().map(record_time));
    events.sort_by(f64::total_cmp);
    let mut moved = Vec::new();
    for t in ties {
        let toggle = skip.contains(&t);
        // (row, item) in file order. An implied dose carries its parent's row, which
        // precedes every record at its time.
        let mut tie: Vec<(usize, Item)> = (0..doses.len())
            .filter(|&k| doses[k].time == t)
            .map(|k| (dose_rec[k], Item::Dose(k)))
            .collect();
        tie.extend(
            (0..obs_times.len()).filter(|&j| obs_times[j] == t).map(|j| (obs_rec[j], Item::Obs(j))),
        );
        tie.extend(
            (0..records.len())
                .filter(|&i| record_time(&records[i]) == t)
                .map(|i| (record_rec[i], Item::Record(i))),
        );
        tie.sort_by_key(|e| e.0);
        // Group of each item: a dose listed after a record that reads the state opens one.
        let mut group = Vec::with_capacity(tie.len());
        let (mut g, mut read_here) = (0usize, false);
        for &(_, item) in &tie {
            if matches!(item, Item::Dose(_)) && read_here {
                g += 1;
                read_here = false;
            }
            read_here |= !matches!(item, Item::Dose(_));
            group.push(g);
        }
        // The on/off pass orders a toggle tie, but cannot place a record between two
        // doses there, and this pass would move a dose away from the off row's place.
        if toggle && g > 0 {
            return Err(TieRefusal::Toggle(t));
        }
        if toggle || g == 0 {
            continue;
        }
        // levels[g] = t, each earlier group the gap below the next, and at least two ULPs
        // (from `TIME` 2^19 the gap rounds to one), so `same_instant` never pairs two groups.
        let mut levels = vec![t; g + 1];
        for i in (0..g).rev() {
            levels[i] = (levels[i + 1] - RESET_TIE_GAP).min(levels[i + 1].next_down().next_down());
        }
        let below = levels[0].next_down();
        // The groups reach down to `below`; refuse when another event lies that close
        // below the tie. Nothing moves above it, and events one ULP below `t` are this
        // tie's own (see the doc).
        let prev = events.iter().copied().rfind(|&u| u < t.next_down());
        if let Some(u) = prev.filter(|&u| u >= below) {
            return Err(TieRefusal::TooClose(t, u, below));
        }
        // What sits one ULP below the tie goes below its lowest group, and a reset or
        // pk-only row at the tie to that group.
        for u in obs_times.iter_mut().chain(pk_only_times.iter_mut()).chain(reset_times.iter_mut())
        {
            if *u == t.next_down() {
                *u = below;
            }
        }
        for u in pk_only_times.iter_mut().chain(reset_times.iter_mut()) {
            if *u == t {
                *u = levels[0];
            }
        }
        for r in records.iter_mut().filter(|r| record_time(r) == t.next_down()) {
            set_record_time(r, below);
        }
        for (&(_, item), &gi) in tie.iter().zip(&group) {
            match item {
                Item::Dose(k) => doses[k].time = levels[gi],
                Item::Obs(j) => obs_times[j] = levels[gi],
                Item::Record(i) => set_record_time(&mut records[i], levels[gi]),
            }
        }
        moved.push((t, below));
        moved.extend(levels.iter().map(|&l| (t, l)));
    }
    debug_assert!(doses.windows(2).all(|w| w[0].time <= w[1].time), "doses out of order");
    Ok(moved)
}

/// Why `order_dose_after_record_ties` refuses a tie, with the tie's engine time.
enum TieRefusal {
    /// Another event, at the second engine time, lies within the span the tie's groups
    /// move below it, down to the third.
    TooClose(f64, f64, f64),
    /// The tie needs a group and holds a compartment on/off row.
    Toggle(f64),
}

/// Whether a record (an observation or a non-Gaussian record) at engine time `t`, on
/// file row `rec`, must read the state just before the doses co-timed with it (#614):
/// some dose at `t` is listed after it, and none that delivers mass before it. A dose
/// of amount 0 without `SS` delivers none, such as the dose an `EVID=4` row with an
/// empty `AMT` adds (#3593); an `SS=1` row resets the system, so it counts at any amount.
fn reads_before_tie_doses(t: f64, rec: usize, doses: &[DoseEvent], dose_rec: &[usize]) -> bool {
    let at_t = |d: usize| doses[d].time == t;
    let later = (0..doses.len()).any(|d| at_t(d) && dose_rec[d] > rec);
    let earlier = (0..doses.len())
        .any(|d| at_t(d) && dose_rec[d] < rec && (doses[d].amt != 0.0 || doses[d].ss));
    later && !earlier
}

/// The engine time of a non-Gaussian record.
fn record_time(r: &crate::types::ObsRecord) -> f64 {
    use crate::types::ObsRecord;
    match r {
        #[cfg(feature = "survival")]
        ObsRecord::Event { time, .. } => *time,
        ObsRecord::DiscreteState { time, .. } | ObsRecord::Count { time, .. } => *time,
    }
}

/// Move a non-Gaussian record to engine time `t`; an interval-censored event's right
/// bound is its time and moves with it.
fn set_record_time(r: &mut crate::types::ObsRecord, t: f64) {
    use crate::types::ObsRecord;
    match r {
        #[cfg(feature = "survival")]
        ObsRecord::Event { time, event_type, .. } => {
            if let crate::types::EventType::IntervalCensored { right, .. } = event_type {
                *right = t;
            }
            *time = t;
        }
        ObsRecord::DiscreteState { time, .. } | ObsRecord::Count { time, .. } => *time = t,
    }
}

/// How the reader arrived at a compartment the dataset did not give it.
#[derive(Debug, Clone, PartialEq, Eq)]
enum CmtDefaultCause {
    /// The dataset carries no `CMT` column at all.
    NoColumn,
    /// The column is present and this row's cell is blank / `.` / `NA` / `NaN`.
    MissingCell,
    /// The column is present and this row's cell is not a compartment index.
    /// Carries the offending text for the summary's examples.
    UnparseableCell(String),
}

/// Resolve a row's `CMT` to a 1-based compartment, saying when the reader chose
/// it. Shared by the dose row, observation row and filter [`RowContext`] (#1009).
fn resolve_row_cmt(row: &[String], cmt_col: Option<usize>) -> (usize, Option<CmtDefaultCause>) {
    // `NoColumn` only when the dataset has no CMT header: a row shorter than its
    // header (`.flexible(true)`, never padded) is a missing cell, not an absent
    // column — conflating them produced an empty cause clause in the summary.
    let Some(col) = cmt_col else {
        return (DEFAULT_CMT, Some(CmtDefaultCause::NoColumn));
    };
    let Some(cell) = row.get(col) else {
        return (DEFAULT_CMT, Some(CmtDefaultCause::MissingCell));
    };
    match parse_cmt_cell(cell) {
        CmtCell::Value(n) => (n, None),
        CmtCell::Missing => (DEFAULT_CMT, Some(CmtDefaultCause::MissingCell)),
        CmtCell::Unparseable => {
            (DEFAULT_CMT, Some(CmtDefaultCause::UnparseableCell(truncate_example(cell))))
        }
    }
}

/// Longest cell text quoted back in the `W_CMT_DEFAULTED` summary, and in the two
/// `CENS` messages (#1496).
const MAX_CMT_EXAMPLE_LEN: usize = 24;

/// A cell made safe to interpolate into a message (warnings, fit YAML, `ferx
/// check`): trimmed, quotes and control characters replaced, and cut to
/// [`MAX_CMT_EXAMPLE_LEN`] with an ellipsis on a char boundary.
fn truncate_example(cell: &str) -> String {
    let cleaned: String = cell
        .trim()
        .chars()
        .map(|c| {
            // `is_control` misses U+2028 / U+2029, which would split a one-line
            // warning; named explicitly so non-ASCII cells stay legible.
            if c == '"' || c.is_control() || matches!(c, '\u{2028}' | '\u{2029}') {
                '\u{fffd}'
            } else {
                c
            }
        })
        .collect();
    if cleaned.chars().count() <= MAX_CMT_EXAMPLE_LEN {
        return cleaned;
    }
    cleaned.chars().take(MAX_CMT_EXAMPLE_LEN).chain(std::iter::once('…')).collect()
}

/// Rows whose compartment the reader chose because the dataset did not say
/// (#1009), summed into one `W_CMT_DEFAULTED` line that
/// `reader_warning_suppressed` in `ferx-core` withholds from
/// single-compartment models.
#[derive(Debug, Default, Clone)]
struct CmtDefaults {
    /// Dose rows (EVID 1/4) assigned the default compartment.
    n_dose: usize,
    /// Dose *events* those rows produced, `ADDL` expansions included (`>= n_dose`):
    /// the row count says how many cells to fix, this how much drug was misplaced.
    n_dose_events: usize,
    /// Scored observation rows (EVID=0, MDV=0) likewise.
    n_obs: usize,
    /// Rows (any record type, EVID 2/3 included) a `[data_selection]` rule removed
    /// on the strength of the defaulted compartment (#1409). Counted at the filter
    /// because such a row never reaches the dose / observation arms.
    n_filtered: usize,
    /// Of the rows counted above, those whose `CMT` cell was present but missing.
    /// Zero when the column is absent — there is no cell to blame.
    n_missing_cell: usize,
    /// Of the rows counted above, those whose cell was present but unparseable.
    n_unparseable_cell: usize,
    /// Up to [`MAX_CMT_EXAMPLES`] distinct unparseable spellings, first seen first.
    examples: Vec<String>,
    /// Whether a *distinct* spelling was turned away by [`Self::examples`]'s cap —
    /// the one thing that licenses the trailing `…`. Tracked, not inferred from
    /// the row counter (five rows of `x` are one spelling).
    examples_capped: bool,
}

impl CmtDefaults {
    /// Remember one distinct offending spelling up to the cap, recording whether
    /// any was turned away. The single owner of that policy (`record_*`, `absorb`).
    fn push_example(&mut self, text: &str) {
        if self.examples.iter().any(|e| e == text) {
            return;
        }
        if self.examples.len() >= MAX_CMT_EXAMPLES {
            self.examples_capped = true;
            return;
        }
        self.examples.push(text.to_string());
    }

    /// One dose row. Its dose events are counted once the cancelled ones are dropped.
    fn record_dose(&mut self, cause: &CmtDefaultCause) {
        self.n_dose += 1;
        self.note_cause(cause);
    }

    /// One scored observation row.
    fn record_obs(&mut self, cause: &CmtDefaultCause) {
        self.n_obs += 1;
        self.note_cause(cause);
    }

    /// One row a `CMT`-reading `[data_selection]` rule removed.
    fn record_filtered(&mut self, cause: &CmtDefaultCause) {
        self.n_filtered += 1;
        self.note_cause(cause);
    }

    fn note_cause(&mut self, cause: &CmtDefaultCause) {
        match cause {
            CmtDefaultCause::NoColumn => {}
            CmtDefaultCause::MissingCell => self.n_missing_cell += 1,
            CmtDefaultCause::UnparseableCell(text) => {
                self.n_unparseable_cell += 1;
                self.push_example(text);
            }
        }
    }

    fn absorb(&mut self, other: CmtDefaults) {
        self.n_dose += other.n_dose;
        self.n_dose_events += other.n_dose_events;
        self.n_obs += other.n_obs;
        self.n_filtered += other.n_filtered;
        self.n_missing_cell += other.n_missing_cell;
        self.n_unparseable_cell += other.n_unparseable_cell;
        // A subject that already had to withhold a spelling keeps that fact when it
        // is folded in, and pushing its examples can newly fill us up.
        self.examples_capped |= other.examples_capped;
        for text in other.examples {
            self.push_example(&text);
        }
    }

    fn any(&self) -> bool {
        self.n_dose > 0 || self.n_obs > 0 || self.n_filtered > 0
    }

    /// The offending spellings, quoted, with an ellipsis only when a spelling was
    /// withheld.
    fn example_list(&self) -> String {
        let mut s = self.examples.iter().map(|e| format!("\"{e}\"")).collect::<Vec<_>>().join(", ");
        if self.examples_capped {
            s.push_str(", …");
        }
        s
    }
}

/// A `CENS` cell, read: the flag it holds, or the text that holds none.
#[derive(Debug, Clone, Copy, PartialEq)]
enum CensCell<'a> {
    /// The flag, and the cell as written (trimmed). A missing cell, an absent
    /// column and a row shorter than its header are 0.
    Flag(i8, &'a str),
    /// Present, but not a whole number: `"1.5"`, `"abc"`, `"inf"`, as written.
    NotWhole(&'a str),
}

impl CensCell<'_> {
    /// The flag a `[data_selection]` rule compares. A non-whole cell is 0 here; the
    /// observation row rejects it only once the filter keeps the row, as NONMEM
    /// does (#1496).
    fn selection_flag(self) -> i8 {
        match self {
            CensCell::Flag(flag, _) => flag,
            CensCell::NotWhole(_) => 0,
        }
    }
}

/// Read a `CENS` cell: `-1` (above ULOQ), `0` (quantified), `1` (below LLOQ).
///
/// A float-formatted whole number is that number (#1496; ferx's sdtab writes
/// `1.000000`). A whole number outside `i8` saturates keeping its sign (consumers
/// route on the sign; `as i8` would wrap). Missing is 0; a non-whole cell is
/// [`CensCell::NotWhole`].
fn parse_cens(s: &str) -> CensCell<'_> {
    let t = s.trim();
    match parse_whole_number_cell(t) {
        // A float-to-integer `as` saturates at `i8::MIN` / `i8::MAX`. Casting
        // through a wider integer first would truncate instead.
        WholeCell::Value(f) => CensCell::Flag(f as i8, t),
        WholeCell::Missing => CensCell::Flag(0, t),
        WholeCell::NotWhole => CensCell::NotWhole(t),
    }
}

/// Resolve a row's `CENS` cell (absent column or short row = 0). Shared by the
/// observation row and the filter [`RowContext`] (#1496), as [`resolve_row_cmt`].
fn resolve_row_cens(row: &[String], cens_col: Option<usize>) -> CensCell<'_> {
    cens_col.and_then(|c| row.get(c)).map_or(CensCell::Flag(0, ""), |s| parse_cens(s))
}

/// The error for a non-whole `CENS` cell on an observation row that reads the
/// flag (#1496): Gaussian rows with a `DV` that the filter keeps. Unlike NONMEM a
/// dose row's `abc` is accepted (it never reads the flag), and `1.5` is rejected
/// since ferx gives `CENS` a fixed meaning (as `SS=1.5`, [`validate_ss`]). `time`
/// is the row's `raw_time`.
fn cens_not_whole_error(id: &str, time: f64, cell: &str) -> String {
    format!(
        "subject {id}, time {time}: CENS=\"{}\" is not a whole number; expected -1 \
         (above the ULOQ), 0 (quantified) or 1 (below the LLOQ), and a blank or \".\" \
         cell reads as 0. Correct the cell, or, if this column is not a censoring \
         flag, rename it in the dataset or in the model's [data] block.",
        truncate_example(cell)
    )
}

/// `W_CENS_UNEXPECTED`: an observation row's `CENS` is a whole number other than
/// -1, 0 or 1 (#1496). Every engine routes on the sign alone, so under M3 it is
/// scored as ±1; the reader cannot see `bloq_method`, so the message states both.
/// `cell` is quoted as written (the flag may have saturated).
fn cens_unexpected_warning(id: &str, flag: i8, cell: &str) -> String {
    let (sign, tail) = if flag < 0 {
        ("negative", "upper tail, like CENS=-1 (above the ULOQ)")
    } else {
        ("positive", "lower tail, like CENS=1 (below the LLOQ)")
    };
    format!(
        "W_CENS_UNEXPECTED subject {id}: CENS={} is not -1, 0, or 1; under \
         bloq_method = m3 a {sign} flag is scored on the {tail}, and under \
         bloq_method = drop the row is scored as an ordinary observation",
        truncate_example(cell)
    )
}

/// Parse an EVID cell; missing / unparseable is 0 (observation, NONMEM's default).
/// A float-formatted whole number (`"1.0"`) is that code (#1496).
fn parse_evid(s: &str) -> u32 {
    parse_unsigned_cell::<u32>(s).unwrap_or(0)
}

/// True for EVID values that administer a dose (1 = dose, 4 = reset + dose).
/// Single source of truth for the dose test, shared by the dose-record arm, the
/// data-selection exclusion tally, and the ignored-AMT counter.
fn is_dose_evid(evid: u32) -> bool {
    evid == 1 || evid == 4
}

/// True when an `AMT` value denotes a dose: **finite and nonzero**. Missing cells
/// (incl. `nan`/`NA`, [`is_missing_cell`]) parse to `0.0`; a literal `inf` parses
/// non-finite and is rejected here, never becoming an infinite dose (#262).
fn is_dosing_amt(amt: f64) -> bool {
    amt.is_finite() && amt != 0.0
}

/// Classify and validate the `RATE` cell of a dose record into its [`RateMode`]:
/// `0` bolus, `>0` constant-rate infusion, `-1` [`RateMode::ModeledRate`] (`R{n}`),
/// `-2` [`RateMode::ModeledDuration`] (`D{n}`) (#324). Whether the model has the
/// matching parameter is checked at `ferx_core::api::check_model_data`; any other
/// negative or non-finite value is rejected here.
fn validate_dose_rate(rate: f64, id: &str, time: f64) -> Result<RateMode, String> {
    if !rate.is_finite() {
        return Err(format!(
            "subject {id}, time {time}: RATE={rate} is not finite; expected 0 \
             (bolus), a positive infusion rate, -1 (modeled rate), or -2 \
             (modeled duration)"
        ));
    }
    if rate >= 0.0 {
        return Ok(RateMode::Fixed);
    }
    // A coded value is an exact negative integer: `fract() != 0.0` rejects -1.5
    // rather than rounding it into a code, and `as i64` saturates so an
    // out-of-range integer cannot alias -1/-2.
    let code = if rate.fract() == 0.0 { Some(rate as i64) } else { None };
    let detail = match code {
        Some(-2) => return Ok(RateMode::ModeledDuration),
        Some(-1) => return Ok(RateMode::ModeledRate),
        _ => format!("RATE={rate} is a negative value that is not a recognised NONMEM code"),
    };
    Err(format!(
        "subject {id}, time {time}: {detail}. Recognised RATE values are 0 \
         (bolus), >0 (infusion rate), -1 (modeled infusion rate), and -2 \
         (modeled infusion duration)."
    ))
}

/// Validate a `SS` cell: `0` → `false`, `1` → `true` (reset + steady state).
/// `SS=2` (superimpose, #694) and every other value are rejected rather than run
/// with `SS=1` semantics, since `DoseEvent.ss` is a bool. Missing reads as `0.0`.
/// `time` is the user-written `raw_time`.
fn validate_ss(ss: f64, id: &str, time: f64) -> Result<bool, String> {
    if !ss.is_finite() {
        return Err(format!(
            "subject {id}, time {time}: SS={ss} is not finite; expected {SS_CODES}."
        ));
    }
    // Integer code match as in `validate_dose_rate`; `as i64` saturates.
    let code = if ss.fract() == 0.0 { Some(ss as i64) } else { None };
    match code {
        Some(0) => Ok(false),
        Some(1) => Ok(true),
        _ => {
            let hint = if code == Some(2) {
                " SS=2 (superimpose the steady state without resetting the \
                 compartment) is not yet supported — only SS=1 (reset then dose \
                 to steady state) is implemented; see issue #694."
            } else {
                ""
            };
            Err(format!("subject {id}, time {time}: SS={ss} is not {NOT_AN_SS_CODE}.{hint}"))
        }
    }
}

/// Build a dose honoring the row's `RATE` classification (#324/#722): a coded
/// `-1`/`-2` row yields a modeled infusion ([`DoseEvent::modeled`]), else a
/// [`RateMode::Fixed`] dose. (Passing the sentinel to [`DoseEvent::new`] would
/// silently make a bolus.) Single construction site for the primary dose and its
/// `ADDL` copies (`ss = false`), so they cannot diverge (#722).
fn dose_for_rate_mode(
    time: f64, amt: f64, cmt: usize, rate: f64, ss: bool, ii: f64, rate_mode: RateMode,
) -> DoseEvent {
    match rate_mode {
        RateMode::Fixed => DoseEvent::new(time, amt, cmt, rate, ss, ii),
        RateMode::ModeledDuration | RateMode::ModeledRate => {
            DoseEvent::modeled(time, amt, cmt, ss, ii, rate_mode)
        }
    }
}

/// Compute a record's effective EVID.
///
/// With an `EVID` column its value governs (missing = 0, via [`parse_evid`]).
/// Without one, NONMEM infers it from `AMT`: a finite nonzero `AMT`
/// ([`is_dosing_amt`]) is a dose (1), everything else an observation (0) (#262).
/// A non-number `AMT` reads as `0.0` and is rejected once the filter keeps the
/// record (#1501).
fn effective_evid(row: &[String], evid_col: Option<usize>, amt_col: Option<usize>) -> u32 {
    match evid_col {
        Some(c) => row.get(c).map(|s| parse_evid(s)).unwrap_or(0),
        None => {
            let amt = amt_col.and_then(|c| row.get(c)).map(|s| parse_f64(s)).unwrap_or(0.0);
            if is_dosing_amt(amt) {
                1
            } else {
                0
            }
        }
    }
}

/// Parse an occasion cell; `None` for missing / non-integer values so the caller
/// can warn. A float-formatted whole number (`"2.0"`) is that occasion (#1496).
fn parse_occ(s: &str) -> Option<u32> {
    parse_unsigned_cell::<u32>(s)
}

/// What a numeric data column accepts, for the unreadable-cell check (#1501).
///
/// A cell that does not parse is rejected on a record that reads the column and
/// that `[data_selection]` keeps (NONMEM `(DATA ERROR)`, measured on 7.5.1/7.6.0),
/// instead of silently reading as `0`. A missing cell keeps its default. `CMT`,
/// occasion and `L2` are not listed: they are defaulted and counted
/// (`W_CMT_DEFAULTED`, `W_IOV_OCC_MISSING`) or "ungrouped" (#830).
#[derive(Debug, Clone, Copy)]
struct CellSpec {
    /// The column, as the message names it.
    name: &'static str,
    /// What the column holds, completing "is not …".
    what: &'static str,
    /// Whether a present, non-missing cell is readable.
    holds: fn(&str) -> bool,
}

/// A cell `f64::from_str` accepts. `inf` / `infinity` parse and are left to the
/// per-column guards (`validate_dose_rate`, `validate_ss`, `is_dosing_amt`,
/// `checked_integer_dv`).
fn holds_number(t: &str) -> bool {
    t.parse::<f64>().is_ok()
}

/// `EVID` reads as a `u32` ([`parse_evid`]).
fn holds_evid(t: &str) -> bool {
    parse_unsigned_cell::<u32>(t).is_some()
}

/// `MDV`, `ADDL` and `SS` in the `[data_selection]` context read as a `usize`.
fn holds_count(t: &str) -> bool {
    parse_unsigned_cell::<usize>(t).is_some()
}

/// `FREMTYPE` reads as a `u16`.
fn holds_fremtype(t: &str) -> bool {
    parse_unsigned_cell::<u16>(t).is_some()
}

/// `CENS` reads any whole number ([`parse_cens`]).
fn holds_whole(t: &str) -> bool {
    parse_whole_number_cell(t) != WholeCell::NotWhole
}

const NOT_A_NUMBER: &str = "a number";
/// The range each unsigned column is read in, spelled out: a message saying
/// `70000` "is not a non-negative whole number" would be false (#1501 review).
/// `unsigned_range_phrases_name_the_type_maximum` pins each maximum to its type.
const NOT_A_U32: &str = "a whole number from 0 to 4294967295";
const NOT_A_U16: &str = "a whole number from 0 to 65535";
/// `usize` on the 64-bit targets ferx builds for. A float-spelled
/// `18446744073709551615.0` rounds to 2^64 and is rejected although the text names
/// the maximum — the same measured edge [`parse_cmt_cell`] documents.
const NOT_A_USIZE: &str = "a whole number from 0 to 18446744073709551615";

const TIME_CELL: CellSpec = CellSpec { name: "TIME", what: NOT_A_NUMBER, holds: holds_number };
const DV_CELL: CellSpec = CellSpec { name: "DV", what: NOT_A_NUMBER, holds: holds_number };
const AMT_CELL: CellSpec = CellSpec { name: "AMT", what: NOT_A_NUMBER, holds: holds_number };
const RATE_CELL: CellSpec = CellSpec { name: "RATE", what: NOT_A_NUMBER, holds: holds_number };
const II_CELL: CellSpec = CellSpec { name: "II", what: NOT_A_NUMBER, holds: holds_number };
/// `SS` on a dose row: [`validate_ss`] already rejects `1.5`, `-1` and `2`, so
/// only the text that is no number at all is new here.
const SS_DOSE_CELL: CellSpec = CellSpec { name: "SS", what: NOT_A_NUMBER, holds: holds_number };
/// What `SS` accepts, as every message about the cell spells it: [`validate_ss`]
/// on a dose record and [`SS_FILTER_CELL`] in the `[data_selection]` context, so
/// the two cannot drift.
const SS_CODES: &str = "0 (not steady state) or 1 (reset then dose to steady state)";
/// The `is not …` phrase for an `SS` cell outside [`SS_CODES`].
const NOT_AN_SS_CODE: &str = "a supported steady-state code; expected 0 (not steady \
                              state) or 1 (reset then dose to steady state)";
/// `SS` as the filter context reads it (`parse_unsigned_cell`). The message names
/// what `SS` *accepts*, as [`validate_ss`] does (#1541); a refused cell is never a
/// code.
const SS_FILTER_CELL: CellSpec = CellSpec { name: "SS", what: NOT_AN_SS_CODE, holds: holds_count };
const EVID_CELL: CellSpec = CellSpec { name: "EVID", what: NOT_A_U32, holds: holds_evid };
const MDV_CELL: CellSpec = CellSpec { name: "MDV", what: NOT_A_USIZE, holds: holds_count };
const ADDL_CELL: CellSpec = CellSpec { name: "ADDL", what: NOT_A_USIZE, holds: holds_count };
const FREMTYPE_CELL: CellSpec =
    CellSpec { name: "FREMTYPE", what: NOT_A_U16, holds: holds_fremtype };
/// `CENS` in the `[data_selection]` context. The observation row keeps its own
/// message ([`cens_not_whole_error`], #1496).
const CENS_FILTER_CELL: CellSpec =
    CellSpec { name: "CENS", what: "a whole number", holds: holds_whole };
const TENTRY_CELL: CellSpec = CellSpec { name: "TENTRY", what: NOT_A_NUMBER, holds: holds_number };

/// The row's cell in `col`, trimmed, when it is present, not missing, and not
/// readable as `spec` says; `None` otherwise — including for an absent column and
/// a row shorter than its header, which read as missing.
fn unreadable_cell<'a>(row: &'a [String], col: Option<usize>, spec: &CellSpec) -> Option<&'a str> {
    let t = row.get(col?)?.trim();
    (!is_missing_cell(t) && !(spec.holds)(t)).then_some(t)
}

/// How a message names a row: by its `TIME` when that cell is readable, else by
/// its position among the subject's records (1-based, file order).
fn row_label(time: f64, time_unreadable: bool, row_seq: usize) -> String {
    if time_unreadable {
        format!("record {} of the subject", row_seq + 1)
    } else {
        format!("time {time}")
    }
}

/// The error for a cell that a record reads and cannot parse (#1501). `reads`
/// names the columns a rule must avoid to remove the record without reading the
/// cell (the cell's column, plus `EVID` for `AMT` when `EVID` is inferred).
fn unreadable_cell_error(id: &str, at: &str, spec: &CellSpec, cell: &str, reads: &str) -> String {
    format!(
        "subject {id}, {at}: {}=\"{}\" is not {}. Correct the cell, or remove the \
         record with a [data_selection] rule that does not read {reads}.",
        spec.name,
        truncate_example(cell),
        spec.what
    )
}

/// The error for a `[data_selection]` rule that decided a record on a cell the
/// reader could not parse (#1501): the context holds the reader's fallback, so
/// `ignore = CENS == 0` would otherwise remove a `CENS = abc` record as an
/// ordinary exclusion. `rule` is the fired-condition string.
fn filter_reads_unreadable_cell_error(
    id: &str, at: &str, rule: &str, spec: &CellSpec, cell: &str,
) -> String {
    format!(
        "subject {id}, {at}: the [data_selection] rule \"{rule}\" decides this record \
         on {}=\"{}\", which is not {}. Correct the cell.",
        spec.name,
        truncate_example(cell),
        spec.what
    )
}

#[allow(clippy::too_many_arguments)]
/// The finite number in cell `idx` of `row`, or `None` for a missing, unparseable or
/// non-finite cell: the cells the LOCF update reads no value from.
fn finite_cell(row: &[String], idx: usize) -> Option<f64> {
    row.get(idx).and_then(|s| s.parse::<f64>().ok()).filter(|v| v.is_finite())
}

/// Record, for each column of `watch` this record has no value in, the record's
/// `TIME` as written, unless the column already has an entry: see
/// [`Subject::filled_cells`] (#2036).
fn note_filled_cells(
    filled: &mut Vec<(String, f64)>, watch: &[(&str, usize)], row: &[String], raw_time: f64,
) {
    for &(name, idx) in watch {
        if finite_cell(row, idx).is_none() && !filled.iter().any(|(c, _)| c == name) {
            filled.push((name.to_string(), raw_time));
        }
    }
}

/// Removes and returns `cmt`'s pending TTE `DV=0` row, keeping the others in the
/// order their rows appeared. `Vec::remove` (not `swap_remove`) is what preserves
/// that order, which the end-of-subject flush relies on.
#[cfg(feature = "survival")]
fn take_tte_pending(
    pending: &mut Vec<(usize, (f64, f64, usize))>, cmt: usize,
) -> Option<(f64, f64, usize)> {
    let i = pending.iter().position(|&(c, _)| c == cmt)?;
    Some(pending.remove(i).1)
}

/// The `TENTRY > TIME` warning for the TTE row it leaves unscored (rather than an invalid
/// NLL). Emitted after the subject is read, since whether the row stays a record of the PK
/// model turns on `has_record`: whether the subject has a record other than endpoint rows,
/// the same test that keeps or drops its pk-only record (#2943 r2, #3095). A function, not
/// an inline block, so the gated code holds no comment or brace-only line that the
/// non-`survival` coverage build reads as missed (#293).
#[cfg(feature = "survival")]
fn tentry_after_event_warning(
    id: &str, (entry, time, cmt): (f64, f64, usize), has_record: bool,
) -> String {
    let clause = if has_record {
        "stays a record of the PK model, as in NONMEM"
    } else {
        "is not a record of the PK model either, since the subject has no record other than \
         endpoint rows"
    };
    format!(
        "Subject {id}: TENTRY={entry} > TIME={time} on CMT={cmt} — entry time after the \
         event/censoring time yields a negative effective cumulative hazard; the row is not \
         scored and {clause}"
    )
}

fn parse_subject(
    id: &str,
    rows: &[Vec<String>],
    time_col: usize,
    dv_col: usize,
    evid_col: Option<usize>,
    amt_col: Option<usize>,
    cmt_col: Option<usize>,
    rate_col: Option<usize>,
    mdv_col: Option<usize>,
    ii_col: Option<usize>,
    ss_col: Option<usize>,
    cens_col: Option<usize>,
    occ_col: Option<usize>,
    addl_col: Option<usize>,
    fremtype_col: Option<usize>,
    l2_col: Option<usize>,
    cov_indices: &[(String, usize)],
    filter: Option<&SelectionFilter>,
    // Per-CMT non-Gaussian endpoint routing (Event / DiscreteState / Count).
    // Empty for Gaussian-only models. Always available; the TTE (`Event`) arm is
    // feature-gated behind `survival`, the discrete/count arms compile unconditionally.
    routing: &ObsRouting,
    // Column index of the TENTRY (left-truncation time) column, if present.
    _tentry_col: Option<usize>,
    // How many data records precede this subject's first in the file: `rows[k]` is
    // file row `first_row + k + 1` (#3591).
    first_row: usize,
) -> Result<(Subject, usize, usize, SubjectExclusion, Vec<String>, usize, CmtDefaults), String> {
    let mut doses = Vec::new();
    // File-order record index (position in `rows`) of each dose / observation,
    // parallel to `doses` (pre-sort) and `obs_times`. Used after the loop to
    // honor NONMEM record order at equal TIME (see the obs/dose tie-break pass).
    let mut dose_rec: Vec<usize> = Vec::new();
    // Each dose's `TIME` as written, or as computed for an `ADDL` dose, parallel to `dose_rec`.
    let mut dose_raw: Vec<f64> = Vec::new();
    // Whether each dose was implied by its row's `ADDL`, parallel to `dose_rec` (#1909).
    let mut dose_implied: Vec<bool> = Vec::new();
    let mut obs_rec: Vec<usize> = Vec::new();
    // The same for each pk-only record, parallel to `pk_only_times` (#1810).
    let mut pk_only_rec: Vec<usize> = Vec::new();
    // The TIME each pk-only record was written with, parallel to `pk_only_times`
    // (#1969): the #1810 pass below moves an engine time, never this.
    let mut pk_only_raw_times: Vec<f64> = Vec::new();
    let mut obs_times = Vec::new();
    let mut obs_raw_times = Vec::new();
    // 1-based file row of each Gaussian observation and endpoint record (#3591).
    let mut obs_rows: Vec<usize> = Vec::new();
    let mut record_rows: Vec<usize> = Vec::new();
    let mut observations = Vec::new();
    let mut obs_cmts = Vec::new();
    let mut cens = Vec::new();
    let mut occasions: Vec<u32> = Vec::new();
    let mut dose_occasions: Vec<u32> = Vec::new();
    let mut fremtype: Vec<u16> = Vec::new();
    let mut obs_l2: Vec<i64> = Vec::new();
    let mut occ_parse_failures: usize = 0;
    // EVID=0/MDV=0 rows with a missing DV, under both policies: skipped (`Skip`,
    // #258, `W_MISSING_DV`) or kept as design points (`KeepAsDesign`, #957,
    // `W_DESIGN_DV`).
    let mut missing_dv_rows: usize = 0;
    // Dose / observation rows this subject contributed whose compartment the
    // reader chose (#1009).
    let mut cmt_defaults = CmtDefaults::default();
    let mut defaulted_dose_rows: Vec<usize> = Vec::new();
    let mut excl_n_obs: usize = 0;
    let mut excl_obs_cmts: std::collections::BTreeSet<usize> = std::collections::BTreeSet::new();
    let mut excl_n_dose: usize = 0;
    let mut excl_n_other: usize = 0;
    let mut excl_fired: Vec<String> = Vec::new();
    let mut excl_rows: Vec<usize> = Vec::new();
    let mut parse_warnings: Vec<String> = Vec::new();
    let mut addl_missing_ii_warned = false;
    // One `W_CENS_UNEXPECTED` per subject for each sign, since the two signs are
    // scored on different tails (#1496): `[positive, negative]`.
    let mut cens_unexpected_warned = [false; 2];
    // Filter-kept rows with a dosing AMT that are not doses: their AMT was silently
    // dropped (#262, reported as a population summary).
    let mut amt_ignored_rows: usize = 0;

    // Non-Gaussian observation records: TTE `Event`s (under `survival`) and
    // discrete-state / count rows (unconditional since Phase 4.0).
    let mut obs_records: Vec<crate::types::ObsRecord> = Vec::new();
    // Each data row's OCC, on the `row_seq` scale, read back through `record_seq` for
    // `endpoint_occasions`.
    let mut row_occ: Vec<u32> = Vec::new();
    // LOCF snapshot of each kept endpoint row, when any covariate is time-varying: the
    // only trace those rows leave of their covariates (#1854; see the field's doc).
    let mut endpoint_covariates: Vec<HashMap<String, f64>> = Vec::new();
    // tte_pending: per-CMT pending DV=0 row (an interval left-bound or a
    //   right-censored event, depending on whether a DV=2 row follows), as
    //   (cmt, (time, entry_time, file row)) in row order, so the end-of-subject flush is
    //   deterministic (a `HashMap` broke seeded competing-risks simulation, #2569).
    #[cfg(feature = "survival")]
    let mut tte_pending: Vec<(usize, (f64, f64, usize))> = Vec::new();

    // Time-constant covariates: first non-missing value across all rows.
    // Used as the subject-static fallback (and for the AD fast path, which
    // does not yet read per-event snapshots).
    let mut covariates: HashMap<String, f64> = HashMap::new();
    for (name, idx) in cov_indices {
        let mut found = false;
        for row in rows {
            if let Some(val_str) = row.get(*idx) {
                if let Ok(val) = val_str.parse::<f64>() {
                    if val.is_finite() {
                        covariates.insert(name.clone(), val);
                        found = true;
                        break;
                    }
                }
            }
        }
        // The column exists but this subject has no finite value in it. Record
        // that as `NaN` rather than leaving the key absent: an absent key
        // resolves to the covariate map's `0.0` default at every evaluation
        // site, so the gap would be indistinguishable from a genuine zero and
        // e.g. `(WT/70)^0.75` would silently contribute `0` for that subject
        // (division underflows here, it does not blow up). `NaN` is what
        // `present(COV)` reads, and it propagates loudly everywhere else.
        if !found {
            covariates.insert(name.clone(), f64::NAN);
        }
    }

    // Detect which covariates are time-varying within this subject. Per-event
    // snapshots are only built when at least one is — keeps memory flat for
    // models with no TV covariates.
    let mut tv_names: Vec<&str> = Vec::new();
    let mut tv_indices: Vec<usize> = Vec::new();
    // Columns where a record with no value in the cell reads another record's value
    // instead (#2036): the column holds a value somewhere in this subject and is not
    // one of `routing.no_carry_forward`, whose missing cells read `NaN`.
    let mut filled_watch: Vec<(&str, usize)> = Vec::new();
    for (name, idx) in cov_indices {
        let mut first_val: Option<f64> = None;
        let mut is_tv = false;
        for row in rows {
            let v_opt = row.get(*idx).and_then(|s| s.parse::<f64>().ok()).filter(|v| v.is_finite());
            if let Some(v) = v_opt {
                match first_val {
                    None => first_val = Some(v),
                    Some(fv) if (v - fv).abs() > 1e-12 => {
                        is_tv = true;
                        break;
                    }
                    _ => {}
                }
            }
        }
        // A column that must not carry forward (#1082) needs per-record snapshots as
        // soon as one of its cells is missing while another holds a value, or the
        // missing record would read the subject-static value.
        let gapped = || {
            first_val.is_some()
                && rows.iter().any(|row| row.get(*idx).is_none_or(|s| is_missing_cell(s)))
        };
        if is_tv || (routing.no_carry_forward.contains(name) && gapped()) {
            tv_names.push(name.as_str());
            tv_indices.push(*idx);
        }
        if first_val.is_some()
            && !routing.no_carry_forward.contains(name)
            && rows.iter().any(|row| finite_cell(row, *idx).is_none())
        {
            filled_watch.push((name.as_str(), *idx));
        }
    }
    let mut filled_cells: Vec<(String, f64)> = Vec::new();
    let any_tv = !tv_names.is_empty();

    // LOCF state for the per-event snapshot path. Initialized from the
    // subject-static `covariates` map so the first event sees something
    // sensible even if the row's own value is missing.
    let mut locf_state: HashMap<String, f64> = covariates.clone();

    // Per-event covariate snapshots (only populated when any_tv is true).
    let mut dose_covariates: Vec<HashMap<String, f64>> = Vec::new();
    let mut obs_covariates: Vec<HashMap<String, f64>> = Vec::new();
    // Non-dose, unscored records (EVID=2, EVID=0/MDV=1). The time is always kept
    // (it can start the integration, #1809); the snapshot only with TV covariates.
    let mut pk_only_times: Vec<f64> = Vec::new();
    let mut pk_only_covariates: Vec<HashMap<String, f64>> = Vec::new();
    let mut pk_only_occasions: Vec<u32> = Vec::new();
    // How many of the pk-only records are endpoint rows (#3095): the post-pass after the
    // row loop drops them when the subject has no other record.
    let mut endpoint_pk_only: usize = 0;
    // `(TENTRY, TIME, CMT)` of each TTE row left unscored for `TENTRY > TIME`, warned about
    // once the post-pass knows whether the row stays a record.
    #[cfg(feature = "survival")]
    let mut tentry_after_event: Vec<(f64, f64, usize)> = Vec::new();
    // EVID=3 (reset) and EVID=4 (reset + dose) rows. Both zero every
    // compartment amount at `time`; EVID=4 additionally records a dose
    // (handled in the `evid == 1 || evid == 4` arm below).
    let mut reset_times: Vec<f64> = Vec::new();
    // File-order record index of each reset, parallel to `reset_times` in row order (#1909).
    let mut reset_rec: Vec<usize> = Vec::new();
    let mut reset_covariates: Vec<HashMap<String, f64>> = Vec::new();
    let mut reset_occasions: Vec<u32> = Vec::new();
    // Compartment on/off rows (#2732), in file order.
    let mut cmt_toggles: Vec<crate::types::CmtToggle> = Vec::new();

    // Reset-delimited occasion segmentation. An EVID=3/4 reset whose TIME is before the
    // latest earlier record (a restarting clock) begins a fresh occasion; sorting by
    // absolute time would interleave such occasions and double the dose. Each such
    // segment is shifted past the previous one, its running infusions and `ADDL` doses
    // included, onto one monotonic timeline. A reset inside a running infusion or `ADDL`
    // train, after every earlier record, stays at its written time, as in NONMEM (#1609);
    // one tied with the latest earlier record runs `RESET_TIE_GAP` after it, so after the
    // tied records and still inside the running dose (#3470). The reset zeros every
    // compartment, so predictions equal integrating each occasion separately while
    // keeping one set of random effects (NONMEM's EVID=4). `time_offset` is the
    // running shift; `max_eff_time` the latest shifted time, dose ends included.
    let mut time_offset = 0.0f64;
    let mut max_eff_time = f64::NEG_INFINITY;
    // The latest shifted *record* time (no dose ends): whether a reset moves (#1609).
    let mut max_rec_time = f64::NEG_INFINITY;
    // `(engine time, TIME as written)` of every dose and reset row once `time_offset`
    // is non-zero: `Subject::reset_period_times` (#1969).
    let mut reset_period_times: Vec<(f64, f64)> = Vec::new();
    // Whether each reset restarts `TIME` (#3612), parallel to `reset_times`.
    let mut reset_restart: Vec<bool> = Vec::new();

    // Only string-valued covariate filters (IGNORE(C.EQ.C)) read the raw-cell
    // map; numeric-only filters never touch it, so skip the per-row allocation.
    let needs_str_cov = filter.is_some_and(|f| f.needs_str_covariates());

    for (row_seq, row) in rows.iter().enumerate() {
        let file_row = first_row + row_seq + 1;
        // Update LOCF state from this row's TV-covariate values *before*
        // classifying the event, matching NONMEM's "$PK runs at the record
        // with this record's covariate values" semantics.
        if any_tv {
            for (name, idx) in tv_names.iter().zip(tv_indices.iter()) {
                let value =
                    row.get(*idx).and_then(|s| s.parse::<f64>().ok()).filter(|v| v.is_finite());
                match value {
                    Some(v) => {
                        locf_state.insert((*name).to_string(), v);
                    }
                    // #1082: a level label is not carried forward.
                    None if routing.no_carry_forward.contains(*name) => {
                        locf_state.insert((*name).to_string(), f64::NAN);
                    }
                    None => {}
                }
            }
        }

        let time = parse_f64(row.get(time_col).map(|s| s.as_str()).unwrap_or("0"));
        // Effective EVID: the column value if present, else inferred from AMT
        // (NONMEM's rule for EVID-less datasets — see `effective_evid`). #262
        let evid = effective_evid(row, evid_col, amt_col);
        // Cells every kept record reads, and that read as 0 when unparseable (#1501).
        // Found here so the `[data_selection]` filter can refuse to decide a record
        // on them; rejected below once the filter has kept the record.
        let time_unreadable = unreadable_cell(row, Some(time_col), &TIME_CELL);
        let evid_unreadable = unreadable_cell(row, evid_col, &EVID_CELL);
        // With no EVID column the record type is inferred from AMT, so every record
        // reads AMT; with one, only a dose record does (checked in the dose arm).
        let amt_unreadable = unreadable_cell(row, amt_col, &AMT_CELL);
        let amt_cols: &[&str] = if evid_col.is_none() { &["amt", "evid"] } else { &["amt"] };
        let row_at = |t: f64| row_label(t, time_unreadable.is_some(), row_seq);
        let mdv = mdv_col
            .and_then(|c| row.get(c))
            .and_then(|s| parse_unsigned_cell::<usize>(s))
            .unwrap_or(0);
        let mdv_unreadable = unreadable_cell(row, mdv_col, &MDV_CELL);
        // Whether `evid`/`mdv` describe the record or hold the fallback for an
        // unparseable cell (`EVID`, `AMT` when EVID is inferred, `MDV` on EVID=0).
        // The exclusion tally must not then file a removed record by the fallback
        // (#1541); a kept record is rejected below.
        let record_type_unreadable = evid_unreadable.is_some()
            || (evid_col.is_none() && amt_unreadable.is_some())
            || (evid == 0 && mdv_unreadable.is_some());
        // OCC: with an iov_column, a missing / unparseable value is counted (one
        // summary warning) and falls back to 0.
        let occ = if let Some(c) = occ_col {
            match row.get(c).and_then(|s| parse_occ(s)) {
                Some(n) => n,
                None => {
                    occ_parse_failures += 1;
                    0
                }
            }
        } else {
            0
        };
        if occ_col.is_some() {
            row_occ.push(occ);
        }

        // ── Data selection filter ─────────────────────────────────────────────
        // Evaluated after LOCF update so the filter sees current covariate
        // values, matching NONMEM's per-record semantics.
        if let Some(sel) = filter {
            // Missing-sensitive numeric columns map `.`/blank to NaN so the
            // filter never matches them (see `parse_f64_or_nan`).
            let dv_for_ctx = parse_f64_or_nan(row.get(dv_col).map(|s| s.as_str()).unwrap_or(""));
            let amt_for_ctx =
                amt_col.and_then(|c| row.get(c)).map(|s| parse_f64_or_nan(s)).unwrap_or(f64::NAN);
            // Resolved as the dose / observation arms do (#1009). The cause is kept:
            // if a CMT-reading rule deletes the row, only here can it be counted.
            let (cmt_for_ctx, cmt_cause_for_filter) = resolve_row_cmt(row, cmt_col);
            let rate_for_ctx =
                rate_col.and_then(|c| row.get(c)).map(|s| parse_f64_or_nan(s)).unwrap_or(f64::NAN);
            let ii_for_ctx =
                ii_col.and_then(|c| row.get(c)).map(|s| parse_f64_or_nan(s)).unwrap_or(f64::NAN);
            let ss_for_ctx = ss_col
                .and_then(|c| row.get(c))
                .and_then(|s| parse_unsigned_cell::<usize>(s))
                .is_some_and(|ss| ss > 0);
            let cens_for_ctx = resolve_row_cens(row, cens_col).selection_flag();
            // Raw covariate cells, keyed by header like the numeric map (#3493), for
            // string filters on label columns (NONMEM `IGNORE(C.EQ.C)`). Only built
            // when a string filter is active.
            let str_covariates: HashMap<String, String> = if needs_str_cov {
                cov_indices
                    .iter()
                    .filter_map(|(name, idx)| {
                        row.get(*idx).map(|cell| (name.clone(), cell.trim().to_string()))
                    })
                    .collect()
            } else {
                HashMap::new()
            };
            let ctx = RowContext {
                id,
                time,
                dv: dv_for_ctx,
                evid,
                amt: amt_for_ctx,
                cmt: cmt_for_ctx,
                rate: rate_for_ctx,
                mdv: mdv as u32,
                cens: cens_for_ctx,
                ii: ii_for_ctx,
                ss: ss_for_ctx,
                covariates: &locf_state,
                str_covariates: &str_covariates,
            };
            let fired = sel.first_excluding_rule(&ctx);
            // A rule must not decide a record on a cell the reader could not parse
            // (#1501): `ctx` holds the fallback. A removed record was decided by the
            // firing rule, a kept one by every clause; a clause decides on a cell only
            // when its outcome rests on it (`FilterClause::depends_on`). `CMT` is left
            // to `W_CMT_DEFAULTED`. `FREMTYPE`/`TENTRY` are read from the covariate
            // map, where an unparseable cell carries the previous value forward.
            let filter_cells: [(&CellSpec, Option<&str>, &[&str]); 11] = [
                (&TIME_CELL, time_unreadable, &["time"]),
                (&DV_CELL, unreadable_cell(row, Some(dv_col), &DV_CELL), &["dv"]),
                (&EVID_CELL, evid_unreadable, &["evid"]),
                (&AMT_CELL, amt_unreadable, amt_cols),
                (&RATE_CELL, unreadable_cell(row, rate_col, &RATE_CELL), &["rate"]),
                (&II_CELL, unreadable_cell(row, ii_col, &II_CELL), &["ii"]),
                (&MDV_CELL, mdv_unreadable, &["mdv"]),
                (&SS_FILTER_CELL, unreadable_cell(row, ss_col, &SS_FILTER_CELL), &["ss"]),
                (&CENS_FILTER_CELL, unreadable_cell(row, cens_col, &CENS_FILTER_CELL), &["cens"]),
                (&FREMTYPE_CELL, unreadable_cell(row, fremtype_col, &FREMTYPE_CELL), &["fremtype"]),
                (&TENTRY_CELL, unreadable_cell(row, _tentry_col, &TENTRY_CELL), &["tentry"]),
            ];
            for (spec, cell, cols) in filter_cells {
                let Some(cell) = cell else { continue };
                let decider = match &fired {
                    Some(rule) => rule.depends_on(&ctx, cols).then(|| rule.source(id)),
                    None => sel.first_clause_depending_on(&ctx, cols).map(|r| r.source(id)),
                };
                if let Some(src) = decider {
                    return Err(filter_reads_unreadable_cell_error(
                        id,
                        &row_at(time),
                        &src,
                        spec,
                        cell,
                    ));
                }
            }
            if let Some(rule) = fired {
                let src = rule.source(id);
                if !excl_fired.contains(&src) {
                    excl_fired.push(src);
                }
                // Last chance to report a defaulted CMT on a row deleted by a rule
                // that reads CMT (#1409); scoped to the rule that fired.
                if let Some(cause) = &cmt_cause_for_filter {
                    if rule.reads_column("cmt") {
                        cmt_defaults.record_filtered(cause);
                    }
                }
                // Count by record type; `other` catches EVID 2/3, missing-DV obs and
                // unreadable record types.
                if record_type_unreadable {
                    excl_n_other += 1;
                } else if is_dose_evid(evid) {
                    excl_n_dose += 1;
                } else if evid == 0 && mdv == 0 {
                    excl_n_obs += 1;
                    // Record which compartment (#1456): a count alone cannot explain
                    // an unmatched per-CMT entry, and this is the last point it is known.
                    excl_obs_cmts.insert(cmt_for_ctx);
                } else {
                    excl_n_other += 1;
                }
                excl_rows.push(row_seq);
                continue; // skip this row
            }
        }

        // The record survived the filter, so it is read (#1501). Every record reads
        // TIME and its record type; MDV decides whether an EVID=0 record is an
        // observation. The dose and observation arms check the cells only they read.
        if let Some(cell) = time_unreadable {
            return Err(unreadable_cell_error(id, &row_at(time), &TIME_CELL, cell, "TIME"));
        }
        if let Some(cell) = evid_unreadable {
            return Err(unreadable_cell_error(id, &row_at(time), &EVID_CELL, cell, "EVID"));
        }
        if evid_col.is_none() {
            if let Some(cell) = amt_unreadable {
                return Err(unreadable_cell_error(
                    id,
                    &row_at(time),
                    &AMT_CELL,
                    cell,
                    "AMT or EVID (inferred from AMT, as this dataset has no EVID column)",
                ));
            }
        }
        if evid == 0 {
            if let Some(cell) = mdv_unreadable {
                return Err(unreadable_cell_error(id, &row_at(time), &MDV_CELL, cell, "MDV"));
            }
        }

        // AMT for this row (parsed once, post-filter; reused by the dose arm).
        // A missing column or `.` cell parses to 0.0 (see `parse_f64`).
        let row_amt = amt_col.and_then(|c| row.get(c)).map(|s| parse_f64(s)).unwrap_or(0.0);
        // AMT that won't be administered: a dosing AMT on a record that is neither a
        // dose nor a *scored* observation. The `mdv != 0` gate avoids false fires on
        // a scored row with a forward-filled AMT; mostly catches mistyped dose rows
        // (e.g. EVID=0, MDV=1, AMT=5000). #262
        if is_dosing_amt(row_amt) && !is_dose_evid(evid) && mdv != 0 {
            amt_ignored_rows += 1;
        }

        // Raw (unshifted) TIME, reported by the user-clock diagnostics; the engine
        // uses the shifted monotonic `time`.
        let raw_time = time;

        // Occasion segmentation (see `time_offset`): a reset tied with the latest earlier
        // record runs `RESET_TIE_GAP` after it, and a reset before it (a restart) starts a
        // new segment, shifted past the latest event.
        let mut restarted = false;
        if evid == 3 || evid == 4 {
            let written = time + time_offset;
            if written == max_rec_time {
                // At least two ULPs (from `TIME` 2^19 the gap rounds to one), so
                // `same_instant` never pairs a record before the reset with one after it
                // (#3593).
                let floor = max_rec_time.next_up();
                time_offset = (max_rec_time + RESET_TIE_GAP).max(floor.next_up()) - time;
                // After a restart the offset is rounded, so `time + offset` can fall back
                // onto the floor (a restart offset just below 2^22, say). Every later row adds the same
                // offset to a TIME at least as large, so it stays at or after the reset.
                // The subtraction above is exact (Sterbenz) unless TIME < half the target,
                // so the loop runs only when the offset exceeds TIME; then one ULP of the
                // offset is at least half a ULP of the sum, and it exits within two steps.
                // The bound is asserted so a floor lost from the line above fails fast
                // instead of stepping through subnormals for hours (#3510 review r1, row 7).
                let mut steps = 0;
                while time + time_offset <= floor {
                    time_offset = time_offset.next_up();
                    steps += 1;
                    debug_assert!(steps <= 2, "tie offset guard took {steps} steps at {time}");
                }
            } else if written < max_rec_time {
                time_offset = max_eff_time + RESET_SEGMENT_GAP - time;
                restarted = true;
            }
        }
        let time = time + time_offset;
        if time > max_eff_time {
            max_eff_time = time;
        }
        if time > max_rec_time {
            max_rec_time = time;
        }
        // A reset cancels the `ADDL` doses still due at or after it, as NONMEM does (#1609);
        // the engines already cut a running infusion at it (`evid_reset_live`). Every
        // earlier record lies before an unmoved reset, and everything lies before a moved
        // one, so only implied doses can be dropped here. With them goes their train's end,
        // which would otherwise inflate a later restart's offset.
        if evid == 3 || evid == 4 {
            let keep: Vec<bool> = doses.iter().map(|d: &DoseEvent| d.time < time).collect();
            retain_by(&mut doses, &keep);
            retain_by(&mut dose_rec, &keep);
            retain_by(&mut dose_raw, &keep);
            retain_by(&mut dose_implied, &keep);
            if occ_col.is_some() {
                retain_by(&mut dose_occasions, &keep);
            }
            if any_tv {
                retain_by(&mut dose_covariates, &keep);
            }
            reset_period_times.retain(|&(t, _)| t < time);
            max_eff_time = time;
        }

        // EVID=3 (reset) and EVID=4 (reset + dose) both zero the compartment
        // state at this time. Record the reset before the dose arm runs so
        // EVID=4 captures both the reset and its dose.
        if evid == 3 || evid == 4 {
            reset_times.push(time);
            reset_restart.push(restarted);
            reset_rec.push(row_seq);
            note_filled_cells(&mut filled_cells, &filled_watch, row, raw_time);
            // The written TIME of a shifted row, for the `TIME` `[individual_parameters]`
            // reads (#1969). Doses below do the same.
            if time_offset != 0.0 {
                reset_period_times.push((time, raw_time));
            }
            // A reset row runs `$PK`, so an `[odes] init(...)` re-seeded here uses
            // this row's covariates (#1133). Skipped without TV covariates, where
            // `reset_cov` falls back to the static map.
            if any_tv {
                reset_covariates.push(locf_state.clone());
            }
            // The reset row's own `OCC` (#1133). NONMEM runs `$PK` at this row, so this is
            // the occasion its `A_0` re-seed is evaluated under — not the neighbouring
            // records'. Gated exactly like `occasions`/`dose_occasions`.
            if occ_col.is_some() {
                reset_occasions.push(occ);
            }
        }

        // A negative `CMT` turns a compartment off, only on an `EVID=2` row (#2732).
        // NONMEM 7.5.1 stops on one on a dose or observation; one on an `EVID=3`
        // reset is refused here rather than half-supported.
        let off_cmt = negative_cmt(row, cmt_col);
        if let (Some(n), true) = (off_cmt, evid != 2) {
            return Err(format!(
                "E_NEGATIVE_CMT: subject {id}, {}: `CMT={}` on an `EVID={evid}` record. A negative \
                 `CMT` turns a compartment off and is only valid on an `EVID=2` row; give this \
                 record the compartment number, and put the off row beside it.",
                row_at(raw_time),
                -(n as i64),
            ));
        }

        // Keep the row as a pk-only record (see the `EVID=2` arm below).
        macro_rules! push_pk_only {
            () => {{
                pk_only_times.push(time);
                note_filled_cells(&mut filled_cells, &filled_watch, row, raw_time);
                pk_only_raw_times.push(raw_time);
                pk_only_rec.push(row_seq);
                if any_tv {
                    pk_only_covariates.push(locf_state.clone());
                }
                // The row's own `OCC` (#1876): NONMEM runs `$PK` here under it, and the
                // snapshot governs the interval ending at this row. Gated like
                // `reset_occasions`. The #1810 pass below only moves a time in place, so the
                // labels stay parallel to `pk_only_times`.
                if occ_col.is_some() {
                    pk_only_occasions.push(occ);
                }
            }};
        }

        if evid == 3 {
            // Pure system reset: no dose, no observation. Nothing else to do.
        } else if is_dose_evid(evid) {
            // Dose record. Each cell below read as 0 when unparseable (#1501): a
            // zero-amount dose, a bolus, no interval, not steady state, no ADDL.
            for (spec, col) in [
                (&AMT_CELL, amt_col),
                (&RATE_CELL, rate_col),
                (&II_CELL, ii_col),
                (&SS_DOSE_CELL, ss_col),
                (&ADDL_CELL, addl_col),
            ] {
                if let Some(cell) = unreadable_cell(row, col, spec) {
                    return Err(unreadable_cell_error(
                        id,
                        &row_at(raw_time),
                        spec,
                        cell,
                        spec.name,
                    ));
                }
            }
            let amt = row_amt;
            let (cmt, cmt_default_cause) = resolve_row_cmt(row, cmt_col);
            let rate = rate_col.and_then(|c| row.get(c)).map(|s| parse_f64(s)).unwrap_or(0.0);
            // Classify RATE (#324); `raw_time` names the value the user wrote.
            let rate_mode = validate_dose_rate(rate, id, raw_time)?;
            let ii = ii_col.and_then(|c| row.get(c)).map(|s| parse_f64(s)).unwrap_or(0.0);
            // Only `SS=0`/`SS=1` are supported (`validate_ss`); `raw_time` as above.
            let ss = validate_ss(
                ss_col.and_then(|c| row.get(c)).map(|s| parse_f64(s.trim())).unwrap_or(0.0),
                id,
                raw_time,
            )?;

            let mut dose = dose_for_rate_mode(time, amt, cmt, rate, ss, ii, rate_mode);
            // The reset half of an `EVID=4` row was pushed to `reset_times` above.
            dose.evid4 = evid == 4;
            doses.push(dose);
            note_filled_cells(&mut filled_cells, &filled_watch, row, raw_time);
            if time_offset != 0.0 {
                reset_period_times.push((time, raw_time));
            }
            dose_rec.push(row_seq);
            dose_raw.push(raw_time);
            dose_implied.push(false);
            if occ_col.is_some() {
                dose_occasions.push(occ);
            }
            if any_tv {
                dose_covariates.push(locf_state.clone());
            }
            // Advance the occasion watermark past this dose's *end* (start +
            // duration), so the next restarting occasion does not land inside its
            // dosing window. It sets how far a moved reset shifts, not whether it moves
            // (`max_rec_time`, #1609). Uses unlagged times: ALAG is unknown at parse time.
            let dose_end = {
                let d = doses.last().unwrap();
                d.time + d.duration
            };
            if dose_end > max_eff_time {
                max_eff_time = dose_end;
            }

            // ADDL expansion: add additional doses at time + k*II for k=1..=addl.
            let addl = addl_col
                .and_then(|c| row.get(c))
                .and_then(|s| parse_unsigned_cell::<usize>(s))
                .unwrap_or(0);
            if addl > 0 {
                if ii <= 0.0 {
                    if !addl_missing_ii_warned {
                        parse_warnings.push(format!(
                            "W_ADDL_MISSING_II subject {}: ADDL > 0 but II is zero or \
                             missing; additional doses not expanded",
                            id
                        ));
                        addl_missing_ii_warned = true;
                    }
                } else {
                    for k in 1..=(addl as u32) {
                        // Rounded once, as NONMEM does, so a record written at this
                        // dose's `TIME` sees it when NONMEM's does (`nonmem_anchor/addl_round`).
                        let raw_addl_time = (k as f64).mul_add(ii, raw_time);
                        let addl_time = raw_addl_time + time_offset;
                        // Same construction as the primary dose (`dose_for_rate_mode`),
                        // never steady-state itself.
                        doses.push(dose_for_rate_mode(
                            addl_time, amt, cmt, rate, false, ii, rate_mode,
                        ));
                        if time_offset != 0.0 {
                            reset_period_times.push((addl_time, raw_addl_time));
                        }
                        dose_rec.push(row_seq);
                        dose_raw.push(raw_addl_time);
                        dose_implied.push(true);
                        if occ_col.is_some() {
                            dose_occasions.push(occ);
                        }
                        // The parent row's snapshot for now. Once every record is read,
                        // the pass after the dose sort replaces it with the snapshot of
                        // the record that ends this dose's interval (#1909).
                        if any_tv {
                            dose_covariates.push(locf_state.clone());
                        }
                        // Fold each expanded dose's end into the watermark so the next
                        // restarting occasion is shifted past the whole ADDL train
                        // (#195): boluses aren't gated by reset_floor. A reset that does
                        // not move drops the train's later doses instead (#1609).
                        let addl_end = {
                            let d = doses.last().unwrap();
                            d.time + d.duration
                        };
                        if addl_end > max_eff_time {
                            max_eff_time = addl_end;
                        }
                    }
                }
            }

            // The row's doses are counted after the cancelled ones are dropped (#1009).
            if let Some(cause) = &cmt_default_cause {
                cmt_defaults.record_dose(cause);
                defaulted_dose_rows.push(row_seq);
            }
        } else if evid == 0 && mdv == 0 {
            // Observation record
            let dv = parse_f64(row.get(dv_col).map(|s| s.as_str()).unwrap_or("0"));
            // Resolved as the dose path does; counted only after `skip_missing_dv`
            // is known, so a dropped row is not reported.
            let (cmt, cmt_default_cause) = resolve_row_cmt(row, cmt_col);

            // A missing DV means "no observation" for fitting: `parse_f64` gave `0.0`,
            // so a forgotten MDV would inject a phantom row. Skip and count it for
            // W_MISSING_DV (#258); under `KeepAsDesign` (#957) keep it as a design
            // point. Applies to every scored endpoint except the TTE `Event` arm.
            let dv_missing = is_missing_cell(row.get(dv_col).map(|s| s.as_str()).unwrap_or(""));
            let skip_missing_dv = dv_missing && routing.missing_dv == MissingDvPolicy::Skip;
            // A present non-number DV (#1501): every endpoint reads DV, so check it
            // before routing.
            if let Some(cell) = unreadable_cell(row, Some(dv_col), &DV_CELL) {
                return Err(unreadable_cell_error(id, &row_at(raw_time), &DV_CELL, cell, "DV"));
            }
            // NONMEM has no endpoint kinds: an endpoint row, or one skipped for its missing DV
            // as MDV=1, is a record whose `$PK` runs and whose snapshot governs the interval
            // ending at it, as an `EVID=2` row's does (#2368). A subject with no record other
            // than endpoint rows keeps none of them, so it still integrates from 0
            // (`subject_integration_start`): the post-pass after this loop decides that from
            // the whole subject, never from file position (#3095). A TTE row is never skipped
            // for its DV (see above).
            let tte = routing.tte.contains(&cmt);
            if skip_missing_dv && !tte {
                push_pk_only!();
            } else if tte || routing.integer_kind(cmt).is_some() {
                push_pk_only!();
                endpoint_pk_only += 1;
            }

            // Route a TTE / discrete-state / count CMT to `obs_records` (disjoint
            // sets, validated up front); only the TTE arm is `survival`-gated.
            if tte {
                #[cfg(feature = "survival")]
                {
                    use crate::types::{EventType, ObsRecord};
                    // An unparseable TENTRY read as 0, i.e. no left truncation (#1501).
                    if let Some(cell) = unreadable_cell(row, _tentry_col, &TENTRY_CELL) {
                        return Err(unreadable_cell_error(
                            id,
                            &row_at(raw_time),
                            &TENTRY_CELL,
                            cell,
                            "TENTRY",
                        ));
                    }
                    let raw_entry = _tentry_col
                        .and_then(|c| row.get(c))
                        .map(|s| parse_f64(s))
                        .unwrap_or(0.0)
                        .max(0.0);
                    if raw_entry > time + 1e-12 {
                        tentry_after_event.push((raw_entry, time, cmt));
                        continue;
                    }
                    let entry_time = raw_entry;
                    if any_tv {
                        endpoint_covariates.push(locf_state.clone());
                    }
                    // DV must be an integer code (0/1/2).  Reject fractional values
                    // explicitly: a DV of 1.9 would silently truncate to 1 (Exact event),
                    // misclassifying a censored observation.
                    let dv_rounded = dv.round();
                    if (dv - dv_rounded).abs() > 1e-9 {
                        return Err(format!(
                            "Subject {id}: TTE endpoint CMT={cmt} has non-integer DV={dv} \
                             at TIME={time}; DV must be 0 (right-censored), \
                             1 (exact event), or 2 (interval-censored right bound)"
                        ));
                    }
                    let dv_code = dv_rounded as i64;
                    match dv_code {
                        0 => {
                            // DV=0: tentatively a right-censored event, or left-bound of
                            // interval-censored pair. Save as pending; flush on next row.
                            // Flush any existing pending for this CMT first.
                            if let Some((t_left, e_left, r_left)) =
                                take_tte_pending(&mut tte_pending, cmt)
                            {
                                obs_records.push(ObsRecord::Event {
                                    time: t_left,
                                    event_type: EventType::RightCensored,
                                    entry_time: e_left,
                                    cmt,
                                });
                                record_rows.push(r_left);
                            }
                            tte_pending.push((cmt, (time, entry_time, file_row)));
                        }
                        1 => {
                            // DV=1: exact event. Flush any pending left for this CMT.
                            if let Some((t_left, e_left, r_left)) =
                                take_tte_pending(&mut tte_pending, cmt)
                            {
                                obs_records.push(ObsRecord::Event {
                                    time: t_left,
                                    event_type: EventType::RightCensored,
                                    entry_time: e_left,
                                    cmt,
                                });
                                record_rows.push(r_left);
                            }
                            obs_records.push(ObsRecord::Event {
                                time,
                                event_type: EventType::Exact,
                                entry_time,
                                cmt,
                            });
                            record_rows.push(file_row);
                        }
                        2 => {
                            // DV=2: interval-censored right-bound. Must follow a DV=0.
                            let pending = take_tte_pending(&mut tte_pending, cmt);
                            let left = pending.ok_or_else(|| {
                                format!(
                                    "Subject {id}: DV=2 row at TIME={time} on CMT={cmt} \
                                     not preceded by a DV=0 row on the same CMT — \
                                     DV=2 marks the right bound of an interval-censored event"
                                )
                            })?;
                            let (t_left, e_left, _) = left;
                            obs_records.push(ObsRecord::Event {
                                time,
                                event_type: EventType::IntervalCensored {
                                    left: t_left,
                                    right: time,
                                },
                                entry_time: e_left,
                                cmt,
                            });
                            record_rows.push(file_row);
                        }
                        other => {
                            return Err(format!(
                                "Subject {id}: TTE endpoint CMT={cmt} has DV={other} \
                                 at TIME={time}; valid DV codes are 0 (right-censored), \
                                 1 (exact event), 2 (interval-censored right bound)"
                            ));
                        }
                    }
                }
                // No fallback arm needed: `routing.tte` is always empty when the
                // `survival` feature is off (its only producer is a TTE endpoint),
                // so this branch is never entered in that build.
            } else if let Some(kind) = routing.integer_kind(cmt) {
                // Integer-coded observation (discrete state or count): a missing DV is
                // skipped as MDV=1 (#258); otherwise `checked_integer_dv` (#192).
                if dv_missing {
                    missing_dv_rows += 1;
                }
                if skip_missing_dv {
                    continue;
                }
                if any_tv {
                    endpoint_covariates.push(locf_state.clone());
                }
                // Design row under `KeepAsDesign`: write the endpoint's registered
                // placeholder code (no user DV to check), which must still be
                // decodable by the endpoint.
                let magnitude = if dv_missing {
                    routing.design_states.get(&cmt).copied().unwrap_or(0) as f64
                } else {
                    checked_integer_dv(dv, kind, id, cmt, time)?
                };
                obs_records.push(match kind {
                    IntDvKind::DiscreteState => crate::types::ObsRecord::DiscreteState {
                        time,
                        raw_time,
                        state: magnitude as usize,
                        cmt,
                    },
                    IntDvKind::Count => crate::types::ObsRecord::Count {
                        time,
                        raw_time,
                        count: magnitude as u32,
                        cmt,
                    },
                });
                record_rows.push(file_row);
            } else {
                // Gaussian path. A missing DV (`.`/`NA`/blank) is skipped as MDV=1
                // (see the `dv_missing` note above; #258) so a forgotten MDV never
                // injects a phantom zero observation.
                if dv_missing {
                    missing_dv_rows += 1;
                }
                if skip_missing_dv {
                    continue;
                }
                // Design row under `KeepAsDesign` (#957): `NaN`, never a measured zero.
                let dv = if dv_missing { f64::NAN } else { dv };
                // Where a non-flag `CENS` is an error (#1496): a filter-kept scored
                // Gaussian row. A design row with no DV (`KeepAsDesign`) is never
                // scored, so there the cell reads as 0 and is not warned about, and
                // a file that fits can be simulated from.
                let (cens_flag, cens_cell) = match resolve_row_cens(row, cens_col) {
                    CensCell::Flag(flag, cell) => (flag, cell),
                    CensCell::NotWhole(cell) if dv_missing => (0, cell),
                    CensCell::NotWhole(cell) => {
                        return Err(cens_not_whole_error(id, raw_time, cell));
                    }
                };
                obs_times.push(time);
                note_filled_cells(&mut filled_cells, &filled_watch, row, raw_time);
                obs_rec.push(row_seq);
                obs_rows.push(file_row);
                obs_raw_times.push(raw_time);
                observations.push(dv);
                obs_cmts.push(cmt);
                // Only -1/0/1 are codes; under M3 other whole numbers are scored by
                // sign, so warn once per subject per sign. Not on a design row.
                if !dv_missing && !matches!(cens_flag, -1 | 0 | 1) {
                    let warned = &mut cens_unexpected_warned[usize::from(cens_flag < 0)];
                    if !*warned {
                        parse_warnings.push(cens_unexpected_warning(id, cens_flag, cens_cell));
                        *warned = true;
                    }
                }
                cens.push(cens_flag);
                if occ_col.is_some() {
                    occasions.push(occ);
                }
                if fremtype_col.is_some() {
                    // An unparseable FREMTYPE read as 0, i.e. the PK observation (#1501).
                    if let Some(cell) = unreadable_cell(row, fremtype_col, &FREMTYPE_CELL) {
                        return Err(unreadable_cell_error(
                            id,
                            &row_at(raw_time),
                            &FREMTYPE_CELL,
                            cell,
                            "FREMTYPE",
                        ));
                    }
                    let ft = fremtype_col
                        .and_then(|c| row.get(c))
                        .and_then(|s| parse_unsigned_cell::<u16>(s))
                        .unwrap_or(0);
                    fremtype.push(ft);
                }
                if l2_col.is_some() {
                    // NONMEM writes L2 as an integer id; a blank / unparsable
                    // cell means "ungrouped" (0), matching the empty-vector case.
                    let l2 =
                        l2_col.and_then(|c| row.get(c)).and_then(|s| parse_l2_id(s)).unwrap_or(0);
                    obs_l2.push(l2);
                }
                if any_tv {
                    obs_covariates.push(locf_state.clone());
                }
            }

            // Count the defaulted compartment **last** (#1009): reaching here means
            // the row became an observation (missing-DV and malformed TTE rows
            // `continue`d above, as unscored records).
            if let Some(cause) = &cmt_default_cause {
                cmt_defaults.record_obs(cause);
            }
        } else if evid == 2 || (evid == 0 && mdv != 0) {
            // A non-dose unscored record (EVID=2, or EVID=0 with MDV=1): NONMEM runs
            // $PK here with this row's covariates, so it becomes a pk-only event the
            // walkers use to refresh `current_pk` without touching the state.
            //
            // The time is kept for every subject, the snapshot only with TV
            // covariates (#1809): NONMEM starts the system at the first record of
            // any type, and `subject_integration_start` reads `pk_only_times`.
            //
            // An `EVID=2` row with a `CMT` is also a compartment on/off record
            // (#2732); it stays a pk-only row.
            if evid == 2 {
                let on_cmt =
                    cmt_col.and_then(|c| row.get(c)).and_then(|s| match parse_cmt_cell(s) {
                        CmtCell::Value(n) if n > 0 => Some(n),
                        _ => None,
                    });
                if let Some((n, on)) = off_cmt.map(|n| (n, false)).or(on_cmt.map(|n| (n, true))) {
                    cmt_toggles.push(crate::types::CmtToggle {
                        pk_only: pk_only_times.len(),
                        state: n - 1,
                        on,
                    });
                }
            }
            push_pk_only!();
        }
    }

    // ── A subject of endpoint rows only keeps none of them as records (#3095) ──
    // Such a subject integrates from 0 as before; one with any other record (dose,
    // observation, reset or unscored row) keeps every endpoint row, as NONMEM does. Only
    // endpoint rows can be noted in `filled_cells` then, so it is cleared with them.
    let has_record = !(doses.is_empty()
        && obs_rec.is_empty()
        && reset_rec.is_empty()
        && endpoint_pk_only == pk_only_rec.len());
    if !has_record {
        pk_only_times.clear();
        pk_only_raw_times.clear();
        pk_only_rec.clear();
        pk_only_covariates.clear();
        pk_only_occasions.clear();
        filled_cells.clear();
    }
    #[cfg(feature = "survival")]
    parse_warnings.extend(
        tentry_after_event.into_iter().map(|w| tentry_after_event_warning(id, w, has_record)),
    );

    // Sort doses by time, keeping dose_occasions and dose_covariates in sync.
    let obs_at = obs_times.iter().zip(&obs_raw_times);
    let pk_only_at = pk_only_times.iter().zip(&pk_only_raw_times);
    let records = obs_at.chain(pk_only_at).map(|(&t, &raw)| (t, raw));
    order_implied_doses(&mut doses, &dose_raw, &dose_implied, &reset_times, records);
    let cancelled = cancelled_by_steady_state(&doses, &dose_rec, &dose_implied);
    let mut perm: Vec<usize> = (0..doses.len()).filter(|&i| !cancelled[i]).collect();
    perm.cold_sort_by(&|&a, &b| doses[a].time.partial_cmp(&doses[b].time).unwrap());
    cmt_defaults.n_dose_events +=
        perm.iter().filter(|&&i| defaulted_dose_rows.binary_search(&dose_rec[i]).is_ok()).count();
    let mut sorted_doses: Vec<DoseEvent> = perm.iter().map(|&i| doses[i].clone()).collect();
    let sorted_dose_rec: Vec<usize> = perm.iter().map(|&i| dose_rec[i]).collect();
    let mut sorted_dose_occ: Vec<u32> = if occ_col.is_some() {
        perm.iter().map(|&i| dose_occasions[i]).collect()
    } else {
        Vec::new()
    };
    let mut sorted_dose_cov: Vec<HashMap<String, f64>> = if any_tv {
        perm.iter().map(|&i| dose_covariates[i].clone()).collect()
    } else {
        Vec::new()
    };

    // ADDL trains make the table out of engine order; `param_time_at` binary-searches
    // it. An EVID=4 row is kept once. Sorted before the #1909 pass reads it.
    reset_period_times.cold_sort_by(&|a, b| a.0.total_cmp(&b.0));
    reset_period_times.dedup();

    // ── An ADDL-implied dose runs under the `$PK` of the record that governs it (#1909) ──
    // NONMEM runs no `$PK` at an implied dose: the advance across it uses the next
    // event record at or after it in (TIME, file order), whose `F`, `TIME` and `OCC`
    // the dose takes; only its lag is the parent row's (`nonmem_anchor/addl_*`).
    // Giving the implied dose that record's snapshot makes the engines' rule match
    // NONMEM's (the parent's snapshot was 10–30 % off in `nonmem_anchor/addl_tie`).
    // The parent's index goes on the dose (`DoseEvent::implied`) for the lag
    // (`pk::inherit_parent_dose_attrs`). Resets are records like any other here; an
    // implied dose with no later record keeps its parent's inputs.
    let sorted_implied: Vec<bool> = perm.iter().map(|&i| dose_implied[i]).collect();
    // Implied doses governed by an observation / pk-only row, as `(dose, record)`: the
    // #1810 / #614 passes below may still move that record's engine time one ULP, so
    // `ImpliedDose::gov_time` is re-read from it once they have run (#2371).
    let mut gov_by_obs: Vec<(usize, usize)> = Vec::new();
    let mut gov_by_pk_only: Vec<(usize, usize)> = Vec::new();
    // ... and by a reset, which the #614 pass may move one ULP with a trough (#2728).
    let mut gov_by_reset: Vec<(usize, usize)> = Vec::new();
    if sorted_implied.contains(&true) {
        #[derive(Clone, Copy)]
        enum Rec {
            Dose(usize),
            Obs(usize),
            PkOnly(usize),
            Reset(usize),
        }
        let written_at = |t: f64| crate::types::period_written_time(&reset_period_times, t);
        for k in (0..sorted_doses.len()).filter(|&k| sorted_implied[k]) {
            let t = sorted_doses[k].time;
            // The explicit dose of the same row: the train's head.
            let Some(parent) = (0..sorted_doses.len())
                .find(|&d| !sorted_implied[d] && sorted_dose_rec[d] == sorted_dose_rec[k])
            else {
                continue;
            };
            // The first record at or after `t` by (time, row), over every kind.
            let doses_at = (0..sorted_doses.len())
                .filter(|&d| !sorted_implied[d])
                .map(|d| (sorted_doses[d].time, sorted_dose_rec[d], Rec::Dose(d)));
            let obs_at = (0..obs_times.len()).map(|j| (obs_times[j], obs_rec[j], Rec::Obs(j)));
            let pk_only_at = (0..pk_only_times.len())
                .map(|m| (pk_only_times[m], pk_only_rec[m], Rec::PkOnly(m)));
            let resets_at =
                (0..reset_times.len()).map(|r| (reset_times[r], reset_rec[r], Rec::Reset(r)));
            let governing = doses_at
                .chain(obs_at)
                .chain(pk_only_at)
                .chain(resets_at)
                .filter(|&(u, _, _)| u >= t)
                .min_by(|a, b| a.0.total_cmp(&b.0).then(a.1.cmp(&b.1)))
                .map(|(_, _, rec)| rec);
            let Some(rec) = governing else {
                sorted_doses[k].implied = Some(crate::types::ImpliedDose {
                    parent,
                    param_time: written_at(sorted_doses[parent].time),
                    gov_time: sorted_doses[parent].time,
                });
                continue;
            };
            let (param_time, gov_time) = match rec {
                Rec::Dose(d) => (written_at(sorted_doses[d].time), sorted_doses[d].time),
                Rec::Obs(j) => (obs_raw_times[j], obs_times[j]),
                Rec::PkOnly(m) => (pk_only_raw_times[m], pk_only_times[m]),
                Rec::Reset(r) => (written_at(reset_times[r]), reset_times[r]),
            };
            sorted_doses[k].implied =
                Some(crate::types::ImpliedDose { parent, param_time, gov_time });
            match rec {
                Rec::Obs(j) => gov_by_obs.push((k, j)),
                Rec::PkOnly(m) => gov_by_pk_only.push((k, m)),
                Rec::Reset(r) => gov_by_reset.push((k, r)),
                Rec::Dose(_) => {}
            }
            if any_tv {
                sorted_dose_cov[k] = match rec {
                    Rec::Dose(d) => sorted_dose_cov[d].clone(),
                    Rec::Obs(j) => obs_covariates[j].clone(),
                    Rec::PkOnly(m) => pk_only_covariates[m].clone(),
                    Rec::Reset(r) => reset_covariates[r].clone(),
                };
            }
            if occ_col.is_some() {
                let occ = match rec {
                    Rec::Dose(d) => sorted_dose_occ.get(d),
                    Rec::Obs(j) => occasions.get(j),
                    Rec::PkOnly(m) => pk_only_occasions.get(m),
                    Rec::Reset(r) => reset_occasions.get(r),
                }
                .copied();
                if let Some(occ) = occ {
                    sorted_dose_occ[k] = occ;
                }
            }
        }
    }

    // Resets are already ascending (the occasion shift), so this permutation is the
    // identity today; kept so the covariate snapshots ride any reorder (#1133), and
    // skipped while the order holds.
    if !reset_times.windows(2).all(|w| w[0] <= w[1]) {
        let mut rperm: Vec<usize> = (0..reset_times.len()).collect();
        rperm.cold_sort_by(&|&a, &b| {
            reset_times[a].partial_cmp(&reset_times[b]).unwrap_or(std::cmp::Ordering::Equal)
        });
        reset_times = rperm.iter().map(|&i| reset_times[i]).collect();
        reset_restart = rperm.iter().map(|&i| reset_restart[i]).collect();
        if any_tv {
            reset_covariates = rperm.iter().map(|&i| reset_covariates[i].clone()).collect();
        }
        if occ_col.is_some() {
            reset_occasions = rperm.iter().map(|&i| reset_occasions[i]).collect();
        }
    }

    // A subject that never turns a compartment off has nothing to turn on: its `EVID=2`
    // rows with a `CMT` are the covariate markers they always were, and it keeps the
    // engine it always took.
    if cmt_toggles.iter().all(|c| c.on) {
        cmt_toggles.clear();
    }
    let dose_ties: Vec<(f64, usize)> =
        sorted_doses.iter().zip(&sorted_dose_rec).map(|(d, &r)| (d.time, r)).collect();
    // Flush pending TTE left-bounds as right-censored events (censored at the last
    // observation), in data-row order.
    #[cfg(feature = "survival")]
    for (cmt, (t_left, e_left, r_left)) in tte_pending {
        obs_records.push(crate::types::ObsRecord::Event {
            time: t_left,
            event_type: crate::types::EventType::RightCensored,
            entry_time: e_left,
            cmt,
        });
        record_rows.push(r_left);
    }
    // Each record's place in a tie, on the `row_seq` scale of `obs_rec` and `dose_rec`.
    let record_seq: Vec<usize> = record_rows.iter().map(|r| r - first_row - 1).collect();

    // Ties the on/off pass orders; the #2568 pass leaves them to it.
    let toggle_tie_times: Vec<f64> = cmt_toggles.iter().map(|c| pk_only_times[c.pk_only]).collect();
    order_cmt_toggle_ties(
        &cmt_toggles,
        &dose_ties,
        &reset_times,
        (&mut obs_times, &obs_rec),
        (&mut pk_only_times, &pk_only_rec),
        (&mut obs_records, &record_seq),
    )
    .map_err(|t| {
        format!(
            "E_CMT_TOGGLE_TIE: subject {id}: a compartment on/off row at engine time {t} is \
             listed between records ferx cannot place around it (two doses, or a reset and a \
             dose, at the same `TIME`). Give the on/off row its own `TIME`."
        )
    })?;

    // ── Honor NONMEM record order for the record that ends an interval (#1810) ──
    // NONMEM advances into a shared TIME once, at the first record there in file
    // order, under its `$PK`. The engines order ties by kind (`kind_order`: Reset <
    // DoseRecord < Dose < PkOnly < Obs). This pass covers the two pk-only ties #614
    // leaves out: an observation listed before a pk-only row, and a pk-only row
    // listed before a dose. The first record moves one ULP below the tie (enough,
    // since an observation sorts last); two observations may then sit one ULP apart
    // (`ode::predictions::segment_saveat`).
    //
    // Ties carrying a reset are left alone. SS doses are not exempt (#2510,
    // `nonmem_anchor/dtmm_ss_record_order.ctl`). Doses do not move here (only in the
    // #2568 pass below); `obs_raw_times` keep the written TIME. Runs before #614.
    if !pk_only_times.is_empty() {
        let mut tie_times = pk_only_times.clone();
        tie_times.sort_by(f64::total_cmp);
        tie_times.dedup();
        for t in tie_times {
            if reset_times.contains(&t) {
                continue;
            }
            // The first record of each kind at `t`, in file order. Each vector was filled
            // in file order, so its first entry at `t` is that kind's first record.
            let Some(m) = pk_only_times.iter().position(|&u| u == t) else {
                continue;
            };
            let pk_rec = pk_only_rec[m];
            let obs_first = obs_times.iter().position(|&u| u == t);
            let dose_first_rec = sorted_doses
                .iter()
                .zip(&sorted_dose_rec)
                .filter(|(d, _)| d.time == t)
                .map(|(_, &r)| r)
                .min();
            let before_doses = |rec: usize| dose_first_rec.is_none_or(|r| rec < r);
            match obs_first {
                // An observation is the first record: the engines would put the pk-only
                // row (and any dose, which #614 handles alike) ahead of it.
                Some(j) if obs_rec[j] < pk_rec && before_doses(obs_rec[j]) => {
                    obs_times[j] = t.next_down();
                }
                // The pk-only row precedes a dose, so it is the first record (an
                // earlier observation took the arm above).
                _ if dose_first_rec.is_some() && before_doses(pk_rec) => {
                    pk_only_times[m] = t.next_down();
                }
                _ => {}
            }
        }
    }

    // ── Honor NONMEM record order for a same-TIME observation/dose ──────────
    // An observation listed BEFORE a dose at the same TIME is a trough and must not
    // see it; the solvers place the dose first (`kind_order`, and `t_eff <= t` in
    // superposition), which turned troughs into peaks (infliximab run55: OFV 3751 vs
    // NONMEM 662). A "pure trough" (every coincident dose after it in the file) is
    // nudged one ULP below the dose; `obs_raw_times` are untouched.
    //
    // SS doses are included (#2510, `nonmem_anchor/dtmm_ss_record_order.ctl`): one
    // ULP below reads the carried state, as NONMEM does.
    //
    // A reset at the tie moves with the observation (#2728): it is always the tie's
    // first record, and moved alone the observation would read the pre-reset state
    // (#2728 fixture: OFV 1007 vs NONMEM 38.8). The reset keeps its written `TIME`
    // for `$PK` (`reset_period_times`).
    //
    // A non-Gaussian record moves the same way, except at a reset tie (#3593). There the
    // #2568 pass below runs the record and the reset `RESET_TIE_GAP` before the tie: the
    // engines read a hazard on the reset's time from the state after a dose one ULP later,
    // and a reset needs the gap from a later event, as for #3470.
    let mut moved_reset_ties: Vec<f64> = Vec::new();
    for j in 0..obs_times.len() {
        let t = obs_times[j];
        if reads_before_tie_doses(t, obs_rec[j], &sorted_doses, &sorted_dose_rec) {
            obs_times[j] = t.next_down();
            if reset_times.contains(&t) && !moved_reset_ties.contains(&t) {
                moved_reset_ties.push(t);
            }
        }
    }
    for i in 0..obs_records.len() {
        let t = record_time(&obs_records[i]);
        if !reset_times.contains(&t)
            && reads_before_tie_doses(t, record_seq[i], &sorted_doses, &sorted_dose_rec)
        {
            set_record_time(&mut obs_records[i], t.next_down());
        }
    }
    // Both the reset's new engine time and the tie's need a `reset_period_times` row,
    // else a dose at the tie would be read one ULP late.
    for t in moved_reset_ties {
        let written = crate::types::period_written_time(&reset_period_times, t);
        for r in reset_times.iter_mut().filter(|r| **r == t) {
            *r = t.next_down();
        }
        reset_period_times.push((t.next_down(), written));
        reset_period_times.push((t, written));
        reset_period_times.cold_sort_by(&|a, b| a.0.total_cmp(&b.0));
        reset_period_times.dedup();
    }

    // ── A dose listed after a co-timed record that must not see it (#2568) ──
    // The passes above move a record below a tie; they cannot place one after the first
    // dose and before the second, and leave a non-Gaussian record at a reset tie alone.
    // Here the part of the tie before such a dose moves down instead, and keeps its
    // written `TIME` for `$PK`.
    let written_before = reset_period_times.clone();
    let written = |e: f64| crate::types::period_written_time(&written_before, e);
    let moved = order_dose_after_record_ties(
        &mut sorted_doses,
        &sorted_dose_rec,
        &toggle_tie_times,
        (&mut pk_only_times, &mut reset_times),
        (&mut obs_times, &obs_rec),
        (&mut obs_records, &record_seq),
    )
    .map_err(|r| match r {
        // The colliding event written at the tie's own `TIME` is a record the #3470 shift
        // left `RESET_TIE_GAP` before a reset there; rounding cannot separate the two.
        TieRefusal::TooClose(t, u, below) if written(u) == written(t) => {
            let (shift, reach) = (t - u, t - below);
            let t = written(t);
            format!(
                "E_TIE_TOO_CLOSE: subject {id}: at `TIME` {t} a reset is listed after another \
                 record, so ferx runs the reset and the rows after it {shift:.1e} later. \
                 A dose there is listed after a record that must not see it, and the records \
                 before that dose would have to run {reach:.1e} earlier, back onto the \
                 record before the reset, so ferx cannot order the rows between the reset and \
                 the dose. Give the reset its own `TIME`."
            )
        }
        TieRefusal::TooClose(t, _, below) => {
            let reach = t - below;
            let t = written(t);
            format!(
                "E_TIE_TOO_CLOSE: subject {id}: at `TIME` {t} a dose is listed after a \
                 co-timed record that must not see it, so ferx runs the records before that \
                 dose up to {reach:.1e} earlier, and another event of the subject was written \
                 within {reach:.1e} before {t}. Round the two `TIME`s apart or onto one value."
            )
        }
        TieRefusal::Toggle(t) => {
            let t = written(t);
            format!(
                "E_CMT_TOGGLE_TIE: subject {id}: at `TIME` {t} a dose is listed after a \
                 co-timed record that must not see it, and a compartment on/off row shares \
                 that `TIME`; ferx cannot order both. Give the on/off row its own `TIME`."
            )
        }
    })?;
    for (t, level) in moved {
        reset_period_times.push((level, written(t)));
    }
    reset_period_times.cold_sort_by(&|a, b| a.0.total_cmp(&b.0));
    reset_period_times.dedup();

    // An implied dose's occasion is read at its governing record's engine time
    // after the passes above (#2371), which only move times in place.
    for (k, j) in gov_by_obs {
        if let Some(i) = sorted_doses[k].implied.as_mut() {
            i.gov_time = obs_times[j];
        }
    }
    for (k, m) in gov_by_pk_only {
        if let Some(i) = sorted_doses[k].implied.as_mut() {
            i.gov_time = pk_only_times[m];
        }
    }
    for (k, r) in gov_by_reset {
        if let Some(i) = sorted_doses[k].implied.as_mut() {
            i.gov_time = reset_times[r];
        }
    }
    let endpoint_occasions: Vec<u32> = if occ_col.is_some() {
        record_seq.iter().map(|&r| row_occ[r]).collect()
    } else {
        Vec::new()
    };

    Ok((
        Subject {
            obs_rgroup: Vec::new(),
            id: id.to_string(),
            doses: sorted_doses,
            obs_times,
            obs_raw_times,
            observations,
            obs_cmts,
            covariates,
            dose_covariates: sorted_dose_cov,
            obs_covariates,
            pk_only_times,
            pk_only_raw_times,
            reset_period_times,
            pk_only_covariates,
            // From the final `reset_times`: a later pass can move a reset one ULP (#2728).
            restart_times: reset_times
                .iter()
                .zip(&reset_restart)
                .filter(|(_, &r)| r)
                .map(|(&t, _)| t)
                .collect(),
            reset_times,
            reset_covariates,
            cmt_toggles,
            reset_occasions,
            pk_only_occasions,
            cens,
            occasions,
            obs_l2,
            dose_occasions: sorted_dose_occ,
            fremtype,
            obs_records,
            obs_rows,
            record_rows,
            endpoint_covariates,
            endpoint_occasions,
            filled_cells,
            simulated_mixnum: None,
        },
        occ_parse_failures,
        missing_dv_rows,
        SubjectExclusion {
            n_obs_excluded: excl_n_obs,
            obs_cmts: excl_obs_cmts,
            n_dose_excluded: excl_n_dose,
            n_other_excluded: excl_n_other,
            fired: excl_fired,
            rows: excl_rows,
        },
        parse_warnings,
        amt_ignored_rows,
        cmt_defaults,
    ))
}

#[cfg(test)]
#[path = "datareader_tests.rs"]
pub mod tests;
