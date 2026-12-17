use std::collections::HashMap;

/// A single comparison: `column op value`.
#[derive(Debug, Clone)]
pub struct FilterExpr {
    /// The column as written; after `FilterClause::resolve_columns`, the data
    /// header a covariate read resolved to (#3493).
    col: String,
    /// The standard column `col` names (matched case-insensitively once, at parse),
    /// or `None` for a covariate column.
    role: Option<Role>,
    op: CmpOp,
    rhs: FilterValue,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum CmpOp {
    Eq,
    Ne,
    Lt,
    Le,
    Gt,
    Ge,
}

/// The standard NONMEM columns a filter reads (`is_standard_column`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Role {
    Id,
    Time,
    Dv,
    Evid,
    Amt,
    Cmt,
    Rate,
    Mdv,
    Cens,
    Ii,
    Ss,
    /// A reader-standard column with no [`RowContext`] field: a condition on it is
    /// an inert no-op.
    Addl,
}

impl Role {
    /// The standard column `col` names, in any case; `None` for a covariate.
    fn of(col: &str) -> Option<Role> {
        let role = match col.to_ascii_lowercase().as_str() {
            "id" => Role::Id,
            "time" => Role::Time,
            "dv" => Role::Dv,
            "evid" => Role::Evid,
            "amt" => Role::Amt,
            "cmt" => Role::Cmt,
            "rate" => Role::Rate,
            "mdv" => Role::Mdv,
            "cens" => Role::Cens,
            "ii" => Role::Ii,
            "ss" => Role::Ss,
            "addl" => Role::Addl,
            _ => return None,
        };
        Some(role)
    }
}

#[derive(Debug, Clone)]
enum FilterValue {
    Num(f64),
    Str(String),
}

impl FilterExpr {
    fn parse_one(s: &str) -> Result<Self, String> {
        // Try each two-char operator first (order matters: `>=` before `>`).
        let ops: &[(&str, CmpOp)] = &[
            ("==", CmpOp::Eq),
            ("!=", CmpOp::Ne),
            (">=", CmpOp::Ge),
            ("<=", CmpOp::Le),
            (">", CmpOp::Gt),
            ("<", CmpOp::Lt),
        ];
        for (sym, op) in ops {
            if let Some(pos) = s.find(sym) {
                let col = s[..pos].trim().to_string();
                let role = Role::of(&col);
                let rhs_raw = s[pos + sym.len()..].trim();
                if col.is_empty() || rhs_raw.is_empty() {
                    return Err(format!(
                        "malformed filter expression '{}': column or value is empty",
                        s.trim()
                    ));
                }
                // String RHS: `"A"` or `'A'`. Require length >= 2 so a lone quote
                // (`\"` / `'`) does not underflow the `[1..len-1]` slice below.
                let is_equality = matches!(op, CmpOp::Eq | CmpOp::Ne);
                let is_quoted = rhs_raw.len() >= 2
                    && ((rhs_raw.starts_with('"') && rhs_raw.ends_with('"'))
                        || (rhs_raw.starts_with('\'') && rhs_raw.ends_with('\'')));
                let rhs = if is_quoted {
                    FilterValue::Str(rhs_raw[1..rhs_raw.len() - 1].to_string())
                } else if role == Some(Role::Id) && is_equality {
                    // ID is a string label, so equality compares it as a string —
                    // even when written bare (`ID == 3`), so `ID == 003` matches
                    // only the cell `003`. An ordered comparison (`ID > 1200`,
                    // NONMEM's `IGNORE=(ID.GT.1200)`, #3641) falls through to the
                    // numeric branch below and compares the ID as a number; the
                    // reader refuses it when some ID in the data is not a number.
                    FilterValue::Str(rhs_raw.to_string())
                } else if let Some(n) = rhs_raw.parse::<f64>().ok().filter(|n| n.is_finite()) {
                    FilterValue::Num(n)
                } else if is_equality {
                    // Bare (unquoted) string label compared for equality, e.g.
                    // NONMEM's `IGNORE(C.EQ.C)` (drop rows whose `C` column holds
                    // the literal label `C`). Case is preserved so it matches the
                    // raw CSV cell. Ordered comparisons (<, <=, >, >=) against a
                    // non-numeric RHS remain an error (handled below).
                    //
                    // A non-finite numeric spelling (`NaN`, `inf`, `infinity`)
                    // falls through to here rather than the `Num` branch above: as
                    // a numeric literal it could never match (NaN compares false to
                    // everything; an `inf` cell is missing-coded), so an unquoted
                    // such token is treated as a literal label string instead.
                    FilterValue::Str(rhs_raw.to_string())
                } else {
                    return Err(format!(
                        "malformed filter expression '{}': right-hand side '{}' is not a \
                         number (ordered comparisons <, <=, >, >= require a numeric value)",
                        s.trim(),
                        rhs_raw
                    ));
                };
                // A string RHS against a standard NONMEM column (all of which are
                // numeric) can never match, so it would silently exclude nothing.
                // `DV == 0.O01` (letter O) or `EVID == abc` are far more likely a
                // typo than intent — reject at parse time so the user gets a clear
                // error instead of a no-op fit on unfiltered data. ID is exempt: it
                // is itself a string label and is compared as one.
                if role == Some(Role::Id) && matches!(rhs, FilterValue::Str(_)) && !is_equality {
                    return Err(format!(
                        "filter expression '{}': an ordered comparison (<, <=, >, >=) on ID \
                         compares it as a number, so its value must be an unquoted number \
                         (got '{}'); use == / != or ignore_subjects to match an ID label.",
                        s.trim(),
                        rhs_raw
                    ));
                }
                if matches!(rhs, FilterValue::Str(_)) && role.is_some_and(|r| r != Role::Id) {
                    return Err(format!(
                        "filter expression '{}': '{}' is a numeric column, so its value must be \
                         numeric (got '{}'). Check for a typo in the value.",
                        s.trim(),
                        col,
                        rhs_raw
                    ));
                }
                return Ok(FilterExpr { col, role, op: *op, rhs });
            }
        }
        // No operator. Accept a lone column name as shorthand for the NONMEM
        // `IGNORE=C` comment-flag idiom: `ignore = C` means "drop rows whose `C`
        // column holds the literal label `C`", i.e. it expands to `C == C`. Only a
        // single bare identifier qualifies; anything else is a malformed clause.
        let t = s.trim();
        if !t.is_empty()
            && t.chars().next().is_some_and(|c| c.is_ascii_alphabetic() || c == '_')
            && t.chars().all(|c| c.is_ascii_alphanumeric() || c == '_')
        {
            return Ok(FilterExpr {
                col: t.to_string(),
                role: Role::of(t),
                op: CmpOp::Eq,
                rhs: FilterValue::Str(t.to_string()),
            });
        }
        Err(format!(
            "malformed filter expression '{}': no comparison operator found (==, !=, >=, <=, >, <)",
            s.trim()
        ))
    }

    fn eval(&self, ctx: &RowContext<'_>) -> bool {
        let col = self.col.as_str();
        match &self.rhs {
            FilterValue::Num(rhs) => {
                let lhs = match self.role {
                    // An ordered comparison on ID (#3641). The reader refuses the
                    // filter when an ID in the data is not a number
                    // (`SelectionFilter::check_numeric_ids`), so the `NaN` here
                    // (which never matches) is reached only by a direct caller.
                    Some(Role::Id) => ctx.id.parse::<f64>().unwrap_or(f64::NAN),
                    Some(Role::Time) => ctx.time,
                    Some(Role::Dv) => ctx.dv,
                    Some(Role::Evid) => ctx.evid as f64,
                    Some(Role::Amt) => ctx.amt,
                    Some(Role::Cmt) => ctx.cmt as f64,
                    Some(Role::Rate) => ctx.rate,
                    Some(Role::Mdv) => ctx.mdv as f64,
                    Some(Role::Cens) => ctx.cens as f64,
                    Some(Role::Ii) => ctx.ii,
                    Some(Role::Ss) => ctx.ss as u8 as f64,
                    // A covariate column: an exact lookup of the header the reader
                    // resolved the read to (`resolve_columns`, #3493). A first
                    // case-insensitive hit in `HashMap` order read `BW` or `bw` at
                    // random, per subject, when the data had both.
                    Some(Role::Addl) | None => match ctx.covariates.get(col).copied() {
                        Some(v) => v,
                        // Unknown column: never fires (safe default).
                        None => return false,
                    },
                };
                cmp_f64(lhs, *rhs, self.op)
            }
            FilterValue::Str(rhs) => {
                let lhs: &str = match self.role {
                    Some(Role::Id) => ctx.id,
                    // Covariate column: compare the raw (possibly non-numeric) CSV
                    // cell as a string. This is what lets `IGNORE(C.EQ.C)` drop a
                    // comment row whose label column holds a literal `C`, which the
                    // numeric covariate map cannot represent. `col` is the resolved
                    // header and `str_covariates` is keyed by header (#3493). A
                    // string RHS against a standard numeric column is rejected at
                    // parse time, so only `id` and covariate columns reach here.
                    _ => match ctx.str_covariates.get(col) {
                        Some(v) => v.as_str(),
                        // Column absent for this row: never fires (safe default).
                        None => return false,
                    },
                };
                match self.op {
                    CmpOp::Eq => lhs == rhs,
                    CmpOp::Ne => lhs != rhs,
                    _ => false, // <, <=, >, >= on strings not supported
                }
            }
        }
    }
}

fn cmp_f64(lhs: f64, rhs: f64, op: CmpOp) -> bool {
    // Exact comparison. LHS (a CSV cell) and RHS (an expression literal) are both
    // parsed from decimal text, so `STUDY == 2` / `WT == 70.5` match exactly; an
    // absolute EPSILON band would instead wrongly equate small nonzero values to
    // zero and adjacent large integers to each other. A missing value arrives as
    // NaN and must never match: `==`/`<`/`<=`/`>`/`>=` against NaN are already
    // false, and `!=` is guarded so NaN does not spuriously satisfy it.
    match op {
        CmpOp::Eq => lhs == rhs,
        CmpOp::Ne => !lhs.is_nan() && lhs != rhs,
        CmpOp::Lt => lhs < rhs,
        CmpOp::Le => lhs <= rhs,
        CmpOp::Gt => lhs > rhs,
        CmpOp::Ge => lhs >= rhs,
    }
}

/// A single user-supplied expression string, which may contain one or more
/// `FilterExpr`s joined by `&&`. All sub-expressions must hold for the clause
/// to evaluate to `true`. Consistent with the existing ferx DSL which uses `&&`
/// (not `AND`/`OR` keywords) for boolean composition.
///
/// `||` within a string is rejected at parse time with a clear error message;
/// use multiple strings (via `c()` in R or repeated lines in `.ferx`) instead.
#[derive(Debug, Clone)]
pub struct FilterClause {
    exprs: Vec<FilterExpr>,
    /// Original string, preserved verbatim for logging.
    pub source: String,
}

impl FilterClause {
    /// Parse a user-supplied expression string.
    ///
    /// Accepts:
    /// - `"DV < 0.001"` (bare, from `.ferx` file) or `"\"DV < 0.001\""` (R
    ///   quoted string) — surrounding quotes are stripped.
    /// - `"BW >= 30 && BW < 48"` — `&&`-joined clauses; all must hold.
    ///
    /// Rejects:
    /// - `||` — parse error: use multiple strings instead.
    /// - `AND` / `OR` keyword forms — parse error: use `&&` / multiple strings.
    pub fn parse(raw: &str) -> Result<Self, String> {
        // Strip surrounding quotes (R passes "DV < 0.001" with quotes intact).
        // Require length >= 2 so a lone quote does not underflow the slice.
        let s = raw.trim();
        let s = if s.len() >= 2
            && ((s.starts_with('"') && s.ends_with('"'))
                || (s.starts_with('\'') && s.ends_with('\'')))
        {
            &s[1..s.len() - 1]
        } else {
            s
        };

        // Reject || early with a clear message.
        if s.contains("||") {
            return Err(format!(
                "filter expression '{}' contains '||': OR within a single expression is not \
                 supported. Use multiple ignore/accept conditions (c() in R, or repeated lines \
                 in [data_selection]) — each is an independent reason to exclude.",
                s
            ));
        }

        // Reject AND / OR keyword forms.
        {
            let upper = s.to_uppercase();
            for keyword in &[" AND ", " OR "] {
                if upper.contains(keyword) {
                    return Err(format!(
                        "filter expression '{}' contains keyword '{}': use '&&' for AND, \
                         or multiple conditions for OR.",
                        s,
                        keyword.trim()
                    ));
                }
            }
        }

        let source = s.to_string();
        let parts: Vec<&str> = s.split("&&").collect();
        let mut exprs = Vec::with_capacity(parts.len());
        for part in parts {
            exprs.push(FilterExpr::parse_one(part.trim())?);
        }
        Ok(FilterClause { exprs, source })
    }

    /// Returns `true` when all sub-expressions hold for the given row.
    pub fn eval(&self, ctx: &RowContext<'_>) -> bool {
        self.exprs.iter().all(|e| e.eval(ctx))
    }

    /// Whether this clause's outcome on `ctx` rests on any of `cols` (#1501).
    ///
    /// The clause is a conjunction, so a sub-expression that reads none of `cols`
    /// and fails makes the clause false whatever `cols` hold: `EVID == 2 && RATE ==
    /// 0` on an observation record is decided by `EVID` alone. The clause depends on
    /// `cols` when it reads one of them and every other sub-expression holds.
    pub(crate) fn depends_on(&self, ctx: &RowContext<'_>, cols: &[&str]) -> bool {
        // `cols` are reader role names (`time`, `cmt`, `fremtype`, ...), not data
        // headers a read resolves to, so they compare case-insensitively (#3493).
        let reads = |e: &FilterExpr| cols.iter().any(|c| e.col.eq_ignore_ascii_case(c));
        self.exprs.iter().any(reads) && self.exprs.iter().filter(|e| !reads(e)).all(|e| e.eval(ctx))
    }

    /// Non-standard (covariate) column names referenced by this clause, as
    /// written (the resolved headers after `resolve_columns`). Standard NONMEM columns (ID/TIME/DV/...) are excluded since
    /// they are read directly into [`RowContext`] rather than via the covariate
    /// map. Used by the reader to ensure a filtered covariate column is read
    /// even when a `[covariates]` block did not declare it.
    pub fn covariate_columns(&self) -> impl Iterator<Item = &str> {
        self.columns().filter(|c| !is_standard_column(c))
    }

    /// **Every** column this clause reads, as written — the standard NONMEM columns
    /// included, unlike [`Self::covariate_columns`].
    ///
    /// Asked by `api::validation`'s `W_CMT_DEFAULTED` scope, which needs to know
    /// whether a `[data_selection]` clause compares `CMT` — a standard column, and
    /// one the filter is handed *after* the reader has defaulted it (#1409).
    /// Reading it off the parsed sub-expressions means the `&&` split and the
    /// bare-identifier `IGNORE=C` shorthand are all answered by
    /// the parser rather than re-spelled by the caller.
    pub(crate) fn columns(&self) -> impl Iterator<Item = &str> {
        self.exprs.iter().map(|e| e.col.as_str())
    }

    /// The columns this clause compares as **numbers**, as written — every
    /// sub-expression with a numeric right-hand side. A string comparison reads the
    /// raw cell instead (`RowContext::str_covariates`), so a label column the numeric
    /// map holds as `NaN` is not a missing value to it (#2599).
    pub(crate) fn numeric_columns(&self) -> impl Iterator<Item = &str> {
        self.exprs.iter().filter(|e| matches!(e.rhs, FilterValue::Num(_))).map(|e| e.col.as_str())
    }

    /// True when a sub-expression compares `ID` as a number: an ordered comparison
    /// (`ID > 1200`, #3641), which needs every ID in the data to be a number.
    pub(crate) fn compares_id_numerically(&self) -> bool {
        self.exprs.iter().any(|e| e.role == Some(Role::Id) && matches!(e.rhs, FilterValue::Num(_)))
    }

    /// True when any sub-expression compares a covariate column as a raw string
    /// (NONMEM `IGNORE(C.EQ.C)` style). Only then must the reader build the
    /// per-row `str_covariates` map; numeric-only clauses (the common case) skip
    /// that allocation entirely. `id` string comparisons read [`RowContext::id`]
    /// directly, not the map, so they do not count.
    pub fn needs_str_covariates(&self) -> bool {
        self.exprs.iter().any(|e| matches!(e.rhs, FilterValue::Str(_)) && e.role != Some(Role::Id))
    }

    /// This clause with each covariate read replaced by `resolve(col)`: the data
    /// header it reads, or `None` to leave it as written (no header matches, so
    /// `W_FILTER_COLUMN_ABSENT` names it). Standard columns are left alone.
    pub(crate) fn resolve_columns(
        &self, mut resolve: impl FnMut(&str) -> Result<Option<String>, String>,
    ) -> Result<FilterClause, String> {
        let mut out = self.clone();
        for e in out.exprs.iter_mut().filter(|e| e.role.is_none()) {
            if let Some(header) = resolve(&e.col)? {
                e.col = header;
            }
        }
        Ok(out)
    }
}

/// True for the fixed NONMEM columns the reader handles specially, so they are
/// not mistaken for covariates by `covariate_columns()` (case-insensitive). `addl` is included — it is a reader-standard
/// column, not a covariate, even though it has no [`RowContext`] field and so is
/// not a usable filter target (a condition on it is an inert no-op). The dynamic
/// occasion / IOV column cannot be listed here; filtering on it is likewise
/// unsupported (see `docs/model-file/data-selection.qmd`).
pub fn is_standard_column(col: &str) -> bool {
    Role::of(col).is_some()
}

/// Per-row context passed to `FilterClause::eval`.
pub struct RowContext<'a> {
    pub id: &'a str,
    pub time: f64,
    pub dv: f64,
    pub evid: u32,
    pub amt: f64,
    pub cmt: usize,
    pub rate: f64,
    pub mdv: u32,
    pub cens: i8,
    pub ii: f64,
    pub ss: bool,
    /// Covariate values for this row, keyed by the original CSV header name
    /// (NOT case-folded). `FilterExpr::eval` reads the header the reader resolved
    /// the clause's column to, exactly (#3493).
    pub covariates: &'a HashMap<String, f64>,
    /// Raw (unparsed, trimmed) covariate cell values for this row, keyed by the
    /// header name, like `covariates`. Used by string-valued filters (e.g. NONMEM's
    /// `IGNORE(C.EQ.C)`) to compare a non-numeric label column the numeric
    /// `covariates` map cannot hold. Built only when a filter is active.
    pub str_covariates: &'a HashMap<String, String>,
}

#[cfg(test)]
pub mod tests {
    use super::*;
    use std::collections::{HashMap, HashSet};

    fn ctx(id: &str, _dv: f64, _evid: u32, bw: f64) -> (String, HashMap<String, f64>) {
        let mut cov = HashMap::new();
        cov.insert("bw".to_string(), bw);
        (id.to_string(), cov)
    }

    fn eval(expr: &str, id: &str, dv: f64, evid: u32, bw: f64) -> bool {
        eval_with_str(expr, id, dv, evid, bw, &HashMap::new())
    }

    fn eval_with_str(
        expr: &str, id: &str, dv: f64, evid: u32, bw: f64, str_cov: &HashMap<String, String>,
    ) -> bool {
        let (_, cov) = ctx(id, dv, evid, bw);
        // The reader resolves a clause against the headers before any row (#3493):
        // here the headers are the keys of the two maps.
        let headers: Vec<&str> = cov.keys().chain(str_cov.keys()).map(String::as_str).collect();
        resolved(expr, &headers).eval(&row(id, dv, evid, &cov, str_cov))
    }

    /// `expr` as the reader holds it once `SelectionFilter::resolve` has bound each
    /// covariate read to one of `headers`.
    fn resolved(expr: &str, headers: &[&str]) -> FilterClause {
        let headers: Vec<String> = headers.iter().map(|h| h.to_string()).collect();
        let filter =
            crate::io::datareader::SelectionFilter::from_opts(&[expr.to_string()], &[], &[])
                .expect("parse ok");
        filter.resolve(&headers).expect("resolves").ignore.remove(0)
    }

    fn row<'a>(
        id: &'a str, dv: f64, evid: u32, cov: &'a HashMap<String, f64>,
        str_cov: &'a HashMap<String, String>,
    ) -> RowContext<'a> {
        RowContext {
            id,
            time: 0.0,
            dv,
            evid,
            amt: 0.0,
            cmt: 1,
            rate: 0.0,
            mdv: 0,
            cens: 0,
            ii: 0.0,
            ss: false,
            covariates: cov,
            str_covariates: str_cov,
        }
    }

    // ── Operator tests ────────────────────────────────────────────────────────

    #[test]
    fn test_op_eq() {
        assert!(eval("EVID == 0", "1", 1.0, 0, 70.0));
        assert!(!eval("EVID == 0", "1", 1.0, 1, 70.0));
    }

    #[test]
    fn test_op_ne() {
        assert!(eval("EVID != 0", "1", 1.0, 1, 70.0));
        assert!(!eval("EVID != 0", "1", 1.0, 0, 70.0));
    }

    #[test]
    fn test_op_lt() {
        assert!(eval("DV < 0.001", "1", 0.0005, 0, 70.0));
        assert!(!eval("DV < 0.001", "1", 1.0, 0, 70.0));
    }

    #[test]
    fn test_op_le() {
        assert!(eval("DV <= 1.0", "1", 1.0, 0, 70.0));
        assert!(!eval("DV <= 1.0", "1", 1.1, 0, 70.0));
    }

    #[test]
    fn test_op_gt() {
        assert!(eval("BW > 80", "1", 0.0, 0, 90.0));
        assert!(!eval("BW > 80", "1", 0.0, 0, 70.0));
    }

    #[test]
    fn test_op_ge() {
        assert!(eval("BW >= 30", "1", 0.0, 0, 30.0));
        assert!(eval("BW >= 30", "1", 0.0, 0, 35.0));
        assert!(!eval("BW >= 30", "1", 0.0, 0, 29.0));
    }

    // ── Column names: the `[derived]` rule (#3493) ───────────────────────────

    /// T9: a covariate read names the header spelt as written, else the single
    /// header it is the all-upper- or all-lower-case spelling of. So key `bw` is
    /// read by `bw` and `BW`, but not by `Bw` (which reads nothing and never
    /// fires). Mutation: resolve with `eq_ignore_ascii_case` instead of
    /// `column_match` (then `Bw` reads `bw`).
    #[test]
    fn test_case_insensitive_column() {
        assert!(eval("bw >= 30", "1", 0.0, 0, 30.0));
        assert!(eval("BW >= 30", "1", 0.0, 0, 30.0));
        assert!(!eval("Bw >= 30", "1", 0.0, 0, 30.0), "`Bw` is neither spelling of `bw`");
        assert!(!eval("Bw < 30", "1", 0.0, 0, 30.0), "an unmatched read never fires");
    }

    /// T2: the parser keeps each column as written; only the standard-column role
    /// is matched case-insensitively, once, at parse. Mutation: lowercase `col` at
    /// the operator arm or the bare-identifier arm of `parse_one`.
    #[test]
    fn parse_keeps_each_column_as_written() {
        let clause = FilterClause::parse("Bw >= 30 && bw < 9 && FLAG").expect("parses");
        assert_eq!(clause.columns().collect::<Vec<_>>(), vec!["Bw", "bw", "FLAG"]);
        assert_eq!(clause.covariate_columns().collect::<Vec<_>>(), vec!["Bw", "bw", "FLAG"]);
        // `id` / `ID` are still the subject label, compared as a string.
        let (cov, s) = (HashMap::new(), HashMap::new());
        for id in ["id == 3", "ID == 3", "Id == 3"] {
            let c = FilterClause::parse(id).expect("parses");
            assert!(c.eval(&row("3", 0.0, 0, &cov, &s)), "{id}");
            assert!(!c.eval(&row("4", 0.0, 0, &cov, &s)), "{id}");
            assert_eq!(c.covariate_columns().count(), 0, "{id}");
        }
        // `Id >= 3` reads the subject label too, as a number (#3641).
        let ge = FilterClause::parse("Id >= 3").expect("parses");
        assert!(ge.eval(&row("3", 0.0, 0, &cov, &s)) && !ge.eval(&row("2", 0.0, 0, &cov, &s)));
        assert_eq!(ge.covariate_columns().count(), 0);
        // `Time` still reads the record time, not a covariate.
        let time = FilterClause::parse("Time > 1").expect("parses");
        let mut r = row("1", 0.0, 0, &cov, &s);
        r.time = 2.0;
        assert!(time.eval(&r));
        r.time = 0.5;
        assert!(!time.eval(&r));
        assert_eq!(time.covariate_columns().count(), 0);
    }

    /// T1: one answer whatever the map's iteration order. Each of 64 maps
    /// `{BW: 20, bw: 40}` has a fresh `RandomState`; `BW >= 30` resolved against
    /// headers `BW, bw` reads `BW` (20, so never fires) on all of them.
    /// **Straddle:** the lookup it replaced, the first case-insensitive key in
    /// iteration order, reads both 20 and 40 over the same maps (all-same
    /// probability 2·2⁻⁶⁴). Mutation: restore that lookup in `eval`.
    #[test]
    fn a_case_twin_reads_one_column_whatever_the_map_order() {
        let clause = resolved("BW >= 30", &["BW", "bw"]);
        let s = HashMap::new();
        let maps: Vec<HashMap<String, f64>> = (0..64)
            .map(|_| HashMap::from([("BW".to_string(), 20.0), ("bw".to_string(), 40.0)]))
            .collect();
        let fired: Vec<bool> = maps.iter().map(|m| clause.eval(&row("1", 0.0, 0, m, &s))).collect();
        assert!(fired.iter().all(|f| !f), "reads `BW` (20) on every map: {fired:?}");
        let old: HashSet<u64> = maps
            .iter()
            .map(|m| {
                let v = m.iter().find(|(k, _)| k.eq_ignore_ascii_case("bw")).map(|(_, &v)| v);
                v.expect("a key matches").to_bits()
            })
            .collect();
        assert_eq!(old.len(), 2, "the old first-hit lookup read both columns: {old:?}");
    }

    // ── Quoted strings stripped (R-style) ────────────────────────────────────

    #[test]
    fn test_quoted_string_stripped() {
        assert!(eval("\"DV < 0.001\"", "1", 0.0005, 0, 70.0));
        assert!(eval("'DV < 0.001'", "1", 0.0005, 0, 70.0));
    }

    // ── ID string equality ────────────────────────────────────────────────────

    #[test]
    fn test_id_eq_string() {
        assert!(eval("ID == 3", "3", 0.0, 0, 70.0));
        assert!(!eval("ID == 3", "1", 0.0, 0, 70.0));
    }

    #[test]
    fn test_id_ne_string() {
        assert!(eval("ID != 3", "1", 0.0, 0, 70.0));
        assert!(!eval("ID != 3", "3", 0.0, 0, 70.0));
    }

    // ── && composition ────────────────────────────────────────────────────────

    #[test]
    fn test_and_composition() {
        // Both must hold.
        assert!(eval("BW >= 30 && BW < 48", "1", 0.0, 0, 35.0));
        assert!(!eval("BW >= 30 && BW < 48", "1", 0.0, 0, 25.0));
        assert!(!eval("BW >= 30 && BW < 48", "1", 0.0, 0, 50.0));
    }

    #[test]
    fn test_and_evid_dv() {
        assert!(eval("EVID == 0 && DV < 0.001", "1", 0.0005, 0, 70.0));
        assert!(!eval("EVID == 0 && DV < 0.001", "1", 0.0005, 1, 70.0));
        assert!(!eval("EVID == 0 && DV < 0.001", "1", 1.0, 0, 70.0));
    }

    // ── Unknown column ────────────────────────────────────────────────────────

    #[test]
    fn test_unknown_column_never_fires() {
        // Unknown column: no-op (does not exclude).
        assert!(!eval("NOSUCHCOL == 1", "1", 0.0, 0, 70.0));
    }

    // ── Missing value (NaN) never matches ────────────────────────────────────

    #[test]
    fn test_missing_dv_never_matches() {
        // A missing DV is carried as NaN; every comparison against it is false,
        // so e.g. a dose row (DV='.') is not caught by `DV < 0.001`.
        assert!(!eval("DV < 0.001", "1", f64::NAN, 1, 70.0));
        assert!(!eval("DV > 0.001", "1", f64::NAN, 1, 70.0));
        assert!(!eval("DV == 0", "1", f64::NAN, 1, 70.0));
        // `!=` must also not fire on a missing value.
        assert!(!eval("DV != 0", "1", f64::NAN, 1, 70.0));
    }

    #[test]
    fn test_missing_dv_does_not_break_guarded_clause() {
        // `EVID == 0 && DV < 0.001` on a dose row (NaN DV): the DV term is false,
        // so the whole && clause is false — dose row retained.
        assert!(!eval("EVID == 0 && DV < 0.001", "1", f64::NAN, 1, 70.0));
        // On a real low observation it still fires.
        assert!(eval("EVID == 0 && DV < 0.001", "1", 0.0005, 0, 70.0));
    }

    // ── Parse errors ─────────────────────────────────────────────────────────

    #[test]
    fn test_pipe_or_rejected() {
        assert!(FilterClause::parse("DV < 0.001 || EVID == 0").is_err());
    }

    #[test]
    fn test_and_keyword_rejected() {
        assert!(FilterClause::parse("DV < 0.001 AND EVID == 0").is_err());
    }

    #[test]
    fn test_or_keyword_rejected() {
        assert!(FilterClause::parse("DV < 0.001 OR EVID == 0").is_err());
    }

    #[test]
    fn test_missing_operator_rejected() {
        assert!(FilterClause::parse("DV 0.001").is_err());
    }

    #[test]
    fn test_empty_column_rejected() {
        assert!(FilterClause::parse("== 1").is_err());
    }

    #[test]
    fn test_lone_quote_does_not_panic() {
        // A lone quote char must return Err (no comparison operator), not panic
        // on a `[1..len-1]` slice underflow.
        assert!(FilterClause::parse("\"").is_err());
        assert!(FilterClause::parse("'").is_err());
        // A lone quote as the RHS must not panic either (parses as a 1-char
        // string label for ID; the point is simply that it does not crash).
        let _ = FilterClause::parse("ID == \"");
    }

    #[test]
    fn test_id_ordered_comparison_is_numeric() {
        // NONMEM's `IGNORE=(ID.GT.1200)` (#3641): an ordered comparison on ID
        // compares it as a number, so `ID > 9` keeps `10` (a string compare would
        // drop it, "10" < "9") and `ID >= 0100` matches `100`.
        assert!(eval("ID > 1200", "1201", 1.0, 0, 70.0));
        assert!(!eval("ID > 1200", "1200", 1.0, 0, 70.0));
        assert!(eval("ID >= 1200", "1200", 1.0, 0, 70.0));
        assert!(eval("ID > 9", "10", 1.0, 0, 70.0));
        assert!(eval("ID < 10", "9", 1.0, 0, 70.0));
        assert!(!eval("ID < 10", "10", 1.0, 0, 70.0));
        assert!(eval("ID <= 5", "5.0", 1.0, 0, 70.0));
        assert!(eval("ID >= 0100", "100", 1.0, 0, 70.0));
        // A non-numeric ID never matches here; the reader refuses the data first.
        assert!(!eval("ID > 0", "A1", 1.0, 0, 70.0));
        assert!(!eval("ID < 1e9", "A1", 1.0, 0, 70.0));
        // Equality still compares the label as a string: `ID == 100` misses `0100`.
        assert!(!eval("ID == 100", "0100", 1.0, 0, 70.0));
        assert!(eval("ID == 0100", "0100", 1.0, 0, 70.0));
    }

    #[test]
    fn test_id_ordered_comparison_needs_a_bare_number() {
        // A quoted or non-numeric value cannot be compared as a number; each is a
        // parse error naming the value, not a silent no-op.
        for clause in ["ID > \"3\"", "ID < 'A'"] {
            let err = FilterClause::parse(clause).unwrap_err();
            assert!(err.contains("ordered comparison (<, <=, >, >=) on ID"), "{clause}: {err}");
            assert!(err.contains("unquoted number"), "{clause}: {err}");
        }
        let err = FilterClause::parse("ID >= abc").unwrap_err();
        assert!(err.contains("right-hand side 'abc' is not a number"), "{err}");
        assert!(FilterClause::parse("ID == 3").is_ok());
        assert!(FilterClause::parse("ID != \"3\"").is_ok());
        // Only an ordered ID comparison needs numeric IDs.
        assert!(FilterClause::parse("ID > 3").unwrap().compares_id_numerically());
        assert!(!FilterClause::parse("ID == 3").unwrap().compares_id_numerically());
        assert!(!FilterClause::parse("DV > 3").unwrap().compares_id_numerically());
    }

    // ── NONMEM IGNORE(C.EQ.C): string label column ───────────────────────────

    #[test]
    fn test_string_covariate_eq_drops_comment_row() {
        // Comment row: column C holds the literal "C" → `C == C` fires.
        let mut s = HashMap::new();
        s.insert("c".to_string(), "C".to_string());
        assert!(eval_with_str("C == C", "1", 0.0, 0, 70.0, &s));
        // Data row: column C holds "0" → does not fire.
        let mut s0 = HashMap::new();
        s0.insert("c".to_string(), "0".to_string());
        assert!(!eval_with_str("C == C", "1", 0.0, 0, 70.0, &s0));
    }

    #[test]
    fn test_string_covariate_ne() {
        let mut s = HashMap::new();
        s.insert("flag".to_string(), "X".to_string());
        assert!(eval_with_str("FLAG != C", "1", 0.0, 0, 70.0, &s));
        assert!(!eval_with_str("FLAG == C", "1", 0.0, 0, 70.0, &s));
    }

    #[test]
    fn test_bare_identifier_shorthand() {
        // `ignore = C` is shorthand for `C == C`.
        let clause = FilterClause::parse("C").expect("bare identifier parses");
        // The bare column is reported as a referenced covariate column, as written,
        // so the reader knows to read it.
        assert_eq!(clause.covariate_columns().collect::<Vec<_>>(), vec!["C"]);
        let clause = resolved("C", &["c"]);
        let mut s = HashMap::new();
        s.insert("c".to_string(), "C".to_string());
        assert!(clause.eval(&row("1", 0.0, 0, &HashMap::new(), &s)));
    }

    #[test]
    fn test_string_covariate_absent_never_fires() {
        // Column not present for this row: safe no-op (does not exclude).
        assert!(!eval_with_str("C == C", "1", 0.0, 0, 70.0, &HashMap::new()));
    }

    #[test]
    fn test_ordered_op_with_string_rhs_rejected() {
        // A non-numeric RHS is only valid with == / !=; ordered ops still error.
        assert!(FilterClause::parse("BW >= abc").is_err());
        assert!(FilterClause::parse("BW < abc").is_err());
    }

    #[test]
    fn test_string_rhs_on_standard_column_rejected() {
        // A non-numeric value against a standard numeric column is a typo, not a
        // valid string filter — reject at parse time instead of silently never
        // matching (would otherwise drop nothing and fit unfiltered data).
        assert!(FilterClause::parse("DV == 0.O01").is_err()); // letter O
        assert!(FilterClause::parse("EVID == abc").is_err());
        assert!(FilterClause::parse("EVID != abc").is_err());
        // Even quoted, a string against a numeric standard column is meaningless.
        assert!(FilterClause::parse("DV == \"abc\"").is_err());
        // A covariate column still accepts a string RHS (the IGNORE(C.EQ.C) case).
        assert!(FilterClause::parse("C == C").is_ok());
        // ID is exempt — it is a string label.
        assert!(FilterClause::parse("ID == abc").is_ok());
    }

    #[test]
    fn test_non_finite_rhs_treated_as_string_label() {
        // `NaN`/`inf` parse as f64 but as a numeric literal could never match; an
        // unquoted such token against a covariate is treated as a string label so
        // a column literally holding "NaN" can be filtered.
        let mut s = HashMap::new();
        s.insert("flag".to_string(), "NaN".to_string());
        assert!(eval_with_str("FLAG == NaN", "1", 0.0, 0, 70.0, &s));
        let mut s2 = HashMap::new();
        s2.insert("flag".to_string(), "X".to_string());
        assert!(!eval_with_str("FLAG == NaN", "1", 0.0, 0, 70.0, &s2));
        // Against a standard numeric column it is still rejected as a typo.
        assert!(FilterClause::parse("DV == NaN").is_err());
    }

    #[test]
    fn test_needs_str_covariates() {
        // String covariate comparison needs the raw-cell map.
        assert!(FilterClause::parse("C == C").unwrap().needs_str_covariates());
        assert!(FilterClause::parse("FLAG != X").unwrap().needs_str_covariates());
        assert!(FilterClause::parse("C").unwrap().needs_str_covariates());
        // Purely numeric / ID-string clauses do not.
        assert!(!FilterClause::parse("DV < 0.001").unwrap().needs_str_covariates());
        assert!(!FilterClause::parse("BW >= 30 && BW < 48").unwrap().needs_str_covariates());
        assert!(!FilterClause::parse("ID == 3").unwrap().needs_str_covariates());
    }

    #[test]
    fn test_exact_equality_small_and_large() {
        // Near-zero nonzero value must NOT equal 0 (no EPSILON band).
        assert!(!eval("DV == 0", "1", 1e-20, 0, 70.0));
        assert!(eval("DV != 0", "1", 1e-20, 0, 70.0));
        // Exact integer-coded match still works.
        assert!(eval("DV == 5", "1", 5.0, 0, 70.0));
    }
}
