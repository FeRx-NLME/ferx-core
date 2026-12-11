//! Which data or context column a name reads (#3474, #3493).
//!
//! One rule for every name-to-column read in a `.ferx` file: a name reads the
//! key spelt exactly as written; otherwise the single key it is the all-upper- or
//! all-lower-case spelling of; two or more such keys are refused. Never the
//! iteration order of a `HashMap` or the order of the headers. Crate-level (like
//! `levels.rs`, #3041) so `io/`, `parser/` and `api/` share it without depending
//! on each other.
//!
//! The exception is a record column (`ID`, `TIME`, …; `record_column`, #3529): its
//! name is the engine's, not one the user wrote, so no spelling is preferred and
//! two headers spelt as it in different cases are refused even when one is spelt
//! exactly as the role (`TIME,time`).

/// Whether a read of `read` resolves to the value stored under `key` (for
/// `[derived]`: a data column, individual parameter, compartment or earlier
/// `[derived]` column): the read must equal the key verbatim, uppercased or lowercased. So
/// `Wt` reads neither `wT` nor `WT` — only those three spellings of the key
/// resolve (#2599). The one rule for evaluation (`derived_lookup`) and the parse-
/// and read-time checks alike.
pub fn column_read_resolves(key: &str, read: &str) -> bool {
    if !key.is_ascii() {
        // `str::to_lowercase` has context rules (a final sigma) with no byte-wise
        // equivalent, so a non-ASCII key keeps the allocating comparison.
        return read == key || read == key.to_uppercase() || read == key.to_lowercase();
    }
    // An ASCII key's case maps are byte-wise, so compare without allocating (#3458).
    let (r, k) = (read.as_bytes(), key.as_bytes());
    r.len() == k.len()
        && (r == k
            || r.iter().zip(k).all(|(a, b)| *a == b.to_ascii_uppercase())
            || r.iter().zip(k).all(|(a, b)| *a == b.to_ascii_lowercase()))
}

/// Which key of one source a read names (#3474).
pub enum ColumnMatch<'k, V> {
    /// No key resolves the read.
    None,
    /// The key spelt exactly as the read, else the single key the read is the
    /// upper- or lower-case spelling of.
    One(V),
    /// Two or more keys resolve the read and none is spelt as written: their
    /// names, sorted.
    Ambiguous(Vec<&'k str>),
}

/// The one implementation of the name rule within a source (#3474): a
/// read names the key spelt exactly as written; otherwise the **one** key it
/// resolves (`column_read_resolves`: the read is that key's all-upper or all-lower
/// spelling, so `WT` resolves `Wt`, `Wt` only `Wt`); two or
/// more such keys are ambiguous. Never the iteration order of a `HashMap`, which
/// gave `WT` and `wt` a per-row random winner. `derived_lookup` passes values;
/// the parse- and read-time refusals pass the keys themselves.
pub fn column_match<'k, V>(
    entries: impl IntoIterator<Item = (&'k str, V)>, read: &str,
) -> ColumnMatch<'k, V> {
    let mut first: Option<(&'k str, V)> = None;
    let mut others: Vec<&'k str> = Vec::new();
    for (k, v) in entries {
        if k == read {
            return ColumnMatch::One(v);
        }
        if column_read_resolves(k, read) {
            if first.is_none() {
                first = Some((k, v));
            } else {
                others.push(k);
            }
        }
    }
    match first {
        None => ColumnMatch::None,
        Some((_, v)) if others.is_empty() => ColumnMatch::One(v),
        Some((k, _)) => {
            others.push(k);
            others.sort_unstable();
            ColumnMatch::Ambiguous(others)
        }
    }
}

/// The first two of `names` that differ only in case (`TVCL` and `tvcl`), as indices
/// in order; names spelt alike are not a pair. The one test for parameter-name case
/// twins (#3533): the parser's `E_PARAMETERS_CASE_TWINS` and FREM's `E_FREM_CASE_TWINS`.
pub fn case_twin(names: &[&str]) -> Option<(usize, usize)> {
    names.iter().enumerate().find_map(|(i, a)| {
        let j = names[i + 1..].iter().position(|b| b != a && b.eq_ignore_ascii_case(a))?;
        Some((i, i + 1 + j))
    })
}

/// The shared message of `E_DERIVED_AMBIGUOUS_NAME` (#3474),
/// `E_OUTPUT_AMBIGUOUS_COLUMN` (#3476) and `E_FILTER_AMBIGUOUS_COLUMN` (#3493): an
/// edit here changes all three. `head` (which read), the source's plural `noun`,
/// and the sorted `names` the read matches by case alone.
pub fn ambiguous_column_message(head: &str, noun: &str, names: &[&str]) -> String {
    format!(
        "{head}, which matches the {noun} {} but none of them as written: a name reads the \
         key spelt exactly as written, otherwise the single key it is the all-upper- or \
         all-lower-case spelling of. Write one of them as it is spelt",
        crate::levels::and_list(names)
    )
}

/// The tail of a "not found" error for a name no key resolves (#3530): the keys
/// it matches by case alone, sorted, which a case-insensitive read used to take
/// (`Bw` over a lone `BW`). Empty when there are none. Call it only after
/// `column_match` returned `None`, so every case match is one the rule refuses.
pub(crate) fn case_only_hint<'k>(keys: impl IntoIterator<Item = &'k str>, read: &str) -> String {
    let mut near: Vec<&str> = keys.into_iter().filter(|k| k.eq_ignore_ascii_case(read)).collect();
    near.sort_unstable();
    match near[..] {
        [] => String::new(),
        [k] => format!(
            ". The header `{k}` matches `{read}` only by case: a name reads the header spelt \
             exactly as written, or the one it is the all-upper- or all-lower-case spelling \
             of, so write `{k}`"
        ),
        _ => format!(
            ". The headers {} match `{read}` only by case: write the one meant as it is spelt",
            crate::levels::and_list(&near)
        ),
    }
}

/// Prefix of the refusal of two or more headers that name one record column in
/// different cases (`TIME,time`; #3529).
const ERR_DATA_AMBIGUOUS_RECORD_COLUMN: &str = "E_DATA_AMBIGUOUS_RECORD_COLUMN";

/// The header that reads the record column `role` (upper case: `TIME`), after the
/// `[data]` remap (#3529). One header of any casing reads (`Time`, `time`,
/// `tIME`). Two or more headers spelt as `role` in different cases are
/// `E_DATA_AMBIGUOUS_RECORD_COLUMN`, even when one is upper case: nobody wrote
/// these names, so no spelling is preferred, and reading the first would let the
/// header order decide the column. Exact duplicates (`ID,ID`) are refused the same
/// way, with a message that says so (#3548). The one twin rule for the data reader
/// and the bootstrap's `ID` column (#3532).
pub fn record_column<S: AsRef<str>>(headers: &[S], role: &str) -> Result<Option<usize>, String> {
    let twins: Vec<&str> =
        headers.iter().map(AsRef::as_ref).filter(|h| h.eq_ignore_ascii_case(role)).collect();
    if twins.len() > 1 {
        let alike = twins.iter().enumerate().any(|(i, a)| twins[i + 1..].contains(a));
        let how = if alike { "some of them spelt identically" } else { "differing only in case" };
        return Err(format!(
            "{ERR_DATA_AMBIGUOUS_RECORD_COLUMN}: the dataset headers {} all name the record \
             column `{role}`, {how}, so which one holds `{role}` is ambiguous. Rename or \
             drop all but one of them",
            crate::levels::and_list(&twins)
        ));
    }
    Ok(match column_match(headers.iter().map(AsRef::as_ref).zip(0..), role) {
        ColumnMatch::One(idx) => Some(idx),
        _ => None,
    })
}
