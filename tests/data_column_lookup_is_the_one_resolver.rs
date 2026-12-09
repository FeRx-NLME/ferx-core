//! Guard for #3493 (after #3474 and #3476): a name that reads a data column goes
//! through `crate::columns::column_match`, not a case-insensitive search of a keyed
//! map.
//!
//! Three blocks raced the same way. `[derived]` (#3474), `[output]` (#3476) and
//! `[data_selection]` (#3493) each looked a name up with
//! `map.iter().find(|(k, _)| k.eq_ignore_ascii_case(name))`, so with headers `BW` and
//! `bw` the first hit in `HashMap` order won: a different column per subject, per
//! run. Such a lookup compiles, runs and passes every fixture whose columns are
//! spelt apart, which is why it is pinned here instead of left to review. The rule
//! each fix put in its place: the key spelt as written, else the single key the
//! name is the all-upper- or all-lower-case spelling of, else refuse.
//!
//! The guard is a ratchet over **files**: every file with a closure that
//! destructures a pair and case-folds its first element
//! (`|(k, _)| k.eq_ignore_ascii_case(…)`, also `|&(k, v)|` and `*k`) is listed in
//! [`ALLOWED`] with its exact count and why that search is not a data-column read.
//! A new one anywhere fails — in an unlisted file, or as one more in a listed one —
//! and so does one that disappeared, so the list cannot go stale.
//!
//! A second ratchet (#3528, sub-issue G of #3511), with the same mechanics, covers
//! the other shape that reads the wrong twin: a case-folded `position` / `find` / `any`
//! over a **header list** — receiver `headers`, `input_columns` or `covariate_names`,
//! closure `|h| h.eq_ignore_ascii_case(…)` or `|h| h.trim().eq_ignore_ascii_case(…)`,
//! and the same with the operands reversed (`|h| name.eq_ignore_ascii_case(h)`).
//! Over headers `Bw,bW` such a search reads whichever comes first in the file. Its
//! sites are in [`ALLOWED_HEADER_FOLDS`], each with the sub-issue that removes it or
//! why it stays.
//!
//! Scope: production code under `src/` and each `crates/*/src/` — `*_tests.rs` siblings, `tests/` folders,
//! `test_helpers` files and the bodies of inline `#[cfg(test)] mod … { }` modules are
//! skipped (the scope of `interaction_for_is_the_one_resolver.rs`). Known gaps: a
//! case-insensitive lookup in neither shape (`map.keys().find(|k| …)`, a header list
//! under another name, a second-element fold such as `derived_unknown_name`'s
//! `data_renames` search, which only picks hint text) is invisible to it, and a
//! granularity of one file lets a new search trade places with a deleted one. The
//! guard stops the shapes that raced from coming back; it does not prove the crate
//! free of case folding.
//!
//! Not feature-gated: runs in the base `--features ci` job.

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

/// `(repo-relative path, count, why these searches are not a data-column read)`.
/// Written from the repo root, not `src/`: `slow_test_path_filter.rs` reads every
/// path literal under `tests/` as a repo-relative input.
const ALLOWED: &[(&str, usize, &str)] = &[
    (
        "crates/ferx-tools/src/bootstrap/mod.rs",
        1,
        "`strata_from_csv` finds the `id` role in the `[data]` column map: a role name, not \
         a data header, and the map holds one entry per role",
    ),
    (
        "src/frem/mod.rs",
        3,
        "theta names of a prior fit (`FremFitInit::theta`, a `Vec`): deterministic, but the \
         first of two names that differ only in case wins, and the parser does not refuse \
         such a pair. Not a data column; on the follow-up epic of #3493",
    ),
    (
        "crates/ferx-model/src/parser/model_parser.rs",
        1,
        "the `[data]` duplicate-target check: an existence test (`any`), not a read",
    ),
];

/// `(repo-relative path, count, why)` for case-folded header-list searches
/// ([`header_list_folds`]). Same rules as [`ALLOWED`]: exact count per file, and a
/// stale entry fails.
const ALLOWED_HEADER_FOLDS: &[(&str, usize, &str)] = &[
    (
        "crates/ferx-model/src/io/datareader.rs",
        3,
        "(1) the `[data]` remap source (`position` over `headers`): a read, leaves with \
         #3530; (2) the remap-target collision check: an existence test that refuses \
         either twin, stays; (3) `col_idx_ci`: a read, leaves with #3531 (its last caller)",
    ),
    (
        "crates/ferx-model/src/parser/model_parser.rs",
        1,
        "`W_DERIVED_COVARIATE_SHADOW`: an existence test (`any`) that only raises a \
         warning, not a read; stays",
    ),
    (
        "crates/ferx-tools/src/bootstrap/mod.rs",
        1,
        "`strata_from_csv` finds the stratify and `ID` columns by a trimmed fold over the \
         CSV header: a read, leaves with #3532",
    ),
    (
        "src/api/fit.rs",
        1,
        "`SubjectLine::of`: the `ID` header's spelling, for a message naming the subject \
         column; reads no values, and `ID` twins stop reaching it once #3529 refuses them \
         in the reader",
    ),
    (
        "src/api/validation.rs",
        2,
        "hint text only (`derived_unknown_name`'s did-you-mean, and the data-column name \
         in `W_OUTPUT_MIXNUM_IS_CLASS`): neither reads values, stays",
    ),
    (
        "src/frem/mod.rs",
        1,
        "the covariate existence check in `prepare_frem`: the values are then read \
         exactly, so `WT` over data `wt` passes and reads all-missing; leaves with #3533",
    ),
];

fn rust_sources(dir: &Path, out: &mut Vec<PathBuf>) {
    for entry in std::fs::read_dir(dir).expect("readable directory") {
        let path = entry.expect("readable dir entry").path();
        if path.is_dir() {
            if path.file_name().and_then(|n| n.to_str()) != Some("tests") {
                rust_sources(&path, out);
            }
        } else if path.extension().and_then(|e| e.to_str()) == Some("rs") {
            let name = path.file_name().and_then(|n| n.to_str()).unwrap_or("");
            if !name.ends_with("_tests.rs") && !name.contains("test_helpers") {
                out.push(path);
            }
        }
    }
}

/// The production part of a source file: every line outside an inline
/// `#[cfg(test)] mod name { … }` body, which is blanked (so line numbers still match the
/// file). Same rules, and the same per-character brace-counting gap, as the copy in
/// `interaction_for_is_the_one_resolver.rs`.
fn production_part(src: &str) -> String {
    let mut out = String::with_capacity(src.len());
    let mut prev_is_cfg_test = false;
    let mut depth: i64 = 0;
    for line in src.split_inclusive('\n') {
        let t = line.trim();
        let opens = prev_is_cfg_test && depth == 0 && t.contains("mod ") && t.ends_with('{');
        if depth > 0 || opens {
            depth += line.matches('{').count() as i64 - line.matches('}').count() as i64;
            out.push('\n');
            prev_is_cfg_test = false;
            continue;
        }
        if !t.starts_with("#[path") {
            prev_is_cfg_test = t == "#[cfg(test)]";
        }
        out.push_str(line);
    }
    out
}

/// Every pair closure that case-folds its first element, as `(line number, line)`.
/// Scans the whole text, so a closure rustfmt split over lines is still found.
/// Whole-line `//` comments are blanked first.
fn pair_folds(src: &str) -> Vec<(usize, String)> {
    let re = regex::Regex::new(
        r"\|\s*&?\(\s*&?([A-Za-z_][A-Za-z0-9_]*)\s*,[^)|]*\)\s*\|\s*\{?\s*\*?([A-Za-z_][A-Za-z0-9_]*)\s*\.eq_ignore_ascii_case\(",
    )
    .expect("valid regex");
    // The closure folds its own first element, not the second (`|(k, v)| v.…`).
    folds_of(&re, src, |c| c[1] == c[2])
}

/// Every case-folded `position` / `find` / `any` over a header list (`headers`,
/// `input_columns`, `covariate_names`), `.trim()` allowed, as `(line number, line)` of
/// the receiver. Scans the whole text, so a rustfmt-split chain is still found. Either
/// operand may be the header: `|h| name.eq_ignore_ascii_case(h)` takes the first twin
/// just as `|h| h.eq_ignore_ascii_case(name)` does, so the closure's argument is not
/// required to be the receiver of the fold.
fn header_list_folds(src: &str) -> Vec<(usize, String)> {
    let re = regex::Regex::new(
        r"\b(?:headers|input_columns|covariate_names)\s*\.\s*iter\(\)\s*\.\s*(?:position|find|any)\(\s*\|\s*&?[A-Za-z_][A-Za-z0-9_]*\s*\|\s*\{?\s*\*?[A-Za-z_][A-Za-z0-9_]*\s*(?:\.\s*trim\(\)\s*)?\.\s*eq_ignore_ascii_case\(",
    )
    .expect("valid regex");
    folds_of(&re, src, |_| true)
}

/// The matches of `re` that `keep` accepts, as `(line number of the match start,
/// trimmed line)`. Whole-line `//` comments are blanked first.
fn folds_of(
    re: &regex::Regex, src: &str, keep: impl Fn(&regex::Captures) -> bool,
) -> Vec<(usize, String)> {
    let code: String = src
        .split_inclusive('\n')
        .map(|line| if line.trim_start().starts_with("//") { "\n" } else { line })
        .collect();
    let lines: Vec<&str> = code.lines().collect();
    re.captures_iter(&code)
        .filter(|c| keep(c))
        .map(|c| {
            let at = c.get(0).expect("whole match").start();
            let n = code[..at].matches('\n').count();
            (n + 1, lines[n].trim().to_string())
        })
        .collect()
}

#[test]
fn the_classifier_sees_pair_folds_and_skips_the_rest() {
    // The scanner's own fixture, so a scanner that stopped matching anything cannot pass
    // the guard below by matching the allow-list's counts by accident.
    let src = "fn a(m: &M, c: &str) { m.iter().find(|(k, _)| k.eq_ignore_ascii_case(c)); }\n\
               fn b(m: &M, c: &str) { m.iter().any(|&(k, v)| *k.eq_ignore_ascii_case(c)); }\n\
               fn c(m: &M, c: &str) { m.keys().find(|k| k.eq_ignore_ascii_case(c)); }\n\
               fn d(m: &M, c: &str) { m.iter().find(|(k, v)| v.eq_ignore_ascii_case(c)); }\n\
               // m.iter().find(|(k, _)| k.eq_ignore_ascii_case(c))\n\
               #[cfg(test)]\nmod tests {\n  fn g(m: &M) { m.iter().find(|(k, _)| k.eq_ignore_ascii_case(\"x\")); }\n}\n\
               fn e(m: &M, c: &str) {\n    m.iter()\n        .position(|(name, _)| {\n            name.eq_ignore_ascii_case(c)\n        });\n}\n";
    let lines: Vec<usize> = pair_folds(&production_part(src)).into_iter().map(|(n, _)| n).collect();
    // 1 and 2: the two closure spellings; 3 (`keys()`, no pair) and 4 (folds the
    // second element) are out of shape; 5 is a comment; 8 is in a test module; 12: a
    // rustfmt-split closure after the test module.
    assert_eq!(lines, vec![1, 2, 12], "pair folds on lines 1, 2 and 12 only");
}

#[test]
fn the_classifier_sees_header_list_folds() {
    // Lines 1–6: each receiver, without and with `.trim()`; 7: the operands reversed.
    // Each negative is rejected by the one part of the shape it names, on an in-list
    // receiver: 8 by `keys()` (not `iter()`), 9 by its pair closure (a role-name fold),
    // 10 by its receiver `names`. 11 is a comment; 14 is in a test module; 18: a
    // rustfmt-split chain (the shape of `fit.rs`'s `ID` lookup), reported at its receiver.
    let src = "fn a(c: &str) { headers.iter().position(|h| h.eq_ignore_ascii_case(c)); }\n\
               fn b(c: &str) { headers.iter().position(|h| h.trim().eq_ignore_ascii_case(c)); }\n\
               fn c(p: &P, c: &str) { p.input_columns.iter().find(|h| h.eq_ignore_ascii_case(c)); }\n\
               fn d(p: &P, c: &str) { p.input_columns.iter().find(|h| h.trim().eq_ignore_ascii_case(c)); }\n\
               fn e(p: &P, c: &str) { p.covariate_names.iter().any(|n| n.eq_ignore_ascii_case(c)); }\n\
               fn f(p: &P, c: &str) { p.covariate_names.iter().any(|n| n.trim().eq_ignore_ascii_case(c)); }\n\
               fn k(c: &str) { headers.iter().position(|h| c.eq_ignore_ascii_case(h)); }\n\
               fn g(c: &str) { headers.keys().find(|k| k.eq_ignore_ascii_case(c)); }\n\
               fn h(p: &P) { p.input_columns.iter().find(|(role, _)| role.eq_ignore_ascii_case(\"id\")); }\n\
               fn j(names: &[String], c: &str) { names.iter().position(|n| n.eq_ignore_ascii_case(c)); }\n\
               // headers.iter().position(|h| h.eq_ignore_ascii_case(c))\n\
               #[cfg(test)]\nmod tests {\n  fn t(c: &str) { headers.iter().position(|h| h.eq_ignore_ascii_case(c)); }\n}\n\
               fn i(p: &P) {\n    p\n        .input_columns\n        .iter()\n        .find(|c| c.eq_ignore_ascii_case(\"ID\"));\n}\n";
    let lines: Vec<usize> =
        header_list_folds(&production_part(src)).into_iter().map(|(n, _)| n).collect();
    assert_eq!(lines, vec![1, 2, 3, 4, 5, 6, 7, 18], "header-list folds on lines 1–7 and 18 only");
}

#[test]
fn the_allow_list_names_each_file_once() {
    for list in [ALLOWED, ALLOWED_HEADER_FOLDS] {
        let mut seen = std::collections::BTreeSet::new();
        for (path, count, why) in list {
            assert!(seen.insert(*path), "{path} is listed twice");
            assert!(*count > 0, "{path} is listed with no searches; delete the entry");
            assert!(!why.trim().is_empty(), "{path} is listed without a reason");
        }
    }
}

/// Every production source under `src/` and each member crate's `src/`, as
/// `(repo-relative path, text)`.
fn production_sources() -> Vec<(String, String)> {
    let root = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    let mut sources = Vec::new();
    rust_sources(&root.join("src"), &mut sources);
    assert!(sources.len() > 50, "found only {} sources under src/", sources.len());
    // The member crates too: ferx-model, ferx-tools and ferx-search read data columns.
    let crates: Vec<PathBuf> = std::fs::read_dir(root.join("crates"))
        .expect("readable crates/")
        .map(|e| e.expect("readable dir entry").path().join("src"))
        .filter(|p| p.is_dir())
        .collect();
    assert!(crates.len() >= 3, "found only {} member crates with a src/", crates.len());
    for dir in &crates {
        rust_sources(dir, &mut sources);
    }
    sources
        .iter()
        .map(|path| {
            let src = std::fs::read_to_string(path).expect("source file is valid UTF-8");
            let rel = path
                .strip_prefix(&root)
                .expect("source under the repo root")
                .to_string_lossy()
                .replace('\\', "/");
            (rel, production_part(&src))
        })
        .collect()
}

/// The ratchet: each file's hits of `scan` against `allowed`'s exact count. Returns one
/// problem per unlisted file, wrong count or stale entry; `what` names the shape.
fn ratchet(
    scan: fn(&str) -> Vec<(usize, String)>, allowed: &[(&str, usize, &str)], what: &str,
) -> Vec<String> {
    let mut found: BTreeMap<String, Vec<String>> = BTreeMap::new();
    for (rel, code) in production_sources() {
        for (n, line) in scan(&code) {
            found.entry(rel.clone()).or_default().push(format!("{rel}:{n}: {line}"));
        }
    }
    let allowed: BTreeMap<&str, usize> = allowed.iter().map(|(p, n, _)| (*p, *n)).collect();
    let mut problems = Vec::new();
    for (rel, hits) in &found {
        match allowed.get(rel.as_str()) {
            None => problems.push(format!(
                "{rel} is not on the allow-list but {what} {} time(s):\n  {}",
                hits.len(),
                hits.join("\n  ")
            )),
            Some(&n) if n != hits.len() => problems.push(format!(
                "{rel} {what} {} time(s), the allow-list says {n}:\n  {}",
                hits.len(),
                hits.join("\n  ")
            )),
            Some(_) => {}
        }
    }
    for rel in allowed.keys() {
        if !found.contains_key(*rel) {
            problems
                .push(format!("{rel} is on the allow-list but no longer {what}; delete its entry"));
        }
    }
    problems
}

#[test]
fn case_folded_pair_searches_stay_on_the_allow_list() {
    let problems = ratchet(pair_folds, ALLOWED, "case-folds a pair key");
    assert!(
        problems.is_empty(),
        "a case-insensitive search of a keyed map takes the first hit, so with keys `BW` \
         and `bw` it reads whichever comes first — in a `HashMap`, a different one per run \
         (#3474, #3476, #3493). Resolve a data-column read through \
         `crate::columns::column_match`; if the search is not a data-column read, update \
         its count in `ALLOWED` with the reason:\n{}",
        problems.join("\n")
    );
}

#[test]
fn case_folded_header_list_searches_stay_on_the_allow_list() {
    let problems = ratchet(header_list_folds, ALLOWED_HEADER_FOLDS, "case-folds a header list");
    assert!(
        problems.is_empty(),
        "a case-insensitive `position` / `find` / `any` over a header list takes the first \
         hit, so over headers `Bw,bW` it reads whichever the file lists first (#3511). \
         Resolve a data-column read through `columns::column_match`; if the search is not \
         a read, update its count in `ALLOWED_HEADER_FOLDS` with the reason:\n{}",
        problems.join("\n")
    );
}
