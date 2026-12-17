//! Three reference pages list a closed set that the source also lists, and each had
//! drifted from it (#1439): the model-file block table, the warning-category tables
//! and the CLI synopsis. These tests read the source's list and require every entry
//! on the page, so a block, warning code or subcommand added without its row reddens
//! here.
//!
//! The lists are read as text, not through the crates: `BLOCK_REGISTRY` and the
//! CLI's tables are not public API, and `WarningCode` has no list of its variants.
//!
//! Not feature-gated: must run in the base `--features ci` job.

use std::path::PathBuf;

fn read(rel: &str) -> String {
    let path = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join(rel);
    std::fs::read_to_string(&path).unwrap_or_else(|e| panic!("read {}: {e}", path.display()))
}

/// The text of `src` from the first line containing `start` up to the next line
/// equal to `end` (trimmed).
fn span<'a>(src: &'a str, start: &str, end: &str) -> &'a str {
    let i = src.find(start).unwrap_or_else(|| panic!("`{start}` not found"));
    let len = src[i..].lines().take_while(|l| l.trim() != end).map(|l| l.len() + 1).sum::<usize>();
    &src[i..i + len]
}

/// Every first string literal of a `("name", ...)` tuple in `table`.
fn tuple_names(table: &str) -> Vec<String> {
    table
        .lines()
        .filter_map(|l| l.trim().strip_prefix("(\"")?.split('"').next().map(str::to_string))
        .collect()
}

/// Every `"token"` on the right of a `=>` in `body`.
fn match_arm_strings(body: &str) -> Vec<String> {
    body.lines()
        .filter_map(|l| l.split_once("=> \"")?.1.split('"').next().map(str::to_string))
        .collect()
}

/// The block names the parser accepts.
fn registry_blocks() -> Vec<String> {
    let src = read("crates/ferx-model/src/parser/model_parser.rs");
    tuple_names(span(&src, "pub const BLOCK_REGISTRY:", "];"))
}

/// The `category` tokens of `WarningCode`.
fn warning_tokens() -> Vec<String> {
    let src = read("crates/ferx-model/src/types.rs");
    let i = src.find("impl WarningCode {").expect("impl WarningCode");
    match_arm_strings(span(&src[i..], "pub fn as_str(&self)", "}"))
}

/// The CLI's subcommand names, model-search ones included.
fn subcommands() -> Vec<String> {
    let src = read("crates/ferx-cli/src/main.rs");
    let mut names = tuple_names(span(&src, "const SUBCOMMANDS:", "];"));
    names.extend(tuple_names(span(&src, "const SEARCH_SUBCOMMANDS:", "];")));
    names
}

fn assert_all(what: &str, names: &[String], missing: impl Fn(&str) -> bool) {
    assert!(names.len() >= 10, "{what}: parsed only {names:?}; has the source layout changed?");
    let gone: Vec<&String> = names.iter().filter(|n| missing(n)).collect();
    assert!(gone.is_empty(), "{what}: not documented: {gone:?}");
}

#[test]
fn every_parser_block_has_a_row_in_the_block_table() {
    let page = read("docs/model-file/index.qmd");
    let table = span(&page, "| Block | Required | Purpose |", "");
    assert_all("docs/model-file/index.qmd block table", &registry_blocks(), |b| {
        !table.contains(&format!("| `[{b}]`")) && !table.contains(&format!("| `[{b} "))
    });
}

#[test]
fn every_warning_code_has_a_row_in_the_warning_tables() {
    let page = read("docs/warnings.qmd");
    assert_all("docs/warnings.qmd warning codes", &warning_tokens(), |t| {
        !page.lines().any(|l| l.starts_with(&format!("| `{t}` |")))
    });
}

#[test]
fn every_subcommand_is_in_the_cli_synopsis_and_has_a_section() {
    let page = read("docs/cli.qmd");
    let usage = span(&page, "## Usage", "## Commands");
    assert_all("docs/cli.qmd", &subcommands(), |c| {
        !usage.contains(&format!("\nferx {c} ")) || !page.contains(&format!("(`{c}`)\n"))
    });
}

#[test]
fn the_source_lists_are_read_whole() {
    // A parser that stopped early would pass the three tests above vacuously.
    let blocks = registry_blocks();
    assert!(
        blocks.contains(&"adaptive_dosing".into()) && blocks.contains(&"structural_model".into())
    );
    let tokens = warning_tokens();
    assert!(tokens.contains(&"convergence".into()) && tokens.contains(&"general".into()));
    let cmds = subcommands();
    assert!(cmds.contains(&"check".into()) && cmds.contains(&"globalsearch".into()));
}
