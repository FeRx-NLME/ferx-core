//! Typed model transformation — `ModelText` and `ModelEdit` (#1176).
//!
//! Text → [`CompiledModel`](crate::types::CompiledModel) has always been a
//! one-way street. ferx can *fit* a model and *rank* it, but every model-space
//! search tool is `generate candidate → fit → rank`, and there was nothing in
//! the engine that could **generate** one. This module is that missing third
//! verb.
//!
//! # Why text surgery and not an AST
//!
//! A `CompiledModel` is closures. It cannot be rendered back to `.ferx`, and a
//! second, renderable AST would be a parallel definition of the language that
//! drifts from the one that actually compiles. So a candidate model here is
//! *the source file*, edited in place:
//!
//! ```text
//! ModelText::parse(src)  →  apply(edit)…  →  render()  →  parse_full_model
//! ```
//!
//! [`ModelText`] keeps every byte of the original — comments, blank lines,
//! alignment, CRLF, a missing final newline — and an unedited round-trip is
//! **byte-identical** (pinned over all of `examples/**` in
//! `tests/model_text_roundtrip.rs`). That property is what makes the surgery
//! safe: anything this module does not deliberately touch is provably
//! unchanged, so a bad edit shows up as a visible diff rather than a silent
//! rewrite of the rest of the file.
//!
//! # Canonical form is a precondition, not a guess
//!
//! η surgery ([`ModelEdit::AddIiv`] / [`ModelEdit::DropIiv`]) is expression
//! editing, not line editing. Rather than pattern-match an arbitrary
//! right-hand side, a search-eligible parameter must be written in the
//! canonical product form
//!
//! ```text
//! CL = TVCL * exp(ETA_CL)
//! ```
//!
//! and anything else is a hard error naming the offending parameter. This is
//! the posture `[covariate_model]` already takes on a non-product right-hand
//! side (#1111), so it is a rule users have met before.
//!
//! # Identity
//!
//! [`ModelText::canonical_hash`] is the candidate's identity — a cache key for
//! "have I already fitted this model?". It is stable under comments and
//! whitespace and changes for every token-level edit.

mod apply;
mod canonical;
mod spec;
mod variability;

#[cfg(test)]
#[path = "mod_tests.rs"]
mod tests;

pub use spec::{
    ErrorForm, ErrorSpecText, EtaDecl, IivForm, ModelEdit, NewParameter, ParameterVariability,
    RandomEffectBlock, RandomEffectDecl, Relation, RelationTheta, SigmaDecl, StructuralEngine,
    StructuralSpec, ThetaDecl, TimeVaryingDecl, VariabilityText,
};

/// The central input and elimination terms an
/// [`StructuralEngine::Ode`] disposition is written with. Re-exported from
/// [`crate::pk::ode_template`], which owns the transcription, so a caller
/// building a [`StructuralSpec`] does not have to reach into the PK module
/// for two of its fields.
pub use crate::pk::ode_template::{EliminationForm, InputForm};

use std::collections::HashSet;
use std::ops::Range;
use std::sync::LazyLock;

use regex::Regex;

/// The `[block]` / `[block INSTANCE]` header form, matched on the
/// comment-stripped, trimmed line — the same anchor
/// `parser::model_parser::extract_blocks` uses, so this module and the parser
/// can never disagree about where a block starts.
static BLOCK_HEADER_RE: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"^\[(\w+)(?:\s+(\w+))?\]$").unwrap());

/// Any `.ferx` identifier token.
static IDENT_RE: LazyLock<Regex> = LazyLock::new(|| Regex::new(r"[A-Za-z_]\w*").unwrap());

/// One `[block]` in the source: its header line and the half-open range of
/// body lines that follow it (up to the next header, or end of file).
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct BlockSpan {
    /// Block type, lowercased — `parameters`, `covariate_model`, …
    pub(crate) name: String,
    /// The header line's index.
    pub(crate) header: usize,
    /// Body lines: `header + 1 .. next_header_or_eof`.
    pub(crate) body: Range<usize>,
}

/// Block-addressable `.ferx` source with every byte preserved.
///
/// Construct with [`ModelText::parse`], transform with [`ModelText::apply`],
/// and get the source back with [`ModelText::render`]. See the [module
/// docs](self) for why the representation is text rather than a syntax tree.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ModelText {
    /// Every source line **including its terminator**, so concatenating them
    /// reproduces the input exactly — CRLF, a missing final newline and all.
    lines: Vec<String>,
}

impl ModelText {
    /// Read `.ferx` source into block-addressable form.
    ///
    /// This is a *structural* parse: it locates block headers and nothing more.
    /// It deliberately does **not** compile the model, so a model that needs
    /// data-derived bindings (`center = median`, `levels = auto`) round-trips
    /// and edits like any other. Compile the result of [`render`](Self::render)
    /// when you want the model checked.
    ///
    /// # Errors
    ///
    /// When the source contains no `[block]` header at all — there is nothing
    /// addressable to edit, and accepting it silently would turn every
    /// subsequent edit into a confusing "block not found".
    pub fn parse(src: &str) -> Result<Self, String> {
        let lines = split_keeping_terminators(src);
        let text = ModelText { lines };
        if text.block_spans().is_empty() {
            return Err(
                "ferx-core::edit: the source contains no `[block]` header, so there is nothing \
                 to address — expected at least `[parameters]`, `[individual_parameters]` and \
                 `[structural_model]`"
                    .to_string(),
            );
        }
        Ok(text)
    }

    /// The source. Byte-identical to what [`parse`](Self::parse) was given
    /// when no edit has been applied.
    pub fn render(&self) -> String {
        self.lines.concat()
    }

    /// Apply one transformation in place.
    ///
    /// On `Err` the text is left **untouched** — every variant validates its
    /// preconditions before it mutates anything, and the edit runs on a copy
    /// that is only committed on success, so a rejected edit cannot leave a
    /// half-written model behind. The copy is what covers the one check that
    /// *cannot* run up front: declaration pruning reads the post-edit text, so
    /// it can only refuse an edit that has already been written.
    pub fn apply(&mut self, edit: ModelEdit<'_>) -> Result<(), String> {
        let mut next = self.clone();
        apply::apply(&mut next, edit)?;
        *self = next;
        Ok(())
    }

    /// A stable identity for the model this text describes.
    ///
    /// Equal for two files that differ only in comments, indentation, blank
    /// lines, line endings or spacing inside an expression; different for any
    /// token-level change. Use it as a candidate cache key — "have I already
    /// fitted this model?" — rather than hashing the raw bytes, which would
    /// miss the cache on a reflow.
    pub fn canonical_hash(&self) -> [u8; 32] {
        canonical::canonical_hash(&self.lines)
    }

    /// The canonicalised text [`canonical_hash`](Self::canonical_hash) digests.
    ///
    /// Exposed because a cache miss you cannot explain is a cache you stop
    /// trusting: diffing two canonical forms says exactly which token made two
    /// candidates different.
    pub fn canonical_form(&self) -> String {
        canonical::canonical_form(&self.lines)
    }

    /// The `[block]` names present, lowercased, in source order. A block that
    /// appears twice appears twice here.
    pub fn block_names(&self) -> Vec<String> {
        self.block_spans().into_iter().map(|b| b.name).collect()
    }

    /// The body lines of every `[name]` block, comment-stripped and trimmed,
    /// with blank lines dropped and continuation lines folded in — the view
    /// the parser gets.
    pub fn block_lines(&self, name: &str) -> Vec<String> {
        self.logical_lines(name).into_iter().map(|(_, c)| c).collect()
    }

    // ── Internals shared by the appliers ────────────────────────────────────

    /// Every block header in source order.
    pub(crate) fn block_spans(&self) -> Vec<BlockSpan> {
        let mut headers: Vec<(usize, String)> = Vec::new();
        for (i, line) in self.lines.iter().enumerate() {
            if let Some(caps) = BLOCK_HEADER_RE.captures(code_of(line)) {
                headers.push((i, caps[1].to_lowercase()));
            }
        }
        let mut out = Vec::with_capacity(headers.len());
        for (k, (header, name)) in headers.iter().enumerate() {
            let end = headers.get(k + 1).map(|h| h.0).unwrap_or(self.lines.len());
            out.push(BlockSpan { name: name.clone(), header: *header, body: header + 1..end });
        }
        out
    }

    /// The **last** `[name]` block, which is where new lines go.
    ///
    /// A block may legally appear more than once — the parser concatenates the
    /// bodies — and appending to the last occurrence is the only choice that
    /// preserves declaration order for every duplicate arrangement.
    pub(crate) fn last_block(&self, name: &str) -> Option<BlockSpan> {
        self.block_spans().into_iter().filter(|b| b.name == name).next_back()
    }

    /// Line indices of every body line of every `[name]` block, in source order.
    pub(crate) fn body_indices(&self, name: &str) -> Vec<usize> {
        self.block_spans().iter().filter(|b| b.name == name).flat_map(|b| b.body.clone()).collect()
    }

    /// The **logical** declarations of every `[name]` block: the line range
    /// each one occupies, and its code with continuation lines folded in.
    ///
    /// A declaration is not always a line. The parser rejoins a bracketed one
    /// written over several lines (`block_omega (…) = [` … `]`, plus a bare
    /// `FIX` on the line after it) in `join_bracketed_lines`, and an
    /// expression broken around a binary operator in `join_continuation_lines`
    /// — and `examples/warfarin_frem.ferx` ships the multi-line block form. An
    /// editor addressing the *physical* line instead rewrites the first line of
    /// a six-line `block_omega` and leaves the other five behind, so every
    /// lookup in this module goes through here.
    pub(crate) fn logical_lines(&self, name: &str) -> Vec<(Range<usize>, String)> {
        /// Leading characters that can only continue the previous line, and
        /// trailing ones that leave it unfinished — the parser's two lists.
        const LEADERS: &[char] = &['+', '-', '*', '/', '^'];
        const TRAILERS: &[char] = &['+', '-', '*', '/', '^', ',', '='];

        let mut out: Vec<(Range<usize>, String)> = Vec::new();
        for span in self.block_spans().iter().filter(|b| b.name == name) {
            let mut open: Option<(usize, String)> = None;
            let mut depth = 0i32;
            for i in span.body.clone() {
                let code = self.code(i);
                if code.is_empty() {
                    continue;
                }
                let continues = depth > 0
                    || code.starts_with(LEADERS)
                    || out
                        .last()
                        .filter(|_| open.is_none())
                        .is_some_and(|(r, c)| r.end == i && c.ends_with(TRAILERS));
                match (&mut open, continues) {
                    (Some((_, buf)), _) => {
                        buf.push(' ');
                        buf.push_str(code);
                    }
                    // A continuation of a declaration already emitted reopens
                    // it, so the two end up in one range.
                    (None, true) if !out.is_empty() => {
                        let (r, c) = out.pop().expect("non-empty");
                        depth += bracket_depth(&c);
                        open = Some((r.start, format!("{c} {code}")));
                    }
                    (None, _) => open = Some((i, code.to_string())),
                }
                depth += bracket_depth(code);
                if depth <= 0 {
                    depth = 0;
                    let (start, buf) = open.take().expect("opened just above");
                    // A bare `FIX` or scale-tag line folds onto the block
                    // declaration before it, by the parser's own predicate, so
                    // the editor addresses the logical lines the parser reads.
                    // A private copy here had drifted to `FIX`-only and
                    // `contains(']')` (#1388 review round 3 #10).
                    if out.last().is_some_and(|(_, c)| {
                        crate::parser::model_parser::folds_onto_block_declaration(c, &buf)
                    }) {
                        let (r, c) = out.last_mut().expect("non-empty");
                        r.end = i + 1;
                        c.push(' ');
                        c.push_str(&buf);
                    } else {
                        out.push((start..i + 1, buf));
                    }
                }
            }
            // An unterminated `[` — emit what there is, so the declaration
            // regexes fail to match it and it is left alone rather than
            // half-edited.
            if let Some((start, buf)) = open {
                out.push((start..span.body.end, buf));
            }
        }
        out
    }

    /// Replace a logical declaration with a single line, keeping the first
    /// line's indentation and terminator.
    ///
    /// Returns the continuation lines it leaves behind rather than deleting
    /// them: a delete shifts every later index, and the callers here are
    /// holding several spans at once. Pass them to
    /// [`delete_lines`](Self::delete_lines) with the rest of the deletions.
    #[must_use]
    pub(crate) fn set_span(&mut self, span: &Range<usize>, code: &str) -> Vec<usize> {
        self.set_code(span.start, code);
        (span.start + 1..span.end).collect()
    }

    /// The comment-stripped, trimmed content of line `i`.
    pub(crate) fn code(&self, i: usize) -> &str {
        code_of(&self.lines[i])
    }

    /// Replace line `i`, keeping its original indentation and terminator. The comment goes: it
    /// described the code that was there.
    pub(crate) fn set_code(&mut self, i: usize, code: &str) {
        let indent = leading_ws(&self.lines[i]).to_string();
        let term = terminator_of(&self.lines[i]).to_string();
        self.lines[i] = format!("{indent}{code}{term}");
    }

    /// [`set_code`](Self::set_code) for a rewrite that gives the same line a new value: the
    /// end-of-line comment stays, with the spacing before it (#3229). Dropped if the new code
    /// would swallow it into an open quote.
    pub(crate) fn set_value(&mut self, i: usize, code: &str) {
        let line = &self.lines[i];
        let term = terminator_of(line);
        let Some(at) = comment_start(line) else { return self.set_code(i, code) };
        let body = &line[..line.len() - term.len()];
        let comment = &body[body[..at].trim_end().len()..];
        let kept = format!("{code}{comment}");
        let fits =
            comment_start(&kept) == Some(code.len() + comment.len() - comment.trim_start().len());
        let tail = if fits { comment } else { "" };
        self.lines[i] = format!("{}{code}{tail}{term}", leading_ws(line));
    }

    /// [`set_span`](Self::set_span) through [`set_value`](Self::set_value).
    #[must_use]
    pub(crate) fn set_span_value(&mut self, span: &Range<usize>, code: &str) -> Vec<usize> {
        self.set_value(span.start, code);
        (span.start + 1..span.end).collect()
    }

    /// Delete the given line indices.
    pub(crate) fn delete_lines(&mut self, mut idx: Vec<usize>) {
        idx.sort_unstable();
        idx.dedup();
        for i in idx.into_iter().rev() {
            self.lines.remove(i);
        }
    }

    /// Append `code` to the end of the last `[block]`, creating the block at
    /// end of file if it does not exist.
    ///
    /// "End of the block" means after its last non-blank line, so a blank
    /// separator before the next header stays where the author put it.
    pub(crate) fn append_to_block(&mut self, block: &str, code: &str) {
        let (at, indent) = match self.last_block(block) {
            Some(span) => {
                let mut at = span.body.end;
                while at > span.body.start && self.code(at - 1).is_empty() {
                    at -= 1;
                }
                (at, self.block_indent(&span))
            }
            None => {
                self.append_block_header(block);
                (self.lines.len(), "  ".to_string())
            }
        };
        // Appending past the last line glues onto it unless it is terminated
        // (a source file may end without a final newline, and `[fit_options]`
        // is very often the block that ends it).
        if at == self.lines.len() {
            self.terminate_last_line();
        }
        let term = self.newline();
        self.lines.insert(at, format!("{indent}{code}{term}"));
    }

    /// Terminate the final line if it has no terminator, so a line appended
    /// after it starts on a line of its own.
    fn terminate_last_line(&mut self) {
        let term = self.newline();
        if let Some(last) = self.lines.last_mut() {
            if terminator_of(last).is_empty() {
                last.push_str(&term);
            }
        }
    }

    /// Start a new `[block]` at end of file, preceded by a blank line.
    fn append_block_header(&mut self, block: &str) {
        let term = self.newline();
        self.terminate_last_line();
        if self.lines.last().is_some_and(|l| !code_of(l).is_empty()) {
            self.lines.push(term.clone());
        }
        self.lines.push(format!("[{block}]{term}"));
    }

    /// The indentation to give a new line in `span`: whatever its first
    /// non-blank body line uses, or two spaces for an empty block.
    fn block_indent(&self, span: &BlockSpan) -> String {
        self.lines[span.body.clone()]
            .iter()
            .find(|l| !code_of(l).is_empty())
            .map(|l| leading_ws(l).to_string())
            .unwrap_or_else(|| "  ".to_string())
    }

    /// The file's line terminator: CRLF if any line uses it, else LF.
    pub(crate) fn newline(&self) -> String {
        if self.lines.iter().any(|l| l.ends_with("\r\n")) {
            "\r\n".to_string()
        } else {
            "\n".to_string()
        }
    }

    /// Every identifier mentioned in code, excluding the lines in `skip`.
    ///
    /// This is the reachability test the declaration pruner runs: a `theta` or
    /// `omega` whose name survives nowhere but its own declaration is dead.
    pub(crate) fn identifiers_excluding(&self, skip: &[usize]) -> HashSet<String> {
        let mut out = HashSet::new();
        for (i, line) in self.lines.iter().enumerate() {
            if skip.contains(&i) {
                continue;
            }
            for m in IDENT_RE.find_iter(code_of(line)) {
                out.insert(m.as_str().to_string());
            }
        }
        out
    }
}

/// Split into lines that each keep their own terminator, so `concat()` is the
/// identity. `str::lines` cannot do this — it discards `\n` and `\r\n` alike
/// and cannot tell a final newline from its absence.
fn split_keeping_terminators(src: &str) -> Vec<String> {
    let mut out = Vec::new();
    let mut start = 0;
    for (i, b) in src.bytes().enumerate() {
        if b == b'\n' {
            out.push(src[start..=i].to_string());
            start = i + 1;
        }
    }
    if start < src.len() {
        out.push(src[start..].to_string());
    }
    out
}

/// A line with its comment and surrounding whitespace removed — what the
/// parser reads. `#` and `//` both start a comment, whichever comes first.
///
/// A marker **inside a quoted string is content, not a comment**. This is the
/// same rule [`canonical::squeeze`] applies to whitespace, and it is here for
/// the same reason: with a naive cut at the first `#` or `//`, the two `[data]`
/// paths `"s3://bucket/a.csv"` and `"s3://bucket/b.csv"` both truncate to
/// `path = "s3:` and hash alike, so a search would fit one candidate and report
/// its criterion for the other. An unterminated quote never cuts, which errs
/// towards keeping text: a hash that keeps too much costs a refit, one that
/// keeps too little costs a wrong answer.
pub(crate) fn code_of(line: &str) -> &str {
    line[..comment_start(line).unwrap_or(line.len())].trim()
}

/// Where `line`'s comment starts (the rule of [`code_of`]), if it has one.
fn comment_start(line: &str) -> Option<usize> {
    let bytes = line.as_bytes();
    let mut quote: Option<u8> = None;
    for (i, &b) in bytes.iter().enumerate() {
        match quote {
            Some(q) => {
                if b == q {
                    quote = None;
                }
            }
            None if b == b'"' || b == b'\'' => quote = Some(b),
            // Both markers are ASCII, so `i` is always a char boundary.
            None if b == b'#' || (b == b'/' && bytes.get(i + 1) == Some(&b'/')) => return Some(i),
            None => {}
        }
    }
    None
}

/// The leading whitespace of a line, excluding its own terminator (a blank
/// line is all terminator and must not donate a newline as "indentation").
/// How much `code` opens (`+`) or closes (`-`) bracket nesting.
fn bracket_depth(code: &str) -> i32 {
    code.matches('[').count() as i32 - code.matches(']').count() as i32
}

fn leading_ws(line: &str) -> &str {
    let end =
        line.find(|c: char| !c.is_whitespace() || c == '\n' || c == '\r').unwrap_or(line.len());
    &line[..end]
}

fn terminator_of(line: &str) -> &str {
    if line.ends_with("\r\n") {
        "\r\n"
    } else if line.ends_with('\n') {
        "\n"
    } else {
        ""
    }
}
