//! `tools/changelog.sh` — changelog fragments (#1545).
//!
//! Each user-facing PR adds `changelog.d/<N>.<category>.md` instead of editing
//! `CHANGELOG.md`, so concurrent PRs stop conflicting on one insertion point; the
//! release step assembles the fragments. These tests run the script against scratch
//! trees through `CHANGELOG_ROOT`, never the real `CHANGELOG.md`.
//!
//! Every rejection is paired with an accepted twin differing in the one property under
//! test, so a check that rejects everything (or nothing) cannot pass.
//!
//! Not feature-gated: must run in the base `--features ci` job.
//!
//! Scratch-tree paths are spelled `concat!("changelog.d", "/x")`, never as one literal:
//! `tests/slow_test_path_filter.rs` harvests repo-relative path literals in `tests/` as
//! inputs of the heavy fit suite, and these trees are not inputs of anything.

use std::path::{Path, PathBuf};
use std::process::{Command, Output};

fn repo_root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
}

fn script() -> PathBuf {
    repo_root().join("tools").join("changelog.sh")
}

const HEAD: &str = "# Changelog\n\nIntro.\n\n## [Unreleased]\n\n";
const TAIL: &str = "## [0.1.0] - 2026-01-01\n\n### Fixed\n- Old fix (#1).\n\n\
[Unreleased]: https://example.org/r/compare/v0.1.0...HEAD\n\
[0.1.0]: https://example.org/r/releases/tag/v0.1.0\n";

/// A fresh scratch tree holding `CHANGELOG.md` (empty `[Unreleased]`) and the given
/// fragments.
///
/// The directory is one no other call gets, in this process or another: `slot` alone
/// named a fixed path under `CARGO_TARGET_TMPDIR`, removed and rewritten per call, so two
/// runs of this binary sharing a target dir could read each other's fragments — one CI run
/// judged `bad-category`'s twin on `no-reference`'s content (#2409; #2090 is the same bug).
fn tree(slot: &str, fragments: &[(&str, &str)]) -> PathBuf {
    static SEQ: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
    let n = SEQ.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    let dir = PathBuf::from(env!("CARGO_TARGET_TMPDIR"))
        .join(format!("changelog-{slot}-{}-{n}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(dir.join("changelog.d")).unwrap();
    std::fs::write(dir.join("CHANGELOG.md"), format!("{HEAD}{TAIL}")).unwrap();
    std::fs::write(dir.join("changelog.d").join("README.md"), "not a fragment\n").unwrap();
    for (name, body) in fragments {
        std::fs::write(dir.join("changelog.d").join(name), body).unwrap();
    }
    dir
}

fn run(root: &Path, args: &[&str]) -> Output {
    Command::new("bash")
        .arg(script())
        .args(args)
        .env("CHANGELOG_ROOT", root)
        .output()
        .expect("run tools/changelog.sh")
}

fn stderr(o: &Output) -> String {
    String::from_utf8_lossy(&o.stderr).into_owned()
}

#[test]
fn the_script_is_executable() {
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        let mode = std::fs::metadata(script()).unwrap().permissions().mode();
        assert!(mode & 0o111 != 0, "tools/changelog.sh is not executable");
    }
}

/// `(file name, body)`.
type Fragment<'a> = (&'a str, &'a str);

/// Each malformed fragment is rejected with a message naming it, and its corrected twin
/// is accepted.
#[test]
fn check_rejects_each_malformed_fragment_and_accepts_its_twin() {
    let good =
        "- **A fix** (#12). More\n  words on a continuation line.\n\n  | a | b |\n  |---|---|\n";
    // (slot, malformed, accepted twin, expected message)
    let cases: &[(&str, Fragment, Fragment, &str)] = &[
        ("bad-name", ("fix-12.md", good), ("12.fixed.md", good), "name must be <N>.<category>.md"),
        (
            // A `..`-prefixed name escaped every glob spelling, so `check` never
            // saw it while `require` counted it as a fragment.
            "dot-dot-name",
            ("..12.fixed.md", good),
            ("12.fixed.md", good),
            "name must be <N>.<category>.md",
        ),
        (
            "zero-number",
            ("0.fixed.md", good),
            ("12.fixed.md", good),
            "name must be <N>.<category>.md",
        ),
        (
            "leading-zero",
            ("012.fixed.md", good),
            ("12.fixed.md", good),
            "name must be <N>.<category>.md",
        ),
        (
            "placeholder-reference",
            ("12.fixed.md", "- Fixed it (#0).\n"),
            ("12.fixed.md", "- Fixed it (#12).\n"),
            "no issue/PR reference",
        ),
        (
            "word-suffix",
            ("12-foo.fixed.md", good),
            ("12-2.fixed.md", good),
            "name must be <N>.<category>.md",
        ),
        (
            // A second entry is `-2`; `-1` / `-0` are not part of the grammar.
            "suffix-one",
            ("12-1.fixed.md", good),
            ("12-10.fixed.md", good),
            "name must be <N>.<category>.md",
        ),
        (
            "bad-category",
            ("12.bugfix.md", good),
            ("12.fixed.md", good),
            "unknown category 'bugfix'",
        ),
        ("empty", ("12.fixed.md", "\n  \n"), ("12.fixed.md", good), "empty"),
        (
            "not-a-bullet",
            ("12.fixed.md", "A fix (#12).\n"),
            ("12.fixed.md", "- A fix (#12).\n"),
            "line 1 must start a bullet",
        ),
        (
            "two-bullets",
            ("12.fixed.md", "- One (#12).\n- Two (#12).\n"),
            ("12.fixed.md", "- One (#12).\n  - Two, nested (#12).\n"),
            "must be a single bullet",
        ),
        (
            // One space does not reach the content column of `- `, so Markdown
            // reads ` - Two` as a SIBLING bullet, not a nested one.
            "one-space-sibling",
            ("12.fixed.md", "- One (#12).\n - Two (#12).\n"),
            ("12.fixed.md", "- One (#12).\n  - Two, nested (#12).\n"),
            "must be a single bullet",
        ),
        (
            "no-reference",
            ("12.fixed.md", "- Fixed the crash.\n"),
            ("12.fixed.md", "- Fixed the crash ([#12](https://example.org/issues/12)).\n"),
            "no issue/PR reference",
        ),
        (
            // CRLF passes every other rule and would assemble CR bytes.
            "crlf",
            ("12.fixed.md", "- One (#12).\r\n  More.\r\n"),
            ("12.fixed.md", "- One (#12).\n  More.\n"),
            "CR line endings",
        ),
        (
            "heading",
            ("12.fixed.md", "- One (#12).\n### Fixed\n"),
            ("12.fixed.md", "- One (#12).\n"),
            "must be a single bullet",
        ),
    ];
    for (slot, bad, ok, want) in cases {
        let t = tree(&format!("check-{slot}-ok"), &[*ok]);
        let o = run(&t, &["check"]);
        assert!(o.status.success(), "{slot}: twin {:?} rejected:\n{}", ok.0, stderr(&o));

        let t = tree(&format!("check-{slot}-bad"), &[*bad]);
        let o = run(&t, &["check"]);
        let err = stderr(&o);
        assert!(!o.status.success(), "{slot}: {:?} accepted", bad.0);
        assert!(err.contains(want), "{slot}: expected {want:?} in:\n{err}");
        assert!(err.contains(bad.0), "{slot}: message does not name {:?}:\n{err}", bad.0);
    }
}

/// A fragment is a plain file directly under `changelog.d/`. A reserved name is skipped
/// only as a plain file, so a `.gitkeep/` directory cannot smuggle paths past `check`.
#[cfg(unix)]
#[test]
fn check_rejects_directories_and_symlinks() {
    let t = tree("nonregular-dir", &[("1.fixed.md", "- x (#1).\n")]);
    std::fs::create_dir_all(t.join("changelog.d").join(".gitkeep")).unwrap();
    std::fs::write(t.join("changelog.d").join(".gitkeep").join("2.fixed.md"), "- y (#2).\n")
        .unwrap();
    let o = run(&t, &["check"]);
    assert!(!o.status.success(), "a .gitkeep/ directory passed");
    assert!(stderr(&o).contains(".gitkeep: not a regular file"), "{}", stderr(&o));

    let t = tree("nonregular-link", &[]);
    std::fs::write(t.join("target.md"), "- z (#3).\n").unwrap();
    std::os::unix::fs::symlink(t.join("target.md"), t.join("changelog.d").join("3.fixed.md"))
        .unwrap();
    let o = run(&t, &["check"]);
    assert!(!o.status.success(), "a symlinked fragment passed");
    assert!(stderr(&o).contains("3.fixed.md: not a regular file"), "{}", stderr(&o));

    // Twin: the same reserved name as a plain file is skipped silently.
    let t = tree("nonregular-ok", &[(".gitkeep", ""), ("1.fixed.md", "- x (#1).\n")]);
    let o = run(&t, &["check"]);
    assert!(o.status.success(), "{}", stderr(&o));
}

/// `[Unreleased]` must stay empty: an entry added there out of habit reintroduces the
/// conflict the fragments exist to remove. A long one still ends in the summary, with
/// exit 1: quoting its first lines through `| head -n 5` exited 141 before it (#2587).
#[test]
fn check_rejects_an_entry_written_under_unreleased() {
    let t = tree("unreleased-ok", &[]);
    assert!(run(&t, &["check"]).status.success());

    let t = tree("unreleased-bad", &[]);
    let habit = "- Habit (#9).\n".repeat(8192);
    std::fs::write(t.join("CHANGELOG.md"), format!("{HEAD}### Fixed\n{habit}\n{TAIL}")).unwrap();
    let o = run(&t, &["check"]);
    let err = stderr(&o);
    assert_eq!(o.status.code(), Some(1), "an [Unreleased] entry:\n{err}");
    assert!(err.contains("[Unreleased] must stay empty"), "{err}");
    assert!(err.contains("- Habit (#9)."), "does not quote the line:\n{err}");
    assert!(err.contains("1 problem(s) found"), "{err}");
}

/// Without exactly one `## [Unreleased]` heading an empty section and a missing one look
/// alike, and `assemble` once rewrote the links and deleted every fragment having
/// written them nowhere.
#[test]
fn a_missing_or_duplicate_unreleased_heading_is_refused_before_anything_is_deleted() {
    for (slot, changelog) in [
        ("missing", format!("# Changelog\n\n## [Unreleased-typo]\n\n{TAIL}")),
        ("duplicate", format!("{HEAD}## [Unreleased]\n\n{TAIL}")),
    ] {
        let t = tree(&format!("heading-{slot}"), &[("1.fixed.md", "- x (#1).\n")]);
        std::fs::write(t.join("CHANGELOG.md"), &changelog).unwrap();

        let o = run(&t, &["check"]);
        assert!(!o.status.success(), "{slot}: check passed");
        assert!(
            stderr(&o).contains("exactly one '## [Unreleased]' heading"),
            "{slot}: {}",
            stderr(&o)
        );

        let o = run(&t, &["assemble", "0.2.0", "--date", "2026-10-05"]);
        assert!(!o.status.success(), "{slot}: assemble passed");
        assert!(
            t.join("changelog.d").join("1.fixed.md").exists(),
            "{slot}: a refused assemble deleted the fragment"
        );
        assert_eq!(
            std::fs::read_to_string(t.join("CHANGELOG.md")).unwrap(),
            changelog,
            "{slot}: a refused assemble modified CHANGELOG.md"
        );
    }
}

#[test]
fn assemble_writes_a_keep_a_changelog_section_and_removes_the_fragments() {
    let t = tree(
        "assemble",
        &[
            ("20.fixed.md", "- Second fix (#20).\n\n\n"),
            // Interior blank lines and a table, as in the migrated fragments:
            // they must survive assembly verbatim.
            (
                "3.fixed.md",
                "- First fix (#3).\n  Continued.\n\n  | a | b |\n  |---|---|\n\n  After.\n",
            ),
            ("3-2.fixed.md", "- Another for #3.\n"),
            ("7.performance.md", "- Faster (#7).\n"),
            ("9.added.md", "- New thing (#9).\n"),
            ("40.security.md", "- Patched (#40).\n"),
            ("41.removed.md", "- Gone (#41).\n"),
            ("42.deprecated.md", "- Old (#42).\n"),
            ("43.changed.md", "- Different (#43).\n"),
        ],
    );
    // A mode no default produces: the rewrite must keep it (a `mktemp` file is 0600).
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        std::fs::set_permissions(t.join("CHANGELOG.md"), std::fs::Permissions::from_mode(0o640))
            .unwrap();
    }
    let o = run(&t, &["assemble", "v0.2.0", "--date", "2026-10-05"]);
    assert!(o.status.success(), "{}", stderr(&o));
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        let mode = std::fs::metadata(t.join("CHANGELOG.md")).unwrap().permissions().mode();
        assert_eq!(mode & 0o777, 0o640, "assemble changed CHANGELOG.md's mode");
    }

    let got = std::fs::read_to_string(t.join("CHANGELOG.md")).unwrap();
    // Every category, in Keep a Changelog order (+ Performance) regardless of file
    // order; within one, by number — 3 < 3-2 < 20, numerically.
    let want = "# Changelog\n\nIntro.\n\n## [Unreleased]\n\n\
## [0.2.0] - 2026-10-05\n\n\
### Added\n- New thing (#9).\n\n\
### Changed\n- Different (#43).\n\n\
### Deprecated\n- Old (#42).\n\n\
### Removed\n- Gone (#41).\n\n\
### Fixed\n- First fix (#3).\n  Continued.\n\n  | a | b |\n  |---|---|\n\n  After.\n- Another for #3.\n- Second fix (#20).\n\n\
### Security\n- Patched (#40).\n\n\
### Performance\n- Faster (#7).\n\n\
## [0.1.0] - 2026-01-01\n\n### Fixed\n- Old fix (#1).\n\n\
[Unreleased]: https://example.org/r/compare/v0.2.0...HEAD\n\
[0.2.0]: https://example.org/r/compare/v0.1.0...v0.2.0\n\
[0.1.0]: https://example.org/r/releases/tag/v0.1.0\n";
    assert_eq!(got, want);

    let left: Vec<_> = std::fs::read_dir(t.join("changelog.d"))
        .unwrap()
        .map(|e| e.unwrap().file_name().into_string().unwrap())
        .collect();
    assert_eq!(left, vec!["README.md".to_string()], "fragments not removed");

    // The result is itself a valid, empty-[Unreleased] tree.
    assert!(run(&t, &["check"]).status.success());

    // Twice is refused: there is nothing left, and 0.2.0 now exists.
    let o = run(&t, &["assemble", "0.2.0"]);
    assert!(!o.status.success());
    assert!(stderr(&o).contains("no fragments"), "{}", stderr(&o));
    std::fs::write(t.join("changelog.d").join("1.fixed.md"), "- x (#1).\n").unwrap();
    let o = run(&t, &["assemble", "0.2.0"]);
    assert!(!o.status.success());
    assert!(stderr(&o).contains("already has a ## [0.2.0]"), "{}", stderr(&o));
}

#[test]
fn assemble_refuses_invalid_fragments_and_versions() {
    let t = tree("assemble-invalid", &[("1.bogus.md", "- x (#1).\n")]);
    let before = std::fs::read_to_string(t.join("CHANGELOG.md")).unwrap();
    let o = run(&t, &["assemble", "0.2.0"]);
    assert!(!o.status.success(), "assembled an invalid fragment");
    assert_eq!(
        std::fs::read_to_string(t.join("CHANGELOG.md")).unwrap(),
        before,
        "CHANGELOG.md was modified by a refused assemble"
    );
    assert!(t.join("changelog.d").join("1.bogus.md").exists());

    for bad in [
        "next",
        "01.2.3",
        "1.02.3",
        "1.2.3-alpha..1",
        "1.2.3-",
        "1.2.3+build.1",
        "1.2.3-01",
        "1.2.3-rc.01",
    ] {
        let t = tree("assemble-version", &[("1.fixed.md", "- x (#1).\n")]);
        let o = run(&t, &["assemble", bad]);
        assert!(!o.status.success(), "{bad} accepted as a version");
        assert!(stderr(&o).contains("is not a release version"), "{bad}: {}", stderr(&o));
        assert!(t.join("changelog.d").join("1.fixed.md").exists());
    }
    // grep matches per line: a line break must not let a valid line vouch for junk.
    for (version, date) in [("junk\n1.2.3", "2026-10-05"), ("1.2.3", "x\n2026-10-05")] {
        let t = tree("assemble-multiline", &[("1.fixed.md", "- x (#1).\n")]);
        let o = run(&t, &["assemble", version, "--date", date]);
        assert!(!o.status.success(), "{version:?} / {date:?} accepted");
        assert!(stderr(&o).contains("single-line"), "{}", stderr(&o));
        assert!(t.join("changelog.d").join("1.fixed.md").exists());
    }
    for good in ["0.10.0", "v1.2.3", "1.2.3-rc.1", "1.2.3-alpha-2", "1.2.3-0", "1.2.3-0a"] {
        let t = tree("assemble-version-ok", &[("1.fixed.md", "- x (#1).\n")]);
        let o = run(&t, &["assemble", good, "--date", "2026-10-05"]);
        assert!(o.status.success(), "{good} refused: {}", stderr(&o));
    }
}

#[test]
fn preview_renders_the_pending_section() {
    let t = tree(
        "preview",
        &[("5.changed.md", "- Changed (#5).\n"), ("4.added.md", "- Added (#4).\n")],
    );
    let o = run(&t, &["preview"]);
    assert!(o.status.success(), "{}", stderr(&o));
    assert_eq!(
        String::from_utf8_lossy(&o.stdout),
        "## [Unreleased]\n\n### Added\n- Added (#4).\n\n### Changed\n- Changed (#5).\n"
    );
}

/// A scratch git repo with one base commit; returns (dir, base sha).
fn git_repo(slot: &str) -> (PathBuf, String) {
    let dir = tree(&format!("git-{slot}"), &[]);
    std::fs::create_dir_all(dir.join("src")).unwrap();
    std::fs::write(dir.join("src").join("lib.rs"), "// v1\n").unwrap();
    git(&dir, &["init", "-q", "-b", "main"]);
    git(&dir, &["add", "-A"]);
    git(&dir, &["commit", "-q", "-m", "base"]);
    let base = git(&dir, &["rev-parse", "HEAD"]);
    (dir, base.trim().to_string())
}

fn git(dir: &Path, args: &[&str]) -> String {
    let o = Command::new("git")
        .args(["-c", "user.name=t", "-c", "user.email=t@example.org", "-c", "commit.gpgsign=false"])
        .args(args)
        .current_dir(dir)
        .env_remove("GIT_DIR")
        .env_remove("GIT_WORK_TREE")
        .env_remove("GIT_INDEX_FILE")
        .output()
        .expect("git on PATH");
    assert!(o.status.success(), "git {args:?}: {}", stderr(&o));
    String::from_utf8_lossy(&o.stdout).into_owned()
}

fn commit_file(dir: &Path, rel: &str, body: &str) {
    let p = dir.join(rel);
    std::fs::create_dir_all(p.parent().unwrap()).unwrap();
    std::fs::write(&p, body).unwrap();
    git(dir, &["add", "-A"]);
    git(dir, &["commit", "-q", "-m", rel]);
}

/// The PR-level gate: a user-facing change without a fragment fails, naming the file it
/// expects; the fragment, or the opt-out label, makes it pass.
#[test]
fn require_fails_a_user_facing_change_without_a_fragment() {
    let (d, base) = git_repo("require");
    commit_file(&d, "src/lib.rs", "// v2\n");

    let o = run(&d, &["require", &base, "--pr", "77"]);
    let err = stderr(&o);
    assert!(!o.status.success(), "src/ change without a fragment passed");
    assert!(err.contains("Missing: changelog.d/77.<category>.md"), "{err}");
    assert!(err.contains("src/lib.rs"), "does not list the changed path:\n{err}");
    assert!(err.contains("no-changelog"), "does not name the opt-out label:\n{err}");

    // The opt-out is the boolean the workflow computes from the label; anything but
    // `true`/`false` is a usage error, not a silent pass.
    let o = run(&d, &["require", &base, "--pr", "77", "--opt-out", "false"]);
    assert!(!o.status.success(), "--opt-out false opted out");
    let o = run(&d, &["require", &base, "--pr", "77", "--opt-out", "no-changelog"]);
    assert!(!o.status.success(), "a non-boolean --opt-out passed");
    assert!(stderr(&o).contains("must be true or false"), "{}", stderr(&o));
    let o = run(&d, &["require", &base, "--pr", "77", "--opt-out", "true"]);
    assert!(o.status.success(), "{}", stderr(&o));

    // A README edit does not count as a fragment; a fragment does.
    commit_file(&d, concat!("changelog.d", "/README.md"), "edited\n");
    assert!(!run(&d, &["require", &base, "--pr", "77"]).status.success());
    commit_file(&d, concat!("changelog.d", "/77.fixed.md"), "- Fixed (#77).\n");
    let o = run(&d, &["require", &base, "--pr", "77"]);
    assert!(o.status.success(), "{}", stderr(&o));
}

/// Only a fragment this PR ADDS counts: rewording or renaming another PR's pending
/// fragment does not describe this change.
#[test]
fn require_counts_only_an_added_fragment() {
    for (slot, edit) in [("modify", false), ("rename", true)] {
        let (d, _) = git_repo(&format!("only-added-{slot}"));
        commit_file(&d, concat!("changelog.d", "/10.fixed.md"), "- Someone else's fix (#10).\n");
        let base = git(&d, &["rev-parse", "HEAD"]).trim().to_string();
        commit_file(&d, "src/lib.rs", "// v2\n");
        if edit {
            git(
                &d,
                &[
                    "mv",
                    concat!("changelog.d", "/10.fixed.md"),
                    concat!("changelog.d", "/11.fixed.md"),
                ],
            );
            git(&d, &["commit", "-q", "-m", "rename"]);
        } else {
            commit_file(&d, concat!("changelog.d", "/10.fixed.md"), "- Reworded fix (#10).\n");
        }
        let o = run(&d, &["require", &base, "--pr", "11"]);
        assert!(!o.status.success(), "{slot} of an existing fragment counted as this PR's own");
    }
}

/// A rename reports only its destination, so moving production code into a test file
/// must still count as touching user-facing code.
#[test]
fn require_sees_the_source_side_of_a_rename() {
    let (d, base) = git_repo("rename-src");
    git(&d, &["mv", "src/lib.rs", "src/lib_tests.rs"]);
    git(&d, &["commit", "-q", "-m", "rename"]);
    let o = run(&d, &["require", &base, "--pr", "5"]);
    assert!(!o.status.success(), "src/lib.rs -> src/lib_tests.rs passed as test-only");
    assert!(stderr(&o).contains("src/lib.rs"), "{}", stderr(&o));
}

#[test]
fn require_skips_changes_that_are_not_user_facing() {
    for (slot, rel) in [
        ("tests-sibling", "src/stats/npde_tests.rs"),
        ("tests-dir", "src/api/tests/fit_tests.rs"),
        ("root-tests", "tests/foo.rs"),
        ("docs", concat!("docs", "/index.qmd")),
        ("member-tests", "crates/ferx-cli/tests/cli.rs"),
    ] {
        let (d, base) = git_repo(&format!("skip-{slot}"));
        commit_file(&d, rel, "x\n");
        let o = run(&d, &["require", &base, "--pr", "5"]);
        assert!(o.status.success(), "{rel} demanded a fragment:\n{}", stderr(&o));
    }
    // The twins: production source under EVERY configured prefix is user-facing.
    for (slot, rel) in [
        ("core-src", "src/stats/npde.rs"),
        ("cli-src", "crates/ferx-cli/src/main.rs"),
        ("tools-src", "crates/ferx-tools/src/lib.rs"),
        ("search-src", "crates/ferx-search/src/lib.rs"),
        // `git diff --name-only` quotes non-ASCII under the default `core.quotePath`,
        // and always quotes a `"`: neither may hide the `src/` prefix.
        ("unicode", "src/modèles.rs"),
        ("quote", "src/a\"b.rs"),
    ] {
        let (d, base) = git_repo(&format!("facing-{slot}"));
        commit_file(&d, rel, "x\n");
        let o = run(&d, &["require", &base, "--pr", "5"]);
        assert!(!o.status.success(), "{rel} passed without a fragment");
        if slot != "quote" {
            assert!(stderr(&o).contains(rel), "{rel}: {}", stderr(&o));
        }
    }
}

/// Only a fragment directly under `changelog.d/` counts as this PR's entry.
#[test]
fn require_ignores_a_path_nested_under_changelog_d() {
    let (d, base) = git_repo("nested-fragment");
    commit_file(&d, "src/lib.rs", "// v2\n");
    commit_file(&d, concat!("changelog.d", "/.gitkeep/5.fixed.md"), "- x (#5).\n");
    let o = run(&d, &["require", &base, "--pr", "5"]);
    assert!(!o.status.success(), "a nested path counted as a fragment");
}

/// Deleting another PR's pending fragment drops it from the next release, so it fails
/// even alongside this PR's own fragment and even under the opt-out — unless the entry
/// was assembled into CHANGELOG.md, which is what a release PR does.
#[test]
fn require_refuses_to_drop_a_pending_fragment_except_into_the_changelog() {
    let (d, _) = git_repo("drop-pending");
    commit_file(&d, concat!("changelog.d", "/10.fixed.md"), "- Someone else's fix (#10).\n");
    let base = git(&d, &["rev-parse", "HEAD"]).trim().to_string();
    git(&d, &["rm", "-q", concat!("changelog.d", "/10.fixed.md")]);
    commit_file(&d, concat!("changelog.d", "/11.fixed.md"), "- Mine (#11).\n");
    commit_file(&d, "src/lib.rs", "// v2\n");
    for opt_out in ["false", "true"] {
        let o = run(&d, &["require", &base, "--pr", "11", "--opt-out", opt_out]);
        assert!(!o.status.success(), "opt-out {opt_out}: dropped #10 passed");
        assert!(stderr(&o).contains(concat!("changelog.d", "/10.fixed.md")), "{}", stderr(&o));
    }

    // Not enough: only the FIRST line of a multi-line fragment copied into the
    // changelog, or the text already there before this PR.
    let body = "- Someone else's fix (#10).\n  With a continuation.\n";
    let (d, _) = git_repo("drop-partial");
    commit_file(&d, concat!("changelog.d", "/10.fixed.md"), body);
    let base = git(&d, &["rev-parse", "HEAD"]).trim().to_string();
    git(&d, &["rm", "-q", concat!("changelog.d", "/10.fixed.md")]);
    let cl = std::fs::read_to_string(d.join("CHANGELOG.md")).unwrap();
    commit_file(
        &d,
        "CHANGELOG.md",
        &cl.replace("- Old fix (#1).\n", "- Old fix (#1).\n- Someone else's fix (#10).\n"),
    );
    let o = run(&d, &["require", &base, "--pr", "12"]);
    assert!(!o.status.success(), "a partially copied fragment counted as assembled");

    let (d, _) = git_repo("drop-preexisting");
    let cl = std::fs::read_to_string(d.join("CHANGELOG.md")).unwrap();
    commit_file(
        &d,
        "CHANGELOG.md",
        &cl.replace("- Old fix (#1).\n", &format!("- Old fix (#1).\n{body}")),
    );
    commit_file(&d, concat!("changelog.d", "/10.fixed.md"), body);
    let base = git(&d, &["rev-parse", "HEAD"]).trim().to_string();
    git(&d, &["rm", "-q", concat!("changelog.d", "/10.fixed.md")]);
    git(&d, &["commit", "-q", "-m", "drop"]);
    let o = run(&d, &["require", &base, "--pr", "12"]);
    assert!(!o.status.success(), "text already in the changelog counted as assembled");

    // Nor are the right lines in the wrong order, or a repeated line added once:
    // the fragment must appear as one contiguous run.
    for (slot, frag, added) in [
        ("reordered", "- A (#10).\n  one.\n  two.\n", "- A (#10).\n  two.\n  one.\n"),
        ("deduplicated", "- A (#10).\n  same.\n  same.\n", "- A (#10).\n  same.\n"),
        (
            // An interior blank line around a table is Markdown, not padding.
            "blank-dropped",
            "- A (#10).\n  one.\n\n  | a | b |\n  |---|---|\n",
            "- A (#10).\n  one.\n  | a | b |\n  |---|---|\n",
        ),
    ] {
        let (d, _) = git_repo(&format!("drop-{slot}"));
        commit_file(&d, concat!("changelog.d", "/10.fixed.md"), frag);
        let base = git(&d, &["rev-parse", "HEAD"]).trim().to_string();
        git(&d, &["rm", "-q", concat!("changelog.d", "/10.fixed.md")]);
        let cl = std::fs::read_to_string(d.join("CHANGELOG.md")).unwrap();
        commit_file(
            &d,
            "CHANGELOG.md",
            &cl.replace("- Old fix (#1).\n", &format!("- Old fix (#1).\n{added}")),
        );
        let o = run(&d, &["require", &base, "--pr", "12"]);
        assert!(!o.status.success(), "{slot} copy counted as assembled");
    }

    // A rename is refused even when the old body was assembled, so the deletion
    // half is satisfied and only the rename rule can fail it: the renamed file
    // would be released a second time.
    let (d, _) = git_repo("rename-assembled");
    commit_file(&d, concat!("changelog.d", "/10.fixed.md"), body);
    let base = git(&d, &["rev-parse", "HEAD"]).trim().to_string();
    git(
        &d,
        &["mv", concat!("changelog.d", "/10.fixed.md"), concat!("changelog.d", "/11.fixed.md")],
    );
    let cl = std::fs::read_to_string(d.join("CHANGELOG.md")).unwrap();
    commit_file(
        &d,
        "CHANGELOG.md",
        &cl.replace("- Old fix (#1).\n", &format!("- Old fix (#1).\n{body}")),
    );
    let o = run(&d, &["require", &base, "--pr", "12"]);
    assert!(!o.status.success(), "a rename passed");
    assert!(stderr(&o).contains("renames pending changelog fragment"), "{}", stderr(&o));

    // The release twin: the same deletion, with the entry now in CHANGELOG.md.
    // A table fragment rides along: its interior blank lines must pass both checks
    // when `assemble` wrote it.
    let (d, _) = git_repo("drop-assembled");
    commit_file(&d, concat!("changelog.d", "/10.fixed.md"), body);
    commit_file(
        &d,
        concat!("changelog.d", "/11.added.md"),
        "- Table (#11).\n\n  | a | b |\n  |---|---|\n\n  After.\n",
    );
    let base = git(&d, &["rev-parse", "HEAD"]).trim().to_string();
    let o = run(&d, &["assemble", "0.2.0", "--date", "2026-10-05"]);
    assert!(o.status.success(), "{}", stderr(&o));
    git(&d, &["add", "-A"]);
    git(&d, &["commit", "-q", "-m", "release"]);
    let o = run(&d, &["require", &base, "--pr", "12"]);
    assert!(o.status.success(), "a release PR was refused: {}", stderr(&o));
}

/// `preflight.sh changelog` must propagate the script's failure, not just print it.
#[test]
fn the_preflight_group_fails_when_the_fragments_do() {
    let preflight = repo_root().join("tools").join("preflight.sh");
    let ok = tree("preflight-ok", &[("1.fixed.md", "- x (#1).\n")]);
    let bad = tree("preflight-bad", &[("1.nope.md", "- x (#1).\n")]);

    let o = Command::new("bash")
        .arg(&preflight)
        .arg("changelog")
        .env("CHANGELOG_ROOT", &ok)
        .output()
        .unwrap();
    assert!(o.status.success(), "{}", stderr(&o));

    let o = Command::new("bash")
        .arg(&preflight)
        .arg("changelog")
        .env("CHANGELOG_ROOT", &bad)
        .output()
        .unwrap();
    let err = stderr(&o);
    assert!(!o.status.success(), "preflight passed over an invalid fragment");
    assert!(err.contains("preflight FAILED in group 'changelog'"), "{err}");
    assert!(err.contains("CI job:   Changelog"), "{err}");
}

/// The workflow's wiring is what makes `require` a gate: each of these lines has a
/// one-token edit (`HEAD^1` -> `HEAD`, dropping `unlabeled`, a shallow checkout) that
/// leaves every test above green and the gate inert or stale.
#[test]
fn the_changelog_workflow_is_wired_to_the_pr_base_and_its_labels() {
    let p = repo_root().join(".github").join("workflows").join("changelog.yml");
    let yml = std::fs::read_to_string(&p).unwrap();
    let lines: Vec<&str> = yml.lines().map(str::trim).filter(|l| !l.starts_with('#')).collect();
    // Context-bearing, indentation and all: `pull_request_target:` (base-branch code,
    // an empty diff) or another target branch must not keep these lines green.
    for want in [
        "\non:\n  pull_request:\n    branches: [main, 'release-*']\n    \
         types: [opened, synchronize, reopened, edited, labeled, unlabeled]\n",
        "\npermissions:\n  contents: read\n",
    ] {
        assert!(yml.contains(want), "changelog.yml lost:\n{want}");
    }
    for want in [
        "fetch-depth: 0",
        "PR: ${{ github.event.pull_request.number }}",
        "NO_CHANGELOG: ${{ contains(github.event.pull_request.labels.*.name, 'no-changelog') }}",
        r#"git rev-parse --verify -q HEAD^2 >/dev/null || { echo "HEAD is not the PR merge commit" >&2; exit 1; }"#,
        r#"tools/changelog.sh require HEAD^1 --pr "$PR" --opt-out "$NO_CHANGELOG""#,
    ] {
        assert!(lines.contains(&want), "changelog.yml lost `{want}` — see #1545");
    }
    // `pull_request.base.sha` is the base the PR last saw, not the one the merge
    // was built on: diffing against it charges `main`'s commits to the PR (#3235).
    assert!(
        !lines.iter().any(|l| l.contains("base.sha")),
        "changelog.yml diffs against the stale PR base (#3235)"
    );
    // The default checkout is the PR's merge commit. A `ref:` override (e.g. to
    // `base.sha`) makes HEAD the base, the diff empty, and the gate inert.
    assert!(
        !lines.iter().any(|l| l.starts_with("ref:")),
        "changelog.yml overrides the checkout ref"
    );
    // A path filter would skip exactly the source-only PRs the gate exists for.
    assert!(
        !lines.iter().any(|l| l.starts_with("paths:") || l.starts_with("paths-ignore:")),
        "changelog.yml filters its trigger by path"
    );
    // No step may mask the gate.
    assert!(
        !lines.iter().any(|l| l.trim_start_matches("- ").starts_with("continue-on-error:")
            || l.trim_start_matches("- ").starts_with("if:")),
        "changelog.yml can skip itself or pass while red"
    );
}

/// No loop in the script may read a here-document. Bash writes one to a temp file, and
/// when it cannot, the loop runs zero times and `set -e` does not notice: `check`
/// reported every fragment OK having read none. Lists are split in-process instead
/// (`load_fragments`, `user_facing_of`).
#[test]
fn no_loop_in_the_script_reads_a_here_document() {
    let src = std::fs::read_to_string(script()).unwrap();
    // Comments dropped, then every space, tab, newline and line-continuation
    // backslash, so `done  <<EOF` and `done \` + `<<EOF` on the next line are caught
    // too. `usage`'s `cat <<EOF` is not a loop and squeezes to `cat<<EOF`.
    let squeezed: String = src
        .lines()
        .filter(|l| !l.trim_start().starts_with('#'))
        .flat_map(str::chars)
        .filter(|c| !c.is_whitespace() && *c != '\\')
        .collect();
    assert!(!squeezed.contains("done<<"), "a loop in tools/changelog.sh reads a here-document");
    // The scan itself must see the shapes it claims to.
    for shape in ["done  <<EOF\n", "done \\\n  <<EOF\n", "done <<<\"$x\"\n"] {
        let s: String = shape.chars().filter(|c| !c.is_whitespace() && *c != '\\').collect();
        assert!(s.contains("done<<"), "{shape:?} escapes the scan");
    }
}

/// `--date` is a calendar date, not just a `NNNN-NN-NN` shape.
#[test]
fn assemble_refuses_an_impossible_date() {
    for bad in ["2026-02-31", "2026-13-01", "2026-00-10", "2025-02-29", "2100-02-29"] {
        let t = tree("date-bad", &[("1.fixed.md", "- x (#1).\n")]);
        let o = run(&t, &["assemble", "0.2.0", "--date", bad]);
        assert!(!o.status.success(), "{bad} accepted");
        assert!(stderr(&o).contains("not a calendar date"), "{}", stderr(&o));
        assert!(t.join("changelog.d").join("1.fixed.md").exists());
    }
    for good in ["2024-02-29", "2000-02-29", "2026-12-31", "2026-04-30"] {
        let t = tree("date-good", &[("1.fixed.md", "- x (#1).\n")]);
        let o = run(&t, &["assemble", "0.2.0", "--date", good]);
        assert!(o.status.success(), "{good} refused: {}", stderr(&o));
    }
}

/// A release PR must leave nothing pending — in CI its HEAD is the merge with `main`,
/// so a fragment that landed there after assembly shows up here.
#[test]
fn require_fails_a_release_pr_that_leaves_a_fragment_pending() {
    let (d, _) = git_repo("release-leftover");
    commit_file(&d, concat!("changelog.d", "/10.fixed.md"), "- Fix (#10).\n");
    let base = git(&d, &["rev-parse", "HEAD"]).trim().to_string();
    let o = run(&d, &["assemble", "0.2.0", "--date", "2026-10-05"]);
    assert!(o.status.success(), "{}", stderr(&o));
    git(&d, &["add", "-A"]);
    git(&d, &["commit", "-q", "-m", "release"]);
    // Twin: the clean release PR passes.
    let o = run(&d, &["require", &base, "--pr", "12"]);
    assert!(o.status.success(), "{}", stderr(&o));

    commit_file(&d, concat!("changelog.d", "/20.fixed.md"), "- Later fix (#20).\n");
    let o = run(&d, &["require", &base, "--pr", "12"]);
    assert!(!o.status.success(), "a release PR leaving #20 pending passed");
    assert!(stderr(&o).contains(concat!("changelog.d", "/20.fixed.md")), "{}", stderr(&o));
}

/// #3235: CI checks out `refs/pull/N/merge`, whose first parent is the base branch's
/// *current* tip, while `pull_request.base.sha` stays at the commit the PR last saw.
/// Diffed against that stale base, `main`'s own release (a reworded fragment, then
/// `assemble`, then a fragment added after it) reads as this PR's: one false red for
/// a "lost" fragment, one for a release PR leaving fragments pending. Against the
/// merge's first parent, which is what `changelog.yml` passes, only the PR remains.
#[test]
fn require_against_the_merge_first_parent_ignores_main_since_a_stale_base() {
    // One run per false red: a reworded-then-assembled fragment reads as lost; a
    // plain release reads as this PR's, leaving #20 "pending".
    for (slot, reword, flagged) in
        [("reworded", true, "/10.fixed.md"), ("release", false, "/20.fixed.md")]
    {
        let (d, _) = git_repo(&format!("stale-base-{slot}"));
        commit_file(&d, concat!("changelog.d", "/10.fixed.md"), "- Fix (#10).\n");
        let stale = git(&d, &["rev-parse", "HEAD"]).trim().to_string();

        // The PR, branched at the stale base: a source change and its own fragment.
        git(&d, &["checkout", "-q", "-b", "pr"]);
        commit_file(&d, "src/lib.rs", "// v2\n");
        commit_file(&d, concat!("changelog.d", "/11.fixed.md"), "- Mine (#11).\n");

        // `main` moves on: (reword #10,) release, then a new pending fragment.
        git(&d, &["checkout", "-q", "main"]);
        if reword {
            commit_file(&d, concat!("changelog.d", "/10.fixed.md"), "- Fix, reworded (#10).\n");
        }
        let o = run(&d, &["assemble", "0.2.0", "--date", "2026-10-05"]);
        assert!(o.status.success(), "{}", stderr(&o));
        git(&d, &["add", "-A"]);
        git(&d, &["commit", "-q", "-m", "release"]);
        commit_file(&d, concat!("changelog.d", "/20.fixed.md"), "- Later fix (#20).\n");

        // What `actions/checkout` builds for a PR event: main first, the PR second.
        git(&d, &["merge", "-q", "--no-ff", "-m", "merge pr", "pr"]);

        // The straddle: the stale base reproduces the false red ...
        let o = run(&d, &["require", &stale, "--pr", "11"]);
        let err = stderr(&o);
        assert!(!o.status.success(), "{slot}: the stale base no longer reproduces #3235");
        assert!(err.contains(&format!("changelog.d{flagged}")), "{slot}: {err}");
        // ... and the merge's first parent sees only the PR, which is clean.
        let o = run(&d, &["require", "HEAD^1", "--pr", "11"]);
        assert!(o.status.success(), "{slot}: {}", stderr(&o));
        // Still a gate: without its fragment the same PR fails against HEAD^1.
        git(&d, &["rm", "-q", concat!("changelog.d", "/11.fixed.md")]);
        git(&d, &["commit", "-q", "--amend", "--no-edit"]);
        let o = run(&d, &["require", "HEAD^1", "--pr", "11"]);
        assert!(!o.status.success(), "{slot}: HEAD^1 made the gate inert");
        let err = stderr(&o);
        assert!(err.contains("Missing: changelog.d/11.<category>.md"), "{slot}: {err}");
    }
}

/// The tag-time backstop run by `release.yml`.
#[test]
fn released_requires_the_section_and_nothing_pending() {
    let t = tree("released-ok", &[]);
    for tag in ["v0.1.0", "0.1.0", "refs/tags/v0.1.0"] {
        let o = run(&t, &["released", tag]);
        assert!(o.status.success(), "{tag}: {}", stderr(&o));
    }

    let o = run(&t, &["released", "v0.2.0"]);
    assert!(!o.status.success(), "a tag with no section passed");
    assert!(stderr(&o).contains("no '## [0.2.0] - <date>' section"), "{}", stderr(&o));
    // `.` is literal: 0x1x0 is not 0.1.0.
    assert!(!run(&t, &["released", "v0x1x0"]).status.success());

    let t = tree("released-pending", &[("20.fixed.md", "- Later fix (#20).\n")]);
    let o = run(&t, &["released", "v0.1.0"]);
    assert!(!o.status.success(), "a tag with a pending fragment passed");
    assert!(stderr(&o).contains(concat!("changelog.d", "/20.fixed.md")), "{}", stderr(&o));
}

/// `release.yml` must run the backstop before it publishes anything.
#[test]
fn the_release_workflow_checks_the_changelog_before_publishing() {
    let p = repo_root().join(".github").join("workflows").join("release.yml");
    let yml = std::fs::read_to_string(&p).unwrap();
    let check = yml
        .find(r#"run: tools/changelog.sh released "$TAG""#)
        .expect("release.yml does not run `tools/changelog.sh released`");
    let publish = yml
        .find("softprops/action-gh-release")
        .expect("release.yml no longer publishes with action-gh-release");
    assert!(check < publish, "the changelog check runs after publishing");
    assert!(
        yml.contains("TAG: ${{ github.event.inputs.tag || github.ref_name }}"),
        "release.yml passes the wrong tag"
    );
    // It must check the TAGGED tree (`ref: main` would validate main while a hotfix
    // tag from a release branch publishes), and nothing may mask a red check.
    assert!(
        yml.contains("ref: ${{ github.event.inputs.tag || github.ref }}"),
        "release.yml no longer checks out the tag"
    );
    let masking: Vec<&str> = yml
        .lines()
        .map(|l| l.trim().trim_start_matches("- "))
        .filter(|l| l.starts_with("if:") || l.starts_with("continue-on-error:"))
        .collect();
    assert!(masking.is_empty(), "release.yml can skip or ignore the changelog check: {masking:?}");
}

/// The directory and its README are required: without them an empty tree and a
/// deleted one would look the same.
#[test]
fn check_requires_the_directory_and_its_readme() {
    let t = tree("no-readme", &[("1.fixed.md", "- x (#1).\n")]);
    std::fs::remove_file(t.join("changelog.d").join("README.md")).unwrap();
    let o = run(&t, &["check"]);
    assert!(!o.status.success(), "check passed without README.md");
    assert!(stderr(&o).contains("README.md: missing"), "{}", stderr(&o));

    let t = tree("no-dir", &[]);
    std::fs::remove_dir_all(t.join("changelog.d")).unwrap();
    let o = run(&t, &["check"]);
    assert!(!o.status.success(), "check passed without changelog.d/");
    assert!(stderr(&o).contains("no changelog.d/ directory"), "{}", stderr(&o));
}

/// `ci.yml`'s `Changelog` job validates the PR's own fragments only on the default
/// (merge) checkout. With `ref: main` it would inspect the base branch, and a malformed
/// fragment added by the PR would pass both workflows (`require` only asks whether
/// one was added). The delegation itself is pinned in `preflight_owns_the_fast_gates`.
#[test]
fn the_ci_changelog_job_checks_the_pr_tree() {
    let p = repo_root().join(".github").join("workflows").join("ci.yml");
    let yml = std::fs::read_to_string(&p).unwrap();
    let start = yml.find("\n  changelog:\n").expect("ci.yml has no `changelog` job");
    // Past the `\n  changelog:\n` header; the job ends at the next key indented by
    // exactly two spaces (the next job).
    let rest = &yml[start + "\n  changelog:\n".len()..];
    let end = rest
        .match_indices("\n  ")
        .map(|(i, _)| i)
        .find(|&i| {
            let line = &rest[i + 3..];
            !line.starts_with(' ') && !line.starts_with('#') && !line.starts_with('-')
        })
        .unwrap_or(rest.len());
    let job = &rest[..end];
    assert!(job.contains("run: tools/preflight.sh changelog"), "job body mis-sliced:\n{job}");
    assert!(
        !job.lines().any(|l| l.trim_start().starts_with("ref:")),
        "the Changelog job checks out a ref other than the PR:\n{job}"
    );
}

/// A fragment decided on line 1 gets the same verdict at any length (#2587). `check`
/// piped `printf '%s' "$body"` into `head -n 1`, `awk … exit` and `grep -q`, which can
/// exit before `printf` has written the body: its next write took SIGPIPE, and under
/// `pipefail` a match read as a miss, or `set -e` ended the script silently with 141.
/// Past the pipe buffer `printf` is still writing when they exit, so 128 KiB fails
/// every run, not at a scheduler-dependent rate.
#[test]
fn check_judges_a_long_fragment_by_its_first_line() {
    let rest = "  words on a continuation line.\n".repeat(4096);
    for (slot, first, want) in [
        ("long-ok", "- A fix (#12).\n", None),
        ("long-crlf", "- A fix (#12).\r\n", Some("CR line endings")),
        ("long-two-bullets", "- A fix (#12).\n- Two (#12).\n", Some("must be a single bullet")),
        ("long-no-ref", "- A fix.\n", Some("no issue/PR reference")),
    ] {
        let o = run(&tree(slot, &[("12.fixed.md", &format!("{first}{rest}"))]), &["check"]);
        match want {
            None => assert!(o.status.success(), "{slot}: rejected:\n{}", stderr(&o)),
            Some(w) => assert!(
                !o.status.success() && stderr(&o).contains(w),
                "{slot}: expected {w:?}, got {:?}:\n{}",
                o.status,
                stderr(&o)
            ),
        }
    }
}

/// Every fragment is validated, not just the first: the malformed one sorts AFTER a
/// valid one here.
#[test]
fn check_validates_every_fragment_not_just_the_first() {
    let t =
        tree("mixed", &[("1.fixed.md", "- Fine (#1).\n"), ("2.fixed.md", "Not a bullet (#2).\n")]);
    let o = run(&t, &["check"]);
    assert!(!o.status.success(), "a malformed second fragment passed");
    assert!(stderr(&o).contains("2.fixed.md"), "{}", stderr(&o));
}

/// `assemble` rewrites every `[Unreleased]: ` line, so a second (even malformed)
/// definition must be refused before anything changes.
#[test]
fn assemble_refuses_a_duplicate_unreleased_link() {
    let t = tree("dup-link", &[("1.fixed.md", "- x (#1).\n")]);
    let cl = format!("{HEAD}{TAIL}[Unreleased]: broken\n");
    std::fs::write(t.join("CHANGELOG.md"), &cl).unwrap();
    let o = run(&t, &["assemble", "0.2.0", "--date", "2026-10-05"]);
    assert!(!o.status.success(), "assembled over two [Unreleased] links");
    assert!(stderr(&o).contains("exactly one '[Unreleased]:'"), "{}", stderr(&o));
    assert_eq!(std::fs::read_to_string(t.join("CHANGELOG.md")).unwrap(), cl);
    assert!(t.join("changelog.d").join("1.fixed.md").exists());
}

/// Every deleted fragment is verified, not just the first: #10 is assembled exactly,
/// #20 is missing from the changelog.
#[test]
fn require_verifies_every_deleted_fragment() {
    let (d, _) = git_repo("two-deletions");
    commit_file(&d, concat!("changelog.d", "/10.fixed.md"), "- Ten (#10).\n");
    commit_file(&d, concat!("changelog.d", "/20.fixed.md"), "- Twenty (#20).\n");
    let base = git(&d, &["rev-parse", "HEAD"]).trim().to_string();
    git(
        &d,
        &[
            "rm",
            "-q",
            concat!("changelog.d", "/10.fixed.md"),
            concat!("changelog.d", "/20.fixed.md"),
        ],
    );
    let cl = std::fs::read_to_string(d.join("CHANGELOG.md")).unwrap();
    commit_file(
        &d,
        "CHANGELOG.md",
        &cl.replace(
            "## [0.1.0]",
            "## [0.2.0] - 2026-10-05\n\n### Fixed\n- Ten (#10).\n\n## [0.1.0]",
        ),
    );
    let o = run(&d, &["require", &base, "--pr", "12"]);
    assert!(!o.status.success(), "#20 was dropped and the PR passed");
    let err = stderr(&o);
    assert!(err.contains(concat!("changelog.d", "/20.fixed.md")), "{err}");
    assert!(!err.contains(concat!("changelog.d", "/10.fixed.md")), "#10 was assembled:\n{err}");
}
