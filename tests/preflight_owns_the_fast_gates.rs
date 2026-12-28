//! Guard: the `Check`, `Clippy`, `Format`, `Rustdoc` and `Changelog` jobs in
//! `.github/workflows/ci.yml` must run their cargo commands **through
//! `tools/preflight.sh`**, and that script must actually fail when a gate fails (#1157).
//!
//! The point of the script is not documentation — it is that CI executes the same list a
//! developer runs before pushing, so "green locally" and "green in CI" cannot mean
//! different things. A script that only *describes* the commands drifts the first time
//! somebody edits the workflow, and drifts silently: the local gate keeps passing while
//! CI checks something else. That is the failure this exists to prevent, and it has a
//! precedent — on #1133 a suite of 4634 passing tests was reported green while
//! `--features ci,nn,slow-tests` had been failing to compile for an entire commit,
//! because the local run and the CI run were not the same set.
//!
//! Five invariants:
//!
//!  1. Those jobs contain **no inline `run: cargo …` step**, and neither skip
//!     themselves (`if:`) nor tolerate failure (`continue-on-error`). Each is a way for
//!     the two lists to diverge, or for a red gate to report green.
//!  2. Each of them **does** invoke `tools/preflight.sh <group>` with its own group.
//!  3. A failing command makes the script exit non-zero **from every position in the
//!     list**, not just the last one.
//!  4. A no-argument run is `ALL_GROUPS` minus `OPT_IN_GROUPS`, and every opt-in group
//!     is either named by a job in `ci.yml` or pinned by (5). An opt-in group exists
//!     because it runs a test suite rather than a compile, and the failure it invites
//!     is a gate that runs in neither place.
//!  5. **Both modes are exercised per PR.** The two coverage jobs build a profile whose
//!     `debug-assertions` is ON and arm the canary proving it (#1248); the
//!     `release-semantics` group builds one where they are OFF and arms the inverse
//!     canary (#1293). Each is asserted against Cargo.toml, resolving `inherits`.
//!
//! (5) is a pair, and the pairing is the point. #344 gave the guards a job of their own;
//! #1248 retired it in favour of `[profile.ci-cov]`, since dead guards cost not just an
//! unrun invariant but a permanently-missed block of patch lines. That fix, alone, left
//! no per-PR job running the crate the way a user's build behaves — several tests assert
//! one thing under a live guard and another without one, so a mode that no job builds is
//! a set of assertions nothing checks. Hence the mirror lane, and hence both directions
//! being pinned here rather than resting on nobody editing a profile.
//!
//! (5) is also why (4) has an exception rather than a third delegating job: the coverage
//! jobs run `cargo llvm-cov`, so they cannot call a preflight group without running the
//! suite again — which is the 32–42 min that retiring #344's job saved.
//!
//! (3) is not hypothetical. The first version of the script returned a status from `run`
//! and propagated it through a group function and a `case … esac || { …; exit 1; }` —
//! and bash suspends `errexit` for every command of an AND-OR list but the last, then
//! carries that suspension into the body of any function called there. So the `return 1`
//! stopped nothing, each group reported its *last* command's status, and four of the five
//! `cargo check` lines could fail with the script printing "preflight OK" and exiting 0.
//! The two tests that existed at the time both passed: they only ever ran `--list` and
//! `--help`, neither of which executes a gate. A gate nobody has watched fail is not a
//! gate.
//!
//! Deliberately NOT asserted: that the script's command list matches some second copy
//! here. There is no second copy — the script is the only list, which is the whole design.
//! What these tests pin is that the workflow keeps *delegating* to it and that the script
//! keeps *enforcing* it.
//!
//! The `public-api` job is out of scope for (1) and (2): it needs a pinned dated nightly
//! and a pinned `cargo-public-api` installed as separate workflow steps, so it calls
//! `tools/update-public-api.sh --check` directly. `preflight.sh public-api` runs that same
//! script, so a developer's full local run still covers it.
//!
//! Not feature-gated, so it runs in `Tests + coverage (core)` — the per-PR job that
//! executes the Tier-1/2 suite under `--features ferx-core/ci`.

use std::path::{Path, PathBuf};
use std::process::Command;

fn repo_root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
}

fn preflight() -> PathBuf {
    repo_root().join("tools").join("preflight.sh")
}

/// One `NAME=(a b c)` array literal out of `tools/preflight.sh`.
///
/// The script is the single owner of the group list, so these tests read the list
/// FROM it rather than keeping a second copy. A group added to `ALL_GROUPS` is
/// therefore covered by every assertion below the moment it is added — including
/// the count tripwire, which is the one place a literal remains (deliberately: it
/// is a tripwire against silent shrinkage, not a copy of the commands).
fn script_array(name: &str) -> Vec<String> {
    let src = std::fs::read_to_string(preflight()).expect("read tools/preflight.sh");
    let needle = format!("\n{name}=(");
    let start =
        src.find(&needle).unwrap_or_else(|| panic!("`{name}=(` not found in tools/preflight.sh"))
            + needle.len();
    let rest = &src[start..];
    let end =
        rest.find(')').unwrap_or_else(|| panic!("unterminated `{name}=(` in tools/preflight.sh"));
    rest[..end].split_whitespace().map(str::to_string).collect()
}

/// Every group the script knows about, opt-in ones included.
fn all_groups() -> Vec<String> {
    let groups = script_array("ALL_GROUPS");
    assert!(!groups.is_empty(), "ALL_GROUPS parsed empty");
    groups
}

/// The groups a no-argument run deliberately SKIPS (#344): they run a test suite
/// rather than a compile, so they are named explicitly or run by CI.
fn opt_in_groups() -> Vec<String> {
    script_array("OPT_IN_GROUPS")
}

/// Does `[profile.<name>]` in Cargo.toml resolve to `debug-assertions = true`?
///
/// Resolves `inherits` transitively, because that is exactly how the guards get
/// turned off by accident: `ci-cov` inherits `ci-fast` inherits `ci-test`
/// inherits `release`, and a profile that says nothing takes its parent's answer.
/// A missing `[profile.<name>]` section means a built-in profile, and the only
/// built-in with the guards on is `dev`.
fn profile_has_guards_on(name: &str) -> bool {
    let src = std::fs::read_to_string(repo_root().join("Cargo.toml")).expect("read Cargo.toml");
    let mut current = name.to_string();
    // Bounded: a cycle in `inherits` is a Cargo error, but this test must not hang
    // on a malformed manifest either.
    for _ in 0..16 {
        let header = format!("\n[profile.{current}]\n");
        let Some(start) = src.find(&header) else {
            // No section of its own — a built-in profile.
            return current == "dev";
        };
        let rest = &src[start + header.len()..];
        let body = &rest[..rest.find("\n[").unwrap_or(rest.len())];

        let value = |key: &str| -> Option<String> {
            body.lines()
                .filter_map(|l| l.split_once('='))
                .find(|(k, _)| k.trim() == key)
                .map(|(_, v)| v.trim().trim_matches('"').to_string())
        };
        if let Some(v) = value("debug-assertions") {
            return v == "true";
        }
        match value("inherits") {
            Some(parent) => current = parent,
            // A custom profile MUST declare `inherits`, so this is unreachable via
            // a valid manifest; treat it as "not established" rather than true.
            None => return false,
        }
    }
    panic!("`inherits` chain from profile `{name}` did not terminate");
}

/// Transitively close a `--features` list over Cargo.toml's `[features]` table.
///
/// `markov = ["survival"]`, so `--features ci,markov,slow-tests` compiles every
/// `#![cfg(all(feature = "survival", feature = "slow-tests"))]` file just as
/// `ci,survival,slow-tests` does. A guard that matched the literal token would red a
/// perfectly valid merge of those two check lines — a false positive on exactly the
/// "splitting or merging feature sets stays a free refactor" property the feature
/// assertions are supposed to preserve. Read from the manifest rather than hard-coded
/// so the implication graph has one owner: add `foo = ["survival"]` to Cargo.toml and
/// this follows it without a second edit here.
fn expand_features(listed: &[String]) -> Vec<String> {
    let src = std::fs::read_to_string(repo_root().join("Cargo.toml")).expect("read Cargo.toml");
    let table = src
        .find("\n[features]\n")
        .map(|start| {
            let rest = &src[start + "\n[features]\n".len()..];
            &rest[..rest.find("\n[").unwrap_or(rest.len())]
        })
        .expect("Cargo.toml has a [features] table");

    let deps = |feature: &str| -> Vec<String> {
        table
            .lines()
            .filter_map(|l| l.split_once('='))
            .find(|(k, _)| k.trim() == feature)
            .map(|(_, v)| {
                v.trim()
                    .trim_start_matches('[')
                    .trim_end_matches(']')
                    .split(',')
                    .map(|d| d.trim().trim_matches('"').to_string())
                    .filter(|d| !d.is_empty())
                    .collect()
            })
            .unwrap_or_default()
    };

    let mut out: Vec<String> = listed.to_vec();
    // Bounded: a cycle is a Cargo error, but this test must not hang on a bad manifest.
    for _ in 0..16 {
        let grown: Vec<String> =
            out.iter().flat_map(|f| deps(f)).filter(|d| !out.contains(d)).collect();
        if grown.is_empty() {
            return out;
        }
        out.extend(grown);
    }
    panic!("feature implication graph in Cargo.toml did not terminate: {listed:?}");
}

/// Does this command compile **ferx-core's** targets, as opposed to only a member's?
///
/// The members line takes its features package-qualified (`ferx-core/ci`), and the
/// feature parse strips that prefix — so a hypothetical
/// `cargo check -p ferx-tools --tests --features ferx-core/nn,ferx-core/slow-tests`
/// would present an `nn` + `slow-tests` feature set while compiling none of ferx-core's
/// own test targets. #1450 review raised that; it is the PACKAGE dimension only.
///
/// Deliberately says nothing about `--tests`: that dimension is owned, for every command
/// in the group, by the blanket assertion in
/// `load_bearing_flags_and_feature_coverage_survive_in_the_command_list`. Checking it
/// here too would be a second gate rejecting exactly the inputs the first one rejects,
/// so neither could be mutation-tested — the hole this whole test exists to avoid.
///
/// No `-p` at all means the workspace root package, which IS ferx-core.
fn selects_ferx_core(cmd: &str) -> bool {
    let packages = selected_packages(cmd);
    packages.is_empty() || packages.contains(&"ferx-core")
}

/// The `-p` / `--package` names a cargo command selects, in order.
fn selected_packages(cmd: &str) -> Vec<&str> {
    let mut parts = cmd.split_whitespace();
    let mut packages = Vec::new();
    while let Some(p) = parts.next() {
        if p == "-p" || p == "--package" {
            if let Some(name) = parts.next() {
                packages.push(name);
            }
        }
    }
    packages
}

/// The feature lists of `cmd` that switch `ferx-cli`'s `search` feature off (#3187).
///
/// Empty unless `cmd` builds `ferx-cli` (`-p ferx-cli` or `--workspace`) with
/// `--no-default-features`, which turns the default-on `search` off along with
/// everything else. Then every feature list carrying `ferx-core/ci` that lacks
/// `ferx-cli/search` is returned. Lists are split on whitespace and quotes, so each
/// arm of a workflow's `${{ cond && 'a' || 'b' }}` is checked on its own.
///
/// The exception is a command whose ONLY package is `ferx-cli`: that is the deliberate
/// no-search build, and the caller asserts it exists separately.
fn feature_lists_dropping_search(cmd: &str) -> Vec<&str> {
    let builds_cli = cmd.contains("--workspace") || selected_packages(cmd).contains(&"ferx-cli");
    if !builds_cli || !cmd.contains("--no-default-features") || is_no_search_build(cmd) {
        return Vec::new();
    }
    cmd.split(|c: char| c.is_whitespace() || c == '\'')
        .filter(|list| list.split(',').any(|f| f == "ferx-core/ci"))
        .filter(|list| !list.split(',').any(|f| f == "ferx-cli/search"))
        .collect()
}

/// A command that builds `ferx-cli` alone with its default features off: the binary
/// without model search (#3187).
fn is_no_search_build(cmd: &str) -> bool {
    !cmd.contains("--workspace")
        && selected_packages(cmd) == ["ferx-cli"]
        && cmd.contains("--no-default-features")
        && !cmd.contains("ferx-cli/search")
}

fn ci_yml() -> String {
    let p = repo_root().join(".github").join("workflows").join("ci.yml");
    std::fs::read_to_string(&p).unwrap_or_else(|e| panic!("read {}: {e}", p.display()))
}

/// The body of one top-level job, from its `  <name>:` header to the next one.
///
/// Two-space indent is the job level in this file; `steps:` and everything under it is
/// deeper, so the next two-space `key:` is reliably the next job.
fn job_body(yml: &str, name: &str) -> String {
    let header = format!("\n  {name}:\n");
    let start = yml.find(&header).unwrap_or_else(|| panic!("job `{name}` not found in ci.yml"))
        + header.len();
    let rest = &yml[start..];
    let end = rest
        .match_indices("\n  ")
        .find(|(i, _)| {
            let line = &rest[i + 3..];
            // A job header is `<ident>:` at exactly two spaces of indent — not a list
            // item (`- `), not a comment, and not a deeper-indented mapping key.
            let Some(colon) = line.find(':') else {
                return false;
            };
            !line.starts_with('-')
                && !line.starts_with('#')
                && !line.starts_with(' ')
                && line[..colon].chars().all(|c| c.is_ascii_alphanumeric() || c == '_' || c == '-')
                && line[..colon].chars().next().is_some_and(|c| c != ' ')
        })
        .map(|(i, _)| i)
        .unwrap_or(rest.len());
    rest[..end].to_string()
}

/// Every shell command a job body runs.
///
/// Handles both `run: <cmd>` and the block form
///
/// ```yaml
/// run: |
///   cargo check --features ci
/// ```
///
/// The block form matters: it is the natural way to add a second command to a step, so a
/// scanner that only understood the inline form would wave through exactly the edit this
/// test exists to reject. Each line of a block counts as a command — a coarse split, but
/// it errs toward inspecting more text, which is the safe direction here.
fn run_commands(body: &str) -> Vec<String> {
    let mut out = Vec::new();
    let mut lines = body.lines().peekable();
    while let Some(line) = lines.next() {
        let trimmed = line.trim_start();
        let Some(rest) = trimmed.strip_prefix("run:") else {
            continue;
        };
        let indent = line.len() - trimmed.len();
        let rest = rest.trim();
        // `|`, `>`, and their chomping variants (`|-`, `>+`, …) all open a block scalar.
        let is_block = matches!(rest.chars().next(), Some('|' | '>'))
            && rest[1..].chars().all(|c| matches!(c, '-' | '+' | '0'..='9'));
        if is_block {
            while let Some(next) = lines.peek() {
                if next.trim().is_empty() {
                    lines.next();
                    continue;
                }
                let nt = next.trim_start();
                if next.len() - nt.len() <= indent {
                    break;
                }
                out.push(nt.to_string());
                lines.next();
            }
        } else if !rest.is_empty() {
            out.push(rest.to_string());
        }
    }
    out
}

/// The commands `preflight.sh <group> --list` says it would run, in order.
fn listed_commands(group: &str) -> Vec<String> {
    let out = Command::new("bash")
        .arg(preflight())
        .arg(group)
        .arg("--list")
        .current_dir(repo_root())
        .output()
        .expect("run tools/preflight.sh --list");
    assert!(
        out.status.success(),
        "`preflight.sh {group} --list` exited {:?}\nstderr:\n{}",
        out.status.code(),
        String::from_utf8_lossy(&out.stderr)
    );
    String::from_utf8_lossy(&out.stdout)
        .lines()
        .filter_map(|l| l.trim_start().strip_prefix("$ "))
        .map(|c| c.trim().to_string())
        .collect()
}

#[test]
fn the_fast_gate_jobs_delegate_to_preflight_and_never_inline_cargo() {
    let yml = ci_yml();

    for (job, group) in [
        ("check", "check"),
        ("clippy", "clippy"),
        ("fmt", "fmt"),
        ("rustdoc", "rustdoc"),
        // #1545. Runs no cargo, so (1a) is vacuous for it; (1b) and (2) are not.
        ("changelog", "changelog"),
        // #3183. Runs no compile; its cargo calls live in tools/check-licenses.sh.
        ("licenses", "licenses"),
        // #2634. Same shape as `docs`: its gate is its own test run.
        ("patterns", "patterns"),
        // NOT `debug-assertions`. It had a job of its own under #344; #1248
        // retired it, because `[profile.ci-cov]` puts the guards inside the two
        // coverage jobs that had to run anyway. Those jobs cannot delegate here —
        // they run `cargo llvm-cov`, not a preflight group — so the invariant for
        // this group is pinned by `the_debug_assertions_group_builds_a_profile_\
        // with_the_guards_on` and `the_coverage_jobs_build_the_guarded_profile`
        // below instead.
    ] {
        let body = job_body(&yml, job);
        let cmds = run_commands(&body);
        assert!(
            !cmds.is_empty(),
            "job `{job}` has no `run:` steps at all — did the job-splitting heuristic break?"
        );

        // (1a) no inline cargo — that is how the two lists diverge.
        let inline: Vec<&String> = cmds.iter().filter(|c| c.starts_with("cargo ")).collect();
        assert!(
            inline.is_empty(),
            "job `{job}` runs cargo inline instead of through tools/preflight.sh (#1157):\n  {}\n\
             Add the command to the `{group}` group in tools/preflight.sh instead, so the \
             local gate and the CI gate stay the same list.",
            inline.iter().map(|c| c.as_str()).collect::<Vec<_>>().join("\n  ")
        );

        // (1b) the job must not be able to skip itself or pass while red. Both turn the
        // gate into decoration without touching the command list, so neither is visible
        // to the assertions above. If a conditional is ever genuinely wanted here, that
        // is a deliberate edit to this test.
        //
        // Line-anchored rather than `body.contains("if:")`: a comment or a shell line
        // that merely mentions the string would false-positive, and a tripwire that
        // cries wolf gets deleted rather than fixed. A YAML key is the first token on
        // its line, optionally after a `- `.
        let masking: Vec<&str> = body
            .lines()
            .map(|l| l.trim_start().trim_start_matches("- ").trim_start())
            .filter(|l| l.starts_with("if:") || l.starts_with("continue-on-error:"))
            .collect();
        assert!(
            masking.is_empty(),
            "job `{job}` can skip itself or pass while red — a fast gate that does either \
             is not a gate (#1157):\n  {}",
            masking.join("\n  ")
        );

        // (2) it must actually call its own group.
        let want = format!("tools/preflight.sh {group}");
        assert!(
            cmds.iter().any(|c| c == &want),
            "job `{job}` never runs `{want}`; its steps are:\n  {}",
            cmds.join("\n  ")
        );
    }
}

/// The invariant that makes the script a gate rather than a log: **a failing command at
/// any position exits non-zero**.
///
/// Every `cargo`-driven position is failed in turn behind a fake `cargo` on `PATH`, so
/// this costs milliseconds and no compile. The positions come from `--list`, not from a
/// table here, so adding a sixth `cargo check` feature set is covered the moment it is
/// added — there is nothing to remember to update.
///
/// `public-api` is the one group not exercised: its command is `tools/update-public-api.sh
/// --check`, invoked by path rather than through `PATH`, and shimming it would mean
/// letting the real script hunt for a pinned toolchain. It runs through the same `run`
/// helper as every position below, which is what is under test.
#[test]
fn a_failing_gate_fails_the_script_from_every_position() {
    let root = repo_root();
    let (counter, path) = fake_cargo_on_path("failure-path");

    // Every group whose commands are `cargo` invocations, so the fake below intercepts
    // them — `env VAR=1 cargo ...` included, since `env` resolves `cargo` through `PATH`.
    // `public-api` shells out to `tools/update-public-api.sh` instead and is covered by
    // `the_failure_diagnostic_names_the_group_that_actually_failed`.
    //
    // `docs` and `release-semantics` were missing from this list while the comment above
    // already claimed every cargo-driven group, so neither had its failure PROPAGATION
    // tested — and #1470 makes the `docs` group's `cargo clippy -p docs-lint` line the
    // only thing linting that crate, which is a gate whose exit code now matters.
    for group in [
        "fmt",
        "check",
        "clippy",
        "rustdoc",
        "docs",
        "patterns",
        "debug-assertions",
        "release-semantics",
        // #3187. Its first command is a script, but the script runs `cargo tree` through
        // `PATH` under `set -e`, so the fake below fails it at the same position.
        "no-search",
    ] {
        let listed = listed_commands(group);
        assert!(!listed.is_empty(), "group `{group}` lists no commands — nothing to fail");

        for (idx, cmd) in listed.iter().enumerate() {
            let nth = idx + 1;
            let _ = std::fs::remove_file(&counter);
            let out = Command::new("bash")
                .arg(preflight())
                .arg(group)
                .current_dir(&root)
                .env("PATH", &path)
                .env("FAKE_CARGO_COUNT", &counter)
                .env("FAKE_CARGO_FAIL_AT", nth.to_string())
                .output()
                .expect("run tools/preflight.sh");

            let stdout = String::from_utf8_lossy(&out.stdout);
            let stderr = String::from_utf8_lossy(&out.stderr);
            let ctx = format!("--- stdout ---\n{stdout}--- stderr ---\n{stderr}");

            assert!(
                !out.status.success(),
                "`preflight.sh {group}` exited 0 with command {nth} of {} FAILING \
                 (`{cmd}`).\nA gate that reports green while a command failed is worse than \
                 no gate: CI runs this same script, so the job goes green too.\n{ctx}",
                listed.len()
            );
            assert!(
                !stdout.contains("preflight OK"),
                "`preflight.sh {group}` printed its success banner although command {nth} \
                 (`{cmd}`) failed.\n{ctx}"
            );
            // It must stop AT the failing command and name it, not merely exit non-zero
            // for some later reason.
            assert!(
                stderr.contains("preflight FAILED in group"),
                "`preflight.sh {group}` exited non-zero for command {nth} (`{cmd}`) but \
                 printed no failure diagnostic — it may have died for an unrelated \
                 reason.\n{ctx}"
            );
            assert!(
                stderr.contains(cmd.as_str()),
                "`preflight.sh {group}` failed, but its diagnostic does not name the \
                 command that failed (`{cmd}`) — it stopped somewhere else.\n{ctx}"
            );
        }
    }
}

/// Install the fake `cargo` in its own directory and return `(counter file, PATH)`.
///
/// Each caller gets its own directory so the invocation counter cannot be shared —
/// integration tests in one binary run on parallel threads.
fn fake_cargo_on_path(slot: &str) -> (PathBuf, String) {
    let tmp = PathBuf::from(env!("CARGO_TARGET_TMPDIR")).join(format!("preflight-{slot}"));
    std::fs::create_dir_all(&tmp).expect("create temp dir");
    write_fake_cargo(&tmp);
    let path = format!("{}:{}", tmp.display(), std::env::var("PATH").unwrap_or_default());
    (tmp.join("count"), path)
}

/// The failure diagnostic must name the group that actually failed, and its CI job.
///
/// Only a MULTI-group run can see this. `CI_JOB` is a script-global assigned at the top
/// of each `group_*` function, so a group that forgets the assignment inherits the
/// previous group's value and the diagnostic then points confidently at the wrong
/// workflow job — worse than no diagnostic, because it sends you to a green log. The
/// per-position test above runs one group per process, where a stale value is
/// unreachable by construction.
#[test]
fn the_failure_diagnostic_names_the_group_that_actually_failed() {
    let (counter, path) = fake_cargo_on_path("group-attribution");
    let _ = std::fs::remove_file(&counter);

    // `fmt` is one command, so invocation 2 is the first command of `check`: fmt has
    // already passed, and the run is inside the second group when it dies.
    let out = Command::new("bash")
        .arg(preflight())
        .arg("fmt")
        .arg("check")
        .current_dir(repo_root())
        .env("PATH", &path)
        .env("FAKE_CARGO_COUNT", &counter)
        .env("FAKE_CARGO_FAIL_AT", "2")
        .output()
        .expect("run tools/preflight.sh fmt check");

    let stderr = String::from_utf8_lossy(&out.stderr);
    assert!(!out.status.success(), "exited 0 with a failing command\n{stderr}");
    assert!(
        stderr.contains("group 'check'"),
        "the failure happened in `check` but the diagnostic does not say so:\n{stderr}"
    );
    assert!(stderr.contains("Check"), "the diagnostic does not name the `Check` CI job:\n{stderr}");
    assert!(
        !stderr.contains("Format"),
        "the diagnostic blames `Format`, the group that PASSED — a stale CI_JOB sends \
         the reader to a green log:\n{stderr}"
    );
    assert!(
        !stderr.contains("sets no CI_JOB"),
        "the `check` group set no CI_JOB at all:\n{stderr}"
    );
}

/// The gates must run on the channel CI runs, not on whatever rustup resolves.
///
/// `rust-toolchain.toml` names a channel, but it is not the last word: an inherited
/// `RUSTUP_TOOLCHAIN`, or a `rustup override` on this directory or any parent, beats it.
/// Measured in this repo, `RUSTUP_TOOLCHAIN=stable cargo fmt --version` reports
/// `rustfmt 1.9.0-stable` where a nightly override reports `1.10.0-nightly`. A developer
/// with an override would lint with a different clippy lint set — which is the local/CI
/// split this whole script exists to remove. `ci.yml` pins the channel at workflow level;
/// the script's default has to be that same value, read from `ci.yml` here so the two
/// cannot drift (#3238).
#[test]
fn the_gates_run_on_ci_s_toolchain_unless_the_caller_says_otherwise() {
    let ci_text = std::fs::read_to_string(repo_root().join(".github/workflows/ci.yml"))
        .expect("read .github/workflows/ci.yml");
    let ci: serde_json::Value =
        serde_saphyr::from_str(&ci_text).expect("ci.yml does not parse as YAML");
    let ci_toolchain = ci["env"]["RUSTUP_TOOLCHAIN"]
        .as_str()
        .expect("ci.yml sets no workflow-level RUSTUP_TOOLCHAIN");
    let (counter, path) = fake_cargo_on_path("toolchain");

    // Nothing set, and a `rustup override` may well be in force: must still be CI's.
    let _ = std::fs::remove_file(&counter);
    let out = Command::new("bash")
        .arg(preflight())
        .arg("check")
        .current_dir(repo_root())
        .env("PATH", &path)
        .env("FAKE_CARGO_COUNT", &counter)
        .env_remove("RUSTUP_TOOLCHAIN")
        .output()
        .expect("run tools/preflight.sh check");
    let stdout = String::from_utf8_lossy(&out.stdout);
    assert!(out.status.success(), "all commands passed but the script failed:\n{stdout}");
    let expected = format!("fake cargo saw RUSTUP_TOOLCHAIN={ci_toolchain}\n");
    assert!(
        stdout.contains(&expected),
        "the gates did not run on ci.yml's `{ci_toolchain}`, so a local `rustup override` \
         would silently check something CI never checks:\n{stdout}"
    );

    // A deliberate choice by the caller still wins — this is a default, not a clamp.
    let _ = std::fs::remove_file(&counter);
    let out = Command::new("bash")
        .arg(preflight())
        .arg("check")
        .current_dir(repo_root())
        .env("PATH", &path)
        .env("FAKE_CARGO_COUNT", &counter)
        .env("RUSTUP_TOOLCHAIN", "some-pinned-toolchain")
        .output()
        .expect("run tools/preflight.sh check");
    let stdout = String::from_utf8_lossy(&out.stdout);
    assert!(
        stdout.contains("RUSTUP_TOOLCHAIN=some-pinned-toolchain"),
        "the script overrode a toolchain the caller set deliberately:\n{stdout}"
    );
}

/// A `cargo` that succeeds until its `FAKE_CARGO_FAIL_AT`-th invocation.
///
/// Counting invocations rather than matching arguments keeps the harness independent of
/// what the commands actually say, so it does not become a second copy of the list.
fn write_fake_cargo(dir: &Path) {
    let path = dir.join("cargo");
    std::fs::write(
        &path,
        r#"#!/bin/sh
# Test double for `cargo` (tests/preflight_owns_the_fast_gates.rs). Not used by any build.
n=$(cat "$FAKE_CARGO_COUNT" 2>/dev/null || echo 0)
n=$((n + 1))
echo "$n" > "$FAKE_CARGO_COUNT"
echo "fake cargo invocation #$n: $*"
echo "fake cargo saw RUSTUP_TOOLCHAIN=${RUSTUP_TOOLCHAIN-<unset>}"
if [ "$n" = "$FAKE_CARGO_FAIL_AT" ]; then
  echo "error[E0063]: simulated failure on invocation $n" >&2
  exit 101
fi
exit 0
"#,
    )
    .expect("write fake cargo");

    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        std::fs::set_permissions(&path, std::fs::Permissions::from_mode(0o755))
            .expect("chmod fake cargo");
    }
}

/// The counts in `preflight_is_executable_and_lists_every_group` see a gate DELETED. They
/// do not see one NEUTERED — a command that stays in the list while quietly checking less.
/// Every mutation below is a one-token edit that leaves the count at its expected value:
///
///  * dropping `--all-targets` from clippy leaves lib and bins linted and roughly a third
///    of the repo — every `#[cfg(test)]` module, every sibling `*_tests.rs`, all of
///    `tests/` — unlinted. That gap hid 6 `approx_constant` ERRORS (#1023).
///  * dropping `--all` from `cargo fmt` formats only the root package, silently skipping
///    the workspace members under `crates/` (#1114).
///  * dropping `-Dunused` from a clippy line leaves it linting and exiting 0 over every
///    finding it prints, because only clippy's `correctness` group is deny-by-default
///    (#1470). Measured: `origin/main` at bd6785b printed an `unused import` from
///    `src/estimation/saem.rs` and then `preflight OK`.
///  * narrowing a `--features` set drops a whole cfg-gated surface out of the compile.
///    `ci,nn,slow-tests` becoming `ci` is exactly #1133 with the gate still present.
///
/// The feature check is a **union over the whole group** where one feature alone is what
/// opens a surface (`ci`, `markov`), so splitting or merging those lines stays a free
/// refactor. It is a **per-command** check where the surface is opened only by a
/// *conjunction*, because a union cannot see a conjunction being broken up: with
/// `ci,survival,slow-tests` still in the list, narrowing `ci,nn,slow-tests` to `ci,nn`
/// leaves every one of `ci`, `survival`, `slow-tests`, `markov`, `nn` present in the union
/// and the command count unchanged, so a pure-union assertion stays green (measured on
/// #1446 — the whole 10-test file passed under exactly that edit). What it silently stops
/// compiling is the three `#[cfg(feature = "slow-tests")]` bodies inside `src/nn`'s
/// `nn`-gated test module, whose own doc comment names this command as the thing that
/// catches their bit-rot. Same shape on the survival side:
/// `tests/tte_convergence.rs` and `tests/categorical_convergence.rs` are
/// `#![cfg(all(feature = "survival", feature = "slow-tests"))]`.
///
/// The two halves are disjoint on purpose: `slow-tests`, `nn` and `survival` are checked
/// ONLY by the pairings and `ci`/`markov` ONLY by the union. Asserting both ways for the
/// same feature would be two gates rejecting the same edits, which is how a hole hides —
/// delete either and the suite stays green, so neither can be mutation-tested.
///
/// Features are compared **after** transitive expansion over Cargo.toml's `[features]`
/// table (`expand_features`), so `ci,markov,slow-tests` satisfies the `survival` pairing:
/// `markov = ["survival"]`, and that set compiles the double-gated survival files exactly
/// as `ci,survival,slow-tests` does. Matching the literal token would red a valid merge of
/// those two lines — a false positive on the free-refactor property above (#1450 review).
///
/// A feature set is only half the question, and the other half is a SEPARATE dimension
/// with its own owner, because a feature says what gets compiled and a target selector
/// says whether any test code gets compiled at all:
///
///  * `--tests` / `--all-targets`, asserted as a blanket over EVERY command in the group.
///    Deleting `--tests` from the `ci,nn,slow-tests` line leaves the feature sets and the
///    command count untouched, and — measured on #1450 — compiles #1446's own
///    `error[E0425]: cannot find function `compute_bounds`` clean. The gate stayed in the
///    list and checked nothing.
///  * the package selection, asserted only where a pairing lands (`selects_ferx_core`),
///    since a member-only `-p ferx-tools` line can carry `ferx-core/nn,ferx-core/slow-tests`
///    and compile no ferx-core test target at all.
#[test]
fn load_bearing_flags_and_feature_coverage_survive_in_the_command_list() {
    let clippy = listed_commands("clippy");
    assert!(
        clippy.iter().any(|c| c.contains("--all-targets")),
        "no clippy command passes `--all-targets`. Without it every `#[cfg(test)]` module, \
         every sibling `*_tests.rs` and all of `tests/` go unlinted — the gap that hid 6 \
         `approx_constant` errors in #1023.\n  {}",
        clippy.join("\n  ")
    );

    // `cargo clippy` EXITS 0 on warn-level findings. Only clippy's `correctness` group is
    // deny-by-default, which is why #1023's 6 `approx_constant` findings were caught — they
    // were errors. Everything else is printed and waved through, rustc's own lints
    // included, so `-Dunused` is the entire difference between this group gating the
    // leftovers a refactor drops and merely listing them. Measured on `origin/main` at
    // bd6785b: the group printed `warning: unused import: `individual_nll_into``
    // (src/estimation/saem.rs:18, orphaned by #1452) and then `preflight OK`, exit 0. The
    // local gate and the CI job agreed across the six commits that followed — on green,
    // over a dead import (#1470).
    //
    // Same neutered-gate shape as the `RUSTDOCFLAGS=-Dwarnings` block above, and the same
    // reason it is asserted rather than assumed: delete the flag and the command stays in
    // the list, still lints, still costs the same, and still passes. The count tripwire in
    // `preflight_is_executable_and_lists_every_group` owns "a clippy command was deleted";
    // this owns "a clippy command that is listed actually fails on what it finds".
    //
    // Deliberately NOT `-Dwarnings`: measured at the same commit, the ferx-core command
    // alone PRINTS 819 warn-level clippy findings — 272 `field_reassign_with_default`, 74
    // `too_many_arguments`, 67 `type_complexity`, … — and CI installs the current stable
    // every run, whose lint set grows with each release, so denying the whole moving
    // surface would redden PRs on lints that did not exist when they were opened. (Count
    // printed diagnostics, not cargo's per-unit counters: those read 356 for `lib` and
    // 579 for `lib test`, and 354 of the second is the first counted again, so adding them
    // overstates the total by a third.)
    //
    // `unused` is smaller on that count and SLOWER, not still. Measured with
    // `rustc -W help`: the group holds 23 lints on `stable` and on `nightly-2026-05-29`,
    // and 25 on the `nightly` of 2026-08-29 (`repeated_reprs`,
    // `unreachable_cfg_select_predicates` joined inside three months of one channel). The
    // argument for it over `-Dwarnings` is blast radius and recovery — a couple of lints a
    // quarter, each stating that one item is unused, where the fix is deleting the item —
    // not stasis. It is also strictly more than the warn-level unused lints: denying a
    // GROUP promotes its allow-by-default members (`unused_extern_crates`,
    // `unused_macro_rules`) to deny as well.
    //
    // A blanket over EVERY group, not one loop for `clippy` and one for `docs`. Those two
    // rejected exactly the same inputs a single loop does — the two-gates-covering-for-
    // each-other shape AGENTS.md calls a test hole, since deleting either left the suite
    // green — and being group-scoped they left a `cargo clippy` landing in `check`, `fmt`
    // or `public-api` asserting nothing (`rustdoc` and `docs` have their own blanket loops,
    // `debug-assertions` and `release-semantics` demand `cargo test `). Measured: a clippy
    // command planted in a group with no blanket passed every assertion in this file.
    for group in all_groups() {
        for cmd in listed_commands(&group) {
            if !cmd.contains("cargo clippy") {
                continue;
            }
            assert!(
                cmd.contains("-- -Dunused"),
                "a `cargo clippy` command in group `{group}` does not deny the `unused` \
                 lint group, so clippy exits 0 on every `unused import` / `dead_code` / \
                 `unused_variables` finding it prints and the job goes green over them \
                 (#1470):\n  {cmd}"
            );
        }
    }

    // The ban on the system math library (#1688, `clippy.toml`): every line that lints library
    // code alone denies both lists, and between them they cover all four libraries.
    let lib_lines: Vec<String> = listed_commands("clippy")
        .into_iter()
        .filter(|c| c.split_whitespace().any(|a| a == "--lib"))
        .collect();
    for cmd in &lib_lines {
        for lint in ["-Dclippy::disallowed_methods", "-Dclippy::disallowed_types"] {
            assert!(
                cmd.contains(lint),
                "a `--lib` clippy command lacks `{lint}` (#1688):\n  {cmd}"
            );
        }
    }
    for package in ["ferx-model", "ferx-core", "ferx-tools", "ferx-search"] {
        assert!(
            lib_lines.iter().any(|c| selected_packages(c).contains(&package)),
            "no `--lib` clippy command bans system math in `{package}` (#1688)"
        );
    }

    // `docs-lint` is linted ONLY by the `cargo clippy -p docs-lint` line in `group_docs` —
    // the `clippy` group is scoped to `ferx-core` and its two members. The blanket above
    // gates every clippy line that IS listed; this one gates that `docs` still lists one.
    // The count tripwire in `preflight_is_executable_and_lists_every_group` sees the
    // command deleted (2 → 1) but not the command REPLACED: a `docs` group of two
    // `cargo test -p docs-lint` lines counts 2, leaves the crate unlinted, and makes the
    // blanket vacuous for `docs`. Measured — that mutation leaves all eight group counts at
    // their expected values, and this assertion is the only one in the file that fires.
    let docs_lint: Vec<String> =
        listed_commands("docs").into_iter().filter(|c| c.contains("cargo clippy")).collect();
    assert!(
        !docs_lint.is_empty(),
        "the `docs` group runs no `cargo clippy`, so `crates/docs-lint` is linted by \
         nothing — the `clippy` group's package list does not include it (#1163).\n  {}",
        listed_commands("docs").join("\n  ")
    );

    // Same hole for `crates/patterns-lint` (#2634), and the same reason it needs its own
    // assertion: the count tripwire cannot see a clippy line replaced by a second
    // `cargo test`. And the `patterns` group must keep RUNNING the corpus check — a
    // group of two clippy lines counts 2 too, and gates nothing about test code.
    let patterns = listed_commands("patterns");
    for (needle, why) in [
        (
            "cargo clippy -p patterns-lint",
            "lints `crates/patterns-lint` — the `clippy` group's package list does not",
        ),
        (
            "cargo test -p patterns-lint",
            "runs the corpus check in `crates/patterns-lint/tests/patterns_corpus.rs`, which IS the gate",
        ),
    ] {
        assert!(
            patterns.iter().any(|c| c.starts_with(needle)),
            "the `patterns` group no longer runs `{needle}…`; nothing else {why}.\n  {}",
            patterns.join("\n  ")
        );
    }

    // `-Dunused` only proves "used" for the feature set it was compiled under, and that
    // proof does not carry down to a subset: an item read only from a
    // `#[cfg(feature = "survival")]` body is used under `ci,markov,nn` (`markov` implies
    // `survival`) and dead in the default build ferx-r ships. #2075 — four parser items
    // from #1924 warned in every default build while this group passed. So some ferx-core
    // clippy line has to lint a feature set WITHOUT `survival`, transitively. Deleting the
    // `--features ci` line leaves the count tripwire at 2 if the line is replaced rather
    // than removed; this is what fires.
    //
    // And it has to lint the LIB ALONE, the target ferx-r compiles. Under `--all-targets`
    // (or `--tests`) a `#[cfg(test)]` reader counts as a use, so a production helper only
    // a test calls still warns in ferx-r's build while the line passes.
    let survival_free = clippy.iter().any(|cmd| {
        if !selects_ferx_core(cmd) {
            return false;
        }
        let args: Vec<&str> = cmd.split_whitespace().collect();
        if !args.contains(&"--lib") || args.contains(&"--all-targets") || args.contains(&"--tests")
        {
            return false;
        }
        let mut set = Vec::new();
        let mut parts = cmd.split_whitespace();
        while let Some(p) = parts.next() {
            if p == "--features" {
                if let Some(list) = parts.next() {
                    set.extend(list.split(',').map(|f| f.to_string()));
                }
            }
        }
        !expand_features(&set).iter().any(|f| f == "survival")
    });
    assert!(
        survival_free,
        "no ferx-core clippy command lints the lib alone (`--lib`, no `--all-targets` / \
         `--tests`) on a feature set without `survival`, so an item whose only reader is \
         survival-gated or test-only is dead in the default build and no gate denies it \
         (#2075).\n  {}",
        clippy.join("\n  ")
    );

    let fmt = listed_commands("fmt");
    assert!(
        fmt.iter().any(|c| c.contains(" --all")),
        "no fmt command passes `--all`; the workspace members would go unformatted \
         (#1114).\n  {}",
        fmt.join("\n  ")
    );

    // `cargo doc` exits 0 on link warnings. `-Dwarnings` is the ENTIRE gate: drop it and
    // both commands stay in the list, still build docs, still take ~8s — and pass over a
    // tree with 146 broken links. That is the neutered-gate shape this test exists for.
    let docs = listed_commands("rustdoc");
    for cmd in &docs {
        assert!(
            cmd.contains("RUSTDOCFLAGS=-Dwarnings"),
            "a docs command does not deny warnings, so rustdoc exits 0 and the gate \
             passes on any number of broken links:\n  {cmd}"
        );
        // Set via `env` in the argument vector rather than a `VAR=x run ...` prefix.
        // A prefix reaches rustdoc too, but `run` echoes `$*` and a prefix is not in it,
        // so `--list` would advertise a bare `cargo doc` that does NOT fail on warnings.
        assert!(
            cmd.starts_with("env "),
            "the docs command sets RUSTDOCFLAGS outside its argument vector, so \
             `--list` prints a command that behaves differently when pasted:\n  {cmd}"
        );
    }
    // Per member AND per group: the members ride on one line each in `check`, `clippy`
    // and `rustdoc`, so dropping one `-p` leaves every command count unchanged while that
    // crate is gated by nothing (#1114, #3185).
    for group in ["check", "clippy", "rustdoc"] {
        let cmds = listed_commands(group);
        for member in ["ferx-tools", "ferx-search", "ferx-cli"] {
            assert!(
                cmds.iter().any(|c| c.contains(&format!("-p {member} "))),
                "no `{group}` command selects `{member}`: a root-package command covers only \
                 `ferx-core`, so that member is gated by nothing.\n  {}",
                cmds.join("\n  ")
            );
        }
    }

    // The `debug-assertions` group is a gate only while the profile it names
    // actually has the guards on. Before #1248 that was expressed as a BAN on
    // `--profile`, because the dev default was the only place `debug_assert!` was
    // live and every named profile in the repo inherited `release`. #1248 added
    // `[profile.ci-cov]` — `ci-fast` plus `debug-assertions`/`overflow-checks` —
    // and pointed both this group and the two coverage jobs at it, so the ban
    // would now reject the correct command. The property is the same one either
    // way, so assert it directly against Cargo.toml instead of by proxy: whatever
    // profile the command selects must be one whose guards are on.
    let dbg = listed_commands("debug-assertions");
    assert!(!dbg.is_empty(), "the `debug-assertions` group lists no commands");
    for cmd in &dbg {
        assert!(
            cmd.contains("cargo test "),
            "`{cmd}` is in the `debug-assertions` group but does not RUN anything. \
             A `cargo check`/`clippy` line compiles the assertions and never \
             evaluates them, which is the blind spot, not the fix (#344)."
        );

        // `--release` names a profile whose `debug-assertions` is off by
        // definition, and no `--profile` at all means the dev default, which is
        // fine but is NOT what CI measures under any more.
        assert!(
            !cmd.contains("--release"),
            "`{cmd}` builds `release`, where `debug-assertions = false`, so every \
             guard this group exists to execute compiles to nothing while the run \
             stays green (#344)."
        );
        let profile =
            cmd.split_whitespace().skip_while(|w| *w != "--profile").nth(1).unwrap_or_else(|| {
                panic!(
                    "`{cmd}` selects no `--profile`, so it builds `dev`. That was the \
                     #344 gate, but since #1248 the guards are measured under \
                     `ci-cov` — the profile the coverage jobs use. Build the same \
                     thing CI does, so a local green means what CI means."
                )
            });
        assert!(
            profile_has_guards_on(profile),
            "`{cmd}` builds `--profile {profile}`, but `[profile.{profile}]` in \
             Cargo.toml does not resolve to `debug-assertions = true`. Every profile \
             in this repo inherits `release` unless it says otherwise, so this group \
             would run 4000-odd tests, take minutes, and compile every \
             `debug_assert!` in the crate back down to nothing (#344, #1248)."
        );

        // The POSITIVE half, and the one the profile check above cannot supply.
        // Reading Cargo.toml rules out the ways of turning the guards off that are
        // visible in the manifest. One is not: a
        // `CARGO_PROFILE_CI_COV_DEBUG_ASSERTIONS=false` in the environment would
        // leave this group's two commands intact, run all 4366 tests, and keep
        // every assertion in this file green while the group verified nothing —
        // an invariant held by absence is exactly what #344 was filed about.
        // `debug_assertion_canary` (`src/lib_tests.rs`) closes that, but only when
        // armed, so the arming has to be pinned as tightly as the profile is.
        //
        // `starts_with`, not `contains`: it must be the argv-leading `env` form, so
        // `run` echoes it and `--list` tells the truth about what will run.
        assert!(
            cmd.starts_with("env FERX_REQUIRE_DEBUG_ASSERTIONS=1 cargo "),
            "`{cmd}` does not arm the debug-assertions canary. Prefix it with \
             `env FERX_REQUIRE_DEBUG_ASSERTIONS=1` (in the argument vector, so \
             `--list` shows it): without that, `debug_assertion_canary` in \
             src/lib_tests.rs passes vacuously and nothing in this group ever verifies \
             that `debug_assert!` is actually live (#344)."
        );
    }

    // Same non-nesting trap as `check`: `--features ci` compiles neither
    // `src/survival`, `src/markov`, `src/categorical` nor `src/nn`, and all four
    // carry `debug_assert!`s.
    assert!(
        dbg.iter().any(|c| c.contains("ci,markov,nn")),
        "no `debug-assertions` command builds `ci,markov,nn`, so every guard in the \
         feature-gated endpoint and NN code is as dead here as in the release-profile \
         jobs:\n  {}",
        dbg.join("\n  ")
    );

    // The mirror lane (#1293). `release-semantics` is worth having ONLY while it is
    // the other mode: guards compiled out, release overflow semantics, the way a
    // user's build behaves. If it ever drifted onto a guarded profile it would
    // become a second copy of the coverage jobs and the release-only arms of
    // `continuous_value()` / `max_scaled_deviation()` would go unchecked on PRs
    // again — green throughout, which is why this is asserted rather than assumed.
    let rel = listed_commands("release-semantics");
    assert!(!rel.is_empty(), "the `release-semantics` group lists no commands");
    for cmd in &rel {
        assert!(
            cmd.contains("cargo test "),
            "`{cmd}` is in the `release-semantics` group but does not RUN anything."
        );
        let profile =
            cmd.split_whitespace().skip_while(|w| *w != "--profile").nth(1).unwrap_or_else(|| {
                panic!(
                    "`{cmd}` selects no `--profile`, so it builds `dev` — which has \
                     the guards ON and no optimisation, i.e. neither of the two things \
                     this lane exists to provide (#1293)."
                )
            });
        assert!(
            !profile_has_guards_on(profile),
            "`{cmd}` builds `--profile {profile}`, which resolves to \
             `debug-assertions = true` in Cargo.toml. This lane exists to be the \
             guards-OFF half of the pair; on a guarded profile it duplicates the \
             coverage jobs and nothing on the PR exercises release semantics (#1293)."
        );

        // The runtime half, same argument as the canary arming above: reading
        // Cargo.toml cannot see a `CARGO_PROFILE_CI_FAST_DEBUG_ASSERTIONS=true` in
        // the environment.
        assert!(
            cmd.starts_with("env FERX_REQUIRE_NO_DEBUG_ASSERTIONS=1 cargo "),
            "`{cmd}` does not arm the inverse canary. Prefix it with \
             `env FERX_REQUIRE_NO_DEBUG_ASSERTIONS=1` (in the argument vector, so \
             `--list` shows it): without it `debug_assertion_canary` in \
             src/lib_tests.rs cannot tell this lane from a guarded one (#1293)."
        );
    }

    // The `--features` value of each command in the check group, kept PER COMMAND so a
    // conjunction can be asserted. A command with no `--features` contributes an empty set
    // rather than being dropped, so the two views below stay derived from one parse.
    let check = listed_commands("check");
    let per_command: Vec<Vec<String>> = check
        .iter()
        .map(|cmd| {
            let mut set = Vec::new();
            let mut parts = cmd.split_whitespace();
            while let Some(p) = parts.next() {
                if p == "--features" {
                    if let Some(list) = parts.next() {
                        for f in list.split(',') {
                            // Members take their features package-qualified (`ferx-core/ci`).
                            set.push(f.rsplit('/').next().unwrap_or(f).to_string());
                        }
                    }
                }
            }
            // `markov` implies `survival`; see `expand_features`.
            expand_features(&set)
        })
        .collect();
    let features: Vec<&String> = per_command.iter().flatten().collect();

    // A feature set says WHAT gets compiled; `--tests` says WHETHER the test targets get
    // compiled at all. Independent dimensions, so this is its own assertion rather than a
    // clause bolted onto the feature checks below — and it is a blanket over ALL five
    // commands, because every one of them exists to compile-gate test code. Without it the
    // feature assertions gate nothing: `cargo check --features ci,nn,slow-tests` with
    // `--tests` deleted keeps every feature token, keeps the command count at 5, and
    // compiles #1446's `error[E0425]` clean (measured on PR #1450's review).
    for cmd in &check {
        assert!(
            cmd.contains("--tests") || cmd.contains("--all-targets"),
            "a `check` command selects no test targets, so it compiles the library only — \
             every `#[cfg(test)]` module, every sibling `*_tests.rs` and all of `tests/` \
             go uncompiled and the feature set on it gates nothing:\n  {cmd}"
        );
    }

    // Features whose surface a single flag opens: a union over the group is the right
    // question, and the only one, for these.
    for want in ["ci", "markov"] {
        assert!(
            features.iter().any(|f| *f == want),
            "the `check` group compiles nothing under `{want}`, so every source and test \
             file behind that cfg is unchecked on this PR. #1133 is what that looks like: \
             one struct literal in an `nn`-gated file turned three CI jobs red after a \
             local run of 4634 tests reported clean.\nfeature sets seen: {features:?}\n  {}",
            check.join("\n  ")
        );
    }

    // Features whose surface is opened only by a CONJUNCTION. Asserted on a single
    // command, because the union above is blind to the pair being split across two
    // commands that each carry one half — see this test's doc comment.
    for (a, b, what) in [
        (
            "nn",
            "slow-tests",
            "the three `#[cfg(feature = \"slow-tests\")]` bodies in `src/nn`'s test module \
             (`l2_shrinks_weights_and_modulator_variation` and its two helpers), which are \
             `#[cfg]`ed out rather than `#[ignore]`d so they do not read as missed patch \
             lines (#293)",
        ),
        (
            "survival",
            "slow-tests",
            "`tests/tte_convergence.rs` and `tests/categorical_convergence.rs`, both \
             `#![cfg(all(feature = \"survival\", feature = \"slow-tests\"))]`",
        ),
    ] {
        assert!(
            check.iter().zip(&per_command).any(|(cmd, set)| {
                set.iter().any(|f| f == a) && set.iter().any(|f| f == b) && selects_ferx_core(cmd)
            }),
            "no single `check` command enables `{a}` AND `{b}` together on ferx-core's own \
             test targets, so {what} compile in no per-PR job at all. Both features \
             appearing somewhere in the group is not enough — that is the state #1446 \
             measured, where narrowing one line to `ci,{a}` left this whole file green. \
             Nor is a member-only `-p ferx-tools` line carrying them as `ferx-core/{a}`: \
             it selects no ferx-core test target.\nper-command feature sets: \
             {per_command:?}\n  {}",
            check.join("\n  ")
        );
    }
}

#[test]
fn preflight_is_executable_and_lists_every_group() {
    let script = preflight();
    assert!(script.is_file(), "tools/preflight.sh is missing");

    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        let mode = std::fs::metadata(&script).unwrap().permissions().mode();
        assert!(
            mode & 0o111 != 0,
            "tools/preflight.sh is not executable (mode {mode:o}); CI runs it directly"
        );
    }

    // Every group by name, not a bare `--list`: since #344 a no-argument run is
    // `ALL_GROUPS` minus `OPT_IN_GROUPS`, so a bare `--list` would walk past the
    // opt-in group and it would get no count tripwire at all — exactly the
    // silent-shrinkage hole this test exists to close. The names come from the
    // script's own array, so there is still no second copy of the group list.
    let out = Command::new("bash")
        .arg(&script)
        .arg("--list")
        .args(all_groups())
        .current_dir(repo_root())
        .output()
        .expect("run tools/preflight.sh --list");
    assert!(
        out.status.success(),
        "tools/preflight.sh --list exited {:?}\nstderr:\n{}",
        out.status.code(),
        String::from_utf8_lossy(&out.stderr)
    );
    let stdout = String::from_utf8_lossy(&out.stdout);

    // Per group: the banner is NOT evidence the group ran. The driver loop prints it
    // before dispatching, so a group whose dispatch was gutted still shows a header and
    // exits 0 — CI would run `preflight.sh clippy`, lint nothing, and pass. That mutation
    // survived the first draft of this test. So count the commands each group emits.
    //
    // The counts are a tripwire against silent SHRINKAGE, not a second copy of the
    // command list — deleting a `cargo check` feature set has to be a deliberate edit
    // here too, and lowering a number is a reviewable line in the diff. Whether those
    // commands are actually *enforced* is
    // `a_failing_gate_fails_the_script_from_every_position`; `--list` executes nothing and
    // can never show it.
    let expected: [(&str, usize); 12] = [
        ("changelog", 1), // tools/changelog.sh check (#1545)
        ("licenses", 1),  // tools/check-licenses.sh (#3183)
        ("fmt", 1),       // cargo fmt --all -- --check
        // ci · ci,survival,slow-tests · ci,markov · ci,nn,slow-tests · members · ferx-cli
        // without search (#3187)
        ("check", 6),
        // ferx-core ci,markov,nn · ferx-core ci --lib (#2075) · ci,markov,nn --lib (#3041) · members · ferx-cli without
        // search (#3187)
        ("clippy", 6),
        ("rustdoc", 2),    // ferx-core rustdoc · members
        ("docs", 2),       // cargo test -p docs-lint · cargo clippy -p docs-lint
        ("patterns", 2),   // cargo test -p patterns-lint · cargo clippy -p patterns-lint (#2634)
        ("public-api", 1), // tools/update-public-api.sh --check
        // #344: `--features ci` · `--features ci,markov,nn`. The second line is
        // not padding — `ci` compiles neither `src/survival`, `src/markov`,
        // `src/categorical` nor `src/nn`, and all four carry `debug_assert!`s, so
        // dropping it would leave those guards exactly as dead as they are in
        // every release-profile job.
        ("debug-assertions", 2),
        // #1293: one line, `--lib` on the default features. Deliberately not a matrix
        // like its guards-on twin above: the endpoints job runs `ci,markov,nn`.
        ("release-semantics", 1),
        // #3187: tools/no-search-tree.sh · cargo test -p ferx-cli without search.
        ("no-search", 2),
    ];

    // Every group `--list` actually walks must have an entry above. The loop below
    // iterates `expected`, not the groups, so without this a fifth group added to
    // `ALL_GROUPS` would get no count tripwire at all — it would simply never be
    // looked at, which is the silent-shrinkage failure one level up.
    let walked: Vec<&str> = stdout
        .lines()
        .filter_map(|l| l.trim().strip_prefix("══ "))
        .filter_map(|l| l.split_whitespace().next())
        .collect();
    for g in &walked {
        assert!(
            expected.iter().any(|(e, _)| e == g),
            "group `{g}` runs but has no expected command count in this test — add one, \
             or it is gated by nothing.\ngroups walked: {walked:?}"
        );
    }
    assert_eq!(
        walked.len(),
        expected.len(),
        "`--list` walked {walked:?} but this test expects {} group(s)",
        expected.len()
    );

    for (group, want) in expected {
        let banner = format!("══ {group} ");
        let start = stdout
            .find(&banner)
            .unwrap_or_else(|| panic!("`--list` never reached group `{group}`:\n{stdout}"));
        // Up to the next banner, or to the end.
        let rest = &stdout[start + banner.len()..];
        let end = rest.find("══ ").unwrap_or(rest.len());
        let got = rest[..end].lines().filter(|l| l.trim_start().starts_with("$ ")).count();
        assert_eq!(
            got, want,
            "group `{group}` lists {got} command(s), expected {want}. If you added or \
             removed a gate deliberately, update the count here; if you did not, the \
             group's dispatch or one of its `run` lines is silently doing nothing.\n{stdout}"
        );
    }
    assert!(stdout.contains("nothing was executed"), "`--list` should execute nothing:\n{stdout}");
}

/// A no-argument run is **every group except the declared opt-in ones** — and an
/// opt-in group is only legitimate because CI runs it.
///
/// Both halves matter and they fail in opposite directions. Drop a group from the
/// default set without declaring it opt-in and a developer who types no arguments
/// silently under-checks; declare one opt-in without a CI job that names it and
/// the gate runs *nowhere*, which is strictly worse than the blind spot #344 was
/// filed about — there the guards were at least compiled out honestly.
#[test]
fn the_default_run_is_every_group_that_is_not_opt_in_and_ci_runs_the_rest() {
    let all = all_groups();
    let opt_in = opt_in_groups();

    for g in &opt_in {
        assert!(
            all.contains(g),
            "`{g}` is in OPT_IN_GROUPS but not in ALL_GROUPS, so naming it is an \
             argument error and nothing can ever run it"
        );
    }

    let out = Command::new("bash")
        .arg(preflight())
        .arg("--list")
        .current_dir(repo_root())
        .output()
        .expect("run tools/preflight.sh --list");
    assert!(out.status.success(), "`--list` exited {:?}", out.status.code());
    let walked: Vec<String> = String::from_utf8_lossy(&out.stdout)
        .lines()
        .filter_map(|l| l.trim().strip_prefix("══ "))
        .filter_map(|l| l.split_whitespace().next())
        .map(str::to_string)
        .collect();

    let want: Vec<String> = all.iter().filter(|g| !opt_in.contains(g)).cloned().collect();
    assert_eq!(
        walked, want,
        "a no-argument run walks {walked:?} but ALL_GROUPS minus OPT_IN_GROUPS is \
         {want:?}. Either a gate silently left the default run, or a group was added \
         to ALL_GROUPS and to neither list's intent."
    );

    // The other half: each opt-in group is invoked by name in ci.yml — read from the
    // file's parsed `run:` steps, NOT from its raw text. A YAML *comment* that merely
    // mentions `tools/preflight.sh <group>` would satisfy a `contains` check while
    // nothing executed the group, and this workflow is full of comments that name
    // exactly these commands, so that check would have been self-satisfying. Applied
    // to the whole document rather than one job body on purpose: moving the group
    // between jobs is fine, running it nowhere is not.
    //
    // ONE documented exception, `debug-assertions` (#1248). Its property — the
    // `debug_assert!` guards are live where CI measures — moved out of a
    // delegating job and into `[profile.ci-cov]`, which the two coverage jobs
    // build under. Those jobs run `cargo llvm-cov`, so they cannot call a
    // preflight group without running the suite a third time, which is the cost
    // retiring the job was about. The exception is not a hole: it is discharged
    // by `the_coverage_jobs_build_the_guarded_profile`, and this list is checked
    // against that test's existence so the two cannot drift apart.
    const PINNED_BY_PROFILE: &[&str] = &["debug-assertions"];

    let yml = ci_yml();
    let executed = run_commands(&yml);
    for g in &opt_in {
        if PINNED_BY_PROFILE.contains(&g.as_str()) {
            let src = std::fs::read_to_string(
                repo_root().join("tests").join("preflight_owns_the_fast_gates.rs"),
            )
            .expect("read this test file");
            assert!(
                src.contains("fn the_coverage_jobs_build_the_guarded_profile("),
                "group `{g}` is exempted from the delegation rule on the grounds that \
                 `the_coverage_jobs_build_the_guarded_profile` pins it instead — and \
                 that test no longer exists. Either restore it or drop `{g}` from \
                 PINNED_BY_PROFILE, but do not leave the gate resting on a comment."
            );
            continue;
        }
        let want = format!("tools/preflight.sh {g}");
        assert!(
            executed.iter().any(|c| c == &want),
            "group `{g}` is opt-in locally and no job in ci.yml RUNS `{want}`, so it \
             is a gate that nothing executes. Naming it in a comment does not count — \
             this reads the `run:` steps.\nrun steps found:\n  {}",
            executed.join("\n  ")
        );
    }
}

/// #1248: the guards run where the coverage is measured.
///
/// This is the successor to #344's `Tests (debug-assertions)` job, and it pins
/// both halves of why that job could go. Every `cargo llvm-cov` invocation whose
/// report feeds the per-PR **patch** gate must build a profile whose
/// `debug-assertions` is on, so that (a) the ~180 guards are executed at all, and
/// (b) their condition lines stop being regions that can never run — permanently
/// missed patch lines against a 90% gate, which is #1248 itself.
///
/// The nightly `coverage` job is deliberately out of scope: it uploads the `slow`
/// flag, which `codecov.yml` excludes from the patch status, and it stays on
/// `ci-test` so its 5-60 min Tier-3 fits keep the ThinLTO speedup (#969).
#[test]
fn the_coverage_jobs_build_the_guarded_profile() {
    let yml = ci_yml();

    for job in ["coverage-pr", "endpoints"] {
        let body = job_body(&yml, job);
        let cov: Vec<String> = run_commands(&body)
            .into_iter()
            // Both jobs are sharded (#2167): `ci-test-shard.py run` gets the build
            // arguments after its `--` and passes them to every `cargo llvm-cov`.
            .filter(|c| c.contains("cargo llvm-cov") || c.contains("ci-test-shard.py run "))
            .collect();
        assert!(
            !cov.is_empty(),
            "job `{job}` runs no `cargo llvm-cov` — it is supposed to be a coverage \
             job. Did the job key change?"
        );

        for cmd in &cov {
            let profile = cmd
                .split_whitespace()
                .skip_while(|w| *w != "--profile")
                .nth(1)
                .unwrap_or_else(|| panic!("job `{job}`: `{cmd}` names no `--profile` at all"));
            assert!(
                profile_has_guards_on(profile),
                "job `{job}` measures coverage under `--profile {profile}`, which does \
                 not resolve to `debug-assertions = true` in Cargo.toml. Every \
                 `debug_assert!` in the crate then compiles to nothing, so its \
                 invariant goes unchecked (#344) AND its condition lines become \
                 regions that can never execute — guaranteed-missed patch lines \
                 against the 90% Codecov gate that no test can ever cover (#1248)."
            );
        }

        // The canary, for the same reason the preflight group arms it: reading
        // Cargo.toml cannot see a `CARGO_PROFILE_CI_COV_DEBUG_ASSERTIONS=false` in
        // the environment, and without the canary that would leave every test green
        // while the guards were dead — #344's failure shape exactly.
        //
        // Comment lines are stripped first, and that is load-bearing rather than
        // tidy: both jobs carry a comment block explaining this very variable, so a
        // plain `body.contains(...)` is satisfied by the prose and passes with the
        // `env:` key deleted. Verified by deleting it — the check was green. This
        // file already warns about the same trap one test up; it caught me anyway.
        let arms_canary = body
            .lines()
            .map(str::trim)
            .filter(|l| !l.starts_with('#'))
            .any(|l| l.starts_with("FERX_REQUIRE_DEBUG_ASSERTIONS:"));
        assert!(
            arms_canary,
            "job `{job}` builds a guarded profile but never arms \
             `debug_assertion_canary` (`src/lib_tests.rs`), so nothing in the run \
             verifies that `debug_assert!` is actually live. Set \
             `FERX_REQUIRE_DEBUG_ASSERTIONS: \"1\"` on the coverage step."
        );
    }
}

/// `--help` is the only place a developer learns which groups exist, so it must not be
/// able to fall behind the group list — and it must work from any directory, since the
/// natural way to reach it is an absolute path out of a stale shell.
#[test]
fn preflight_help_lists_every_group_and_works_from_any_cwd() {
    // Deliberately NOT `current_dir(repo_root())`: an earlier version read its usage text
    // out of its own source with `sed -n '3,8p' "${BASH_SOURCE[0]}"` *after* `cd`-ing to
    // the repo root, so a relative invocation from elsewhere resolved the path against
    // the wrong directory and printed nothing.
    let out = Command::new("bash")
        .arg(preflight())
        .arg("--help")
        .current_dir(std::env::temp_dir())
        .output()
        .expect("run tools/preflight.sh --help");
    assert!(
        out.status.success(),
        "`--help` exited {:?}\nstderr:\n{}",
        out.status.code(),
        String::from_utf8_lossy(&out.stderr)
    );
    let stdout = String::from_utf8_lossy(&out.stdout);

    for want in
        ["Run the fast CI gates locally", "tools/preflight.sh check", "tools/preflight.sh --list"]
    {
        assert!(stdout.contains(want), "`--help` is missing {want:?}:\n{stdout}");
    }

    // Every group the script will actually dispatch has to be documented. Read from
    // the script's own `ALL_GROUPS` rather than from a literal here, so a new group
    // cannot be added without `--help` growing it too — and `ALL_GROUPS` rather than
    // the `--list` banners of a no-argument run, because since #344 that run walks
    // only the default set and an opt-in group is precisely the one a developer
    // will never discover any other way (#344).
    let groups = all_groups();
    for g in &groups {
        assert!(
            stdout.contains(g.as_str()),
            "`--help` never mentions the `{g}` group, so a developer reading it would not \
             know to run it:\n{stdout}"
        );
    }
}

/// #3187: `ferx-cli`'s `search` feature is default-on, and every command that covers the
/// CLI passes `--no-default-features`, which turns it off. Each of those commands must
/// name `ferx-cli/search` again, or the eight search subcommands and their tests drop out
/// of it with the job still green. Checked over every preflight group and over the two
/// workflows that build the workspace themselves (coverage shards, slow tests).
///
/// The deliberate no-search build (`-p ferx-cli` alone) is the exception, and it has to
/// exist where #3187 put it: compiled in `check`, linted in `clippy`, tested in
/// `no-search` beside the dependency-graph assertion.
#[test]
fn ferx_cli_search_is_named_wherever_default_features_are_off() {
    for group in all_groups() {
        for cmd in listed_commands(&group) {
            let dropped = feature_lists_dropping_search(&cmd);
            assert!(
                dropped.is_empty(),
                "a `{group}` command builds `ferx-cli` with `--no-default-features` and the \
                 feature list(s) {dropped:?} do not name `ferx-cli/search`, so the search \
                 subcommands and their tests are not built by it (#3187):\n  {cmd}"
            );
        }
    }

    for file in ["ci.yml", "slow-tests.yml"] {
        let path = repo_root().join(".github").join("workflows").join(file);
        let yml = std::fs::read_to_string(&path).expect("read workflow");
        // A shell command continued with `\` is one command.
        let joined = yml.replace("\\\n", " ");
        let builds_cli: Vec<&str> = joined
            .lines()
            .filter(|l| !l.trim_start().starts_with('#'))
            .filter(|l| l.contains("--no-default-features") && l.contains("--workspace"))
            .collect();
        assert!(
            !builds_cli.is_empty(),
            "no `--workspace --no-default-features` command found in {file}; this \
             assertion would be vacuous — did the command's shape change?"
        );
        for cmd in builds_cli {
            let dropped = feature_lists_dropping_search(cmd);
            assert!(
                dropped.is_empty(),
                "{file} builds the workspace with `--no-default-features` and the feature \
                 list(s) {dropped:?} do not name `ferx-cli/search` (#3187):\n  {}",
                cmd.trim()
            );
        }
    }

    for (group, verb) in
        [("check", "cargo check "), ("clippy", "cargo clippy "), ("no-search", "cargo test ")]
    {
        let cmds = listed_commands(group);
        assert!(
            cmds.iter().any(|c| c.starts_with(verb) && is_no_search_build(c)),
            "no `{group}` command is `{verb}-p ferx-cli` without `search`, so the binary \
             built without model search is {} by nothing (#3187).\n  {}",
            verb.trim_start_matches("cargo ").trim(),
            cmds.join("\n  ")
        );
    }
    assert!(
        listed_commands("no-search").iter().any(|c| c == "tools/no-search-tree.sh"),
        "the `no-search` group no longer asserts that the no-search build does not depend \
         on `ferx-search` (#3187)"
    );
}

#[test]
fn the_search_feature_detector_tells_the_two_builds_apart() {
    let members = "cargo check -p ferx-tools -p ferx-cli --tests --no-default-features";
    assert!(
        feature_lists_dropping_search(&format!("{members} --features ferx-core/ci"))
            == ["ferx-core/ci"]
    );
    assert!(feature_lists_dropping_search(&format!(
        "{members} --features ferx-core/ci,ferx-cli/search"
    ))
    .is_empty());
    // One arm of a workflow ternary missing it is still caught.
    let ternary = "--workspace --no-default-features --features ${{ x && \
                   'ferx-core/ci,ferx-cli/search' || 'ferx-core/ci,ferx-core/nn' }}";
    assert_eq!(feature_lists_dropping_search(ternary), ["ferx-core/ci,ferx-core/nn"]);
    // The deliberate no-search build is exempt, and only it.
    let alone = "cargo test -p ferx-cli --no-default-features --features ferx-core/ci";
    assert!(is_no_search_build(alone) && feature_lists_dropping_search(alone).is_empty());
    assert!(!is_no_search_build(&format!("{members} --features ferx-core/ci")));
    // Default features on: `search` is on, nothing to name.
    assert!(
        feature_lists_dropping_search("cargo build -p ferx-cli --features ferx-core/ci").is_empty()
    );
}

/// A crate-level `#![allow(rustdoc::...)]` is a neutered gate the command list cannot see.
///
/// The `rustdoc` group can carry `-Dwarnings` on every line, run on every PR, and still pass
/// over a tree whose rendered HTML is full of `[<code>foo</code>]` — because the lint that
/// would have fired was switched off inside the crate. `private_intra_doc_links` is the
/// one that matters here: rustdoc drops a link to a `pub(crate)` item and leaves the
/// markdown brackets in the public page, exactly the defect the gate exists to catch. An
/// `allow` also silences every FUTURE such link, so the class leaves the gate permanently
/// rather than for one PR.
///
/// Rustdoc lints are therefore fixed at the link, not at the crate root: an internal target
/// becomes inline code, a public target gets a resolvable path. A per-item `#[allow]` is out
/// of scope for this test — it is visible in review at the place it applies; a crate-level
/// one is a single line thousands of lines from anything it affects.
#[test]
fn no_crate_level_allow_switches_a_rustdoc_lint_off() {
    let lib = std::fs::read_to_string(repo_root().join("src/lib.rs")).expect("read src/lib.rs");
    let offenders: Vec<&str> = lib
        .lines()
        .map(|l| l.trim())
        .filter(|l| l.starts_with("#!["))
        .filter(|l| l.contains("allow") && l.contains("rustdoc::"))
        .collect();
    assert!(
        offenders.is_empty(),
        "src/lib.rs switches a rustdoc lint off crate-wide. The `rustdoc` group then still \
         runs, still denies warnings, and still passes while the public HTML renders the \
         unresolved links with their brackets intact — and it does so for every link added \
         after this line, not just today's. Fix the links instead: inline code for an \
         internal target, a resolvable path for a public one.\n  {}",
        offenders.join("\n  ")
    );
}

/// Since #3041 the engine is two packages, and the workspace root selects only `ferx-core`:
/// a bare `cargo test --lib` builds `ferx-model` as a dependency but never compiles or runs
/// its unit tests, with every line still green. So in each group that compiles the engine,
/// a command that builds `ferx-core` (by naming it, or by naming no package) must also
/// select `ferx-model`. That includes the guards-on and guards-off lanes, which hold moved
/// `debug_assert!` checks such as the modified-release ODE twin.
#[test]
fn every_engine_gate_selects_both_engine_crates() {
    for group in ["check", "clippy", "rustdoc", "debug-assertions", "release-semantics"] {
        let cmds = listed_commands(group);
        let engine: Vec<&String> = cmds
            .iter()
            .filter(|c| {
                let words: Vec<&str> = c.split_whitespace().collect();
                let named: Vec<&str> = words
                    .windows(2)
                    .filter(|w| w[0] == "-p" || w[0] == "--package")
                    .map(|w| w[1])
                    .collect();
                named.is_empty() || named.contains(&"ferx-core")
            })
            .collect();
        assert!(!engine.is_empty(), "the `{group}` group builds no engine command");
        for cmd in engine {
            let selects_both = cmd.contains("--workspace")
                || (cmd.contains("-p ferx-core") && cmd.contains("-p ferx-model"));
            assert!(
                selects_both,
                "`{cmd}` (group `{group}`) builds `ferx-core` without selecting \
                 `ferx-model`, so the moved unit tests and lints never run there (#3041). \
                 Add `-p ferx-core -p ferx-model`."
            );
        }
    }
}
