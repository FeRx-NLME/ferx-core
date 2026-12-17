//! Guard: the CI time budget (#3665; AGENTS.md, "CI time budget").
//!
//! One PR's slow tests took the per-PR coverage shards from about 20 min to
//! 50-131 min, and nothing said so: the shard weights were stale and no check read
//! a test's time. Three pieces now do, and each is pinned here:
//!
//! * `tools/ci-test-shard.py` fails a shard when a test takes over 600 s of its own
//!   time, allowing for a slow runner and for tests that only wait on a sibling
//!   (`budget` applies the same rule to a log, and `CI_TEST_BUDGET=dry-run` only
//!   reports);
//! * `tools/ci-time-budget.py refresh-weights`, run weekly by
//!   `ci-weights-refresh.yml`, rewrites the weights from green `main` runs;
//! * `tools/ci-time-budget.py regression-report`, run after every `main` CI run by
//!   `ci-time-regression.yml`, reports a shard over 30 min.
//!
//! The scripts read GitHub through `gh`; here a fake `gh` serves recorded answers,
//! and a fake `cargo` stands in for the coverage run, as in `ci_test_shards.rs`.
//! The fakes are shell scripts, so those tests run where CI runs them (Linux).

use std::path::{Path, PathBuf};
use std::process::{Command, Output};

fn repo_root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
}

fn scratch(name: &str) -> PathBuf {
    let dir = PathBuf::from(env!("CARGO_TARGET_TMPDIR")).join(name);
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    dir
}

fn executable(path: &Path, body: &str) {
    std::fs::write(path, body).unwrap();
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        std::fs::set_permissions(path, std::fs::Permissions::from_mode(0o755)).unwrap();
    }
}

fn text(out: &Output) -> String {
    format!("{}\n{}", String::from_utf8_lossy(&out.stdout), String::from_utf8_lossy(&out.stderr))
}

/// `2026-12-17T10:MM:SS.0000000Z text`, `secs` after 10:00:00, as a job log stamps it.
fn at(secs: u32, line: &str) -> String {
    format!(
        "2026-12-17T{:02}:{:02}:{:02}.0000000Z {line}",
        10 + secs / 3600,
        secs / 60 % 60,
        secs % 60
    )
}

fn running(name: &str, t: u32) -> String {
    at(t, &format!("     Running tests/{name}.rs (target/ci-cov/deps/{name}-0123456789abcdef)"))
}

fn result(t: u32, secs: u32) -> String {
    at(
        t,
        &format!(
            "test result: ok. 1 passed; 0 failed; 0 ignored; 0 measured; 0 filtered out; finished in {secs}.00s"
        ),
    )
}

/// One test of a binary of its own, running alone from `t` for `secs` (> 60).
fn lone_test(bin: &str, test: &str, t: u32, secs: u32) -> Vec<String> {
    vec![
        running(bin, t),
        at(t + 60, &format!("test {test} has been running for over 60 seconds")),
        at(t + secs, &format!("test {test} ... ok")),
        result(t + secs, secs),
    ]
}

/// Two integration binaries the core weights file weighs at 20 s or more, so they
/// count towards the runner's slowdown. Read from the file, which the weekly
/// refresh rewrites.
fn weighted_binaries() -> Vec<(String, f64)> {
    let w = std::fs::read_to_string(repo_root().join("tools/ci-test-weights-core.txt")).unwrap();
    let out: Vec<(String, f64)> = w
        .lines()
        .filter(|l| !l.starts_with('#'))
        .filter_map(|l| l.split_once(' '))
        .filter(|(_, n)| !n.starts_with("lib:") && !n.starts_with('<'))
        .map(|(s, n)| (n.replace('-', "_"), s.parse::<f64>().unwrap()))
        .filter(|(_, s)| *s >= 20.0)
        .take(2)
        .collect();
    assert_eq!(out.len(), 2, "the core weights name fewer than two binaries of 20 s or more");
    out
}

/// A shard log with, in order: `alone_heavy`, 800 s on its own; four
/// `queued_*` tests of one binary that each read 1000 s on the wall clock but run
/// side by side (250 s each of their own: the #3665 `eta_density_fit` shape, where
/// tests that take seconds alone waited on one another); and `listed_heavy`, 700 s
/// on its own. `slow_runner` adds two weighted binaries measured at 4x their weight.
fn shard_log(slow_runner: bool) -> String {
    let mut lines = lone_test("alpha", "alone_heavy", 0, 800);
    lines.push(running("beta", 800));
    for i in 0..4 {
        lines.push(at(860, &format!("test queued_{i} has been running for over 60 seconds")));
    }
    for i in 0..4 {
        lines.push(at(1800, &format!("test queued_{i} ... ok")));
    }
    lines.push(result(1800, 1000));
    lines.extend(lone_test("gamma", "listed_heavy", 1800, 700));
    let mut t = 2500;
    if slow_runner {
        for (bin, w) in weighted_binaries() {
            let secs = (4.0 * w) as u32;
            lines.push(running(&bin, t));
            lines.push(result(t + secs, secs));
            t += secs;
        }
    }
    lines.join("\n") + "\n"
}

fn budget(log: &str, allow: &Path, dry: bool) -> Output {
    let mut cmd = Command::new("python3");
    cmd.arg(repo_root().join("tools/ci-test-shard.py")).args(["budget", "core", log]);
    if dry {
        cmd.arg("--dry-run");
    }
    cmd.env("CI_TEST_BUDGET_ALLOW", allow).current_dir(repo_root()).output().unwrap()
}

fn errors(out: &Output) -> Vec<String> {
    String::from_utf8_lossy(&out.stdout)
        .lines()
        .filter(|l| l.starts_with("::error::"))
        .map(str::to_owned)
        .collect()
}

/// The hard limit fails exactly the test that is slow on its own, names it with its
/// time and the fix, and spares the four that only waited on one another and the
/// allowlisted one. Each spared case dies on its own mutation: charging wall time
/// instead of own time fails the `queued_*` four; ignoring the allowlist fails
/// `listed_heavy`; a limit at or above 800 s spares `alone_heavy`.
#[test]
fn the_budget_fails_only_a_test_slow_on_its_own() {
    let dir = scratch("ci_time_budget_verdict");
    let log = dir.join("shard.log");
    std::fs::write(&log, shard_log(false)).unwrap();
    let allow = dir.join("allow.txt");
    std::fs::write(&allow, "# header\nlisted_heavy  # measured at 700 s; needed per PR, see #0\n")
        .unwrap();
    let log = log.display().to_string();

    let out = budget(&log, &allow, false);
    assert!(!out.status.success(), "an 800 s test left the budget green:\n{}", text(&out));
    let errs = errors(&out);
    assert_eq!(errs.len(), 1, "{errs:#?}");
    for part in [
        "::error::alone_heavy (alpha) took 800 s of its own",
        "over the 600 s limit",
        r#"#[cfg_attr(not(feature = "slow-tests"), ignore = "slow: opt in with --features slow-tests")]"#,
        "per-PR copy",
        "tools/ci-test-budget-allow.txt",
    ] {
        assert!(errs[0].contains(part), "the error lacks `{part}`: {}", errs[0]);
    }
    let stdout = String::from_utf8_lossy(&out.stdout);
    assert!(
        stdout.contains("- 250 s own, 1000 s wall: `queued_0` (beta)"),
        "the side-by-side tests were not charged a quarter each:\n{stdout}"
    );
    assert!(stdout.contains("listed_heavy took 700 s, allowlisted"), "{stdout}");

    // Without the allowlist entry, `listed_heavy` fails too.
    let empty = dir.join("empty.txt");
    std::fs::write(&empty, "").unwrap();
    assert_eq!(errors(&budget(&log, &empty, false)).len(), 2);

    // The dry run reports the same test and passes.
    let dry = budget(&log, &allow, true);
    assert!(dry.status.success(), "{}", text(&dry));
    assert!(errors(&dry).is_empty(), "{}", text(&dry));
    assert!(
        String::from_utf8_lossy(&dry.stdout)
            .contains("::warning::(dry run, would fail) alone_heavy (alpha) took 800 s"),
        "{}",
        text(&dry)
    );
}

/// A runner that ran its weighted binaries at 4x their weights (clamped to the
/// measured 3.6x spread) carries the same 800 s test under the limit: one slow
/// reading on a slow machine must not block a PR.
#[test]
fn a_slow_runner_is_allowed_for() {
    let dir = scratch("ci_time_budget_slow_runner");
    let log = dir.join("shard.log");
    std::fs::write(&log, shard_log(true)).unwrap();
    let empty = dir.join("empty.txt");
    std::fs::write(&empty, "").unwrap();
    let out = budget(&log.display().to_string(), &empty, false);
    assert!(out.status.success(), "a slow runner failed the budget:\n{}", text(&out));
    assert!(
        String::from_utf8_lossy(&out.stdout).contains("runner slowdown 3.60x"),
        "{}",
        text(&out)
    );
}

/// An allowlist entry must say why.
#[test]
fn an_allowlist_entry_without_a_reason_is_refused() {
    let dir = scratch("ci_time_budget_bare_allow");
    let log = dir.join("shard.log");
    std::fs::write(&log, shard_log(false)).unwrap();
    let allow = dir.join("allow.txt");
    std::fs::write(&allow, "alone_heavy\n").unwrap();
    let out = budget(&log.display().to_string(), &allow, true);
    assert!(!out.status.success());
    assert!(text(&out).contains("`alone_heavy` needs a reason after `#`"), "{}", text(&out));
}

/// The committed allowlist parses, and every entry carries a reason.
#[test]
fn the_committed_allowlist_parses() {
    let out = Command::new("python3")
        .args(["-c", "import importlib.util as u, sys; s = u.spec_from_file_location('m', sys.argv[1]); m = u.module_from_spec(s); s.loader.exec_module(m); print(len(m.read_allow()))"])
        .arg(repo_root().join("tools/ci-test-shard.py"))
        .env_remove("CI_TEST_BUDGET_ALLOW")
        .output()
        .unwrap();
    assert!(out.status.success(), "{}", text(&out));
}

/// `run` applies the budget to what it streams: a fake cargo reports one test at
/// 800 s (`--report-time` form). The shard fails, naming it; under
/// `CI_TEST_BUDGET=dry-run` it passes with the same test as a warning.
#[test]
fn run_fails_a_shard_over_the_budget_unless_dry() {
    let dir = scratch("ci_time_budget_run");
    let fake = dir.join("cargo");
    executable(
        &fake,
        r#"#!/bin/sh
case "$*" in *--no-report*) ;; *) exit 0 ;; esac
echo '    Finished `ci-cov` profile [optimized] target(s) in 1s'
prev=; t=
for a in "$@"; do [ "$prev" = "--test" ] && { t="$a"; break; }; prev="$a"; done
if [ -n "$t" ]; then
  echo "     Running tests/$t.rs (target/ci-cov/deps/$t-0123456789abcdef)"
  echo 'test heavy_on_its_own ... ok <800.000s>'
  echo 'test result: ok. 1 passed; 0 failed; 0 ignored; 0 measured; 0 filtered out; finished in 800.00s'
fi
exit 0
"#,
    );
    let empty = dir.join("empty.txt");
    std::fs::write(&empty, "").unwrap();
    let shard = |dry: bool| {
        let mut cmd = Command::new("python3");
        cmd.arg(repo_root().join("tools/ci-test-shard.py"))
            .args(["run", "core", "1", "3", "--lib-parts", "2", "--output", "out.info"])
            .args(["--", "--workspace", "--profile", "ci-cov"])
            .env("CI_TEST_SHARD_CARGO", &fake)
            .env("CI_TEST_BUDGET_ALLOW", &empty)
            .env_remove("GITHUB_STEP_SUMMARY")
            .current_dir(repo_root());
        if dry {
            cmd.env("CI_TEST_BUDGET", "dry-run");
        } else {
            cmd.env_remove("CI_TEST_BUDGET");
        }
        cmd.output().unwrap()
    };
    let out = shard(false);
    assert!(!out.status.success(), "an 800 s test left the shard green:\n{}", text(&out));
    let errs = errors(&out);
    assert!(
        !errs.is_empty() && errs.iter().all(|e| e.starts_with("::error::heavy_on_its_own (")),
        "{errs:#?}"
    );
    assert!(text(&out).contains("time budget:"), "{}", text(&out));
    assert!(
        String::from_utf8_lossy(&out.stdout)
            .contains("- 800 s own, 800 s wall: `heavy_on_its_own`"),
        "the job summary does not list the slow test:\n{}",
        text(&out)
    );

    let dry = shard(true);
    assert!(dry.status.success(), "the dry run failed the shard:\n{}", text(&dry));
    assert!(errors(&dry).is_empty(), "{}", text(&dry));
    assert!(text(&dry).contains("::warning::(dry run, would fail) heavy_on_its_own"));
}

/// A fake `gh` answering `gh api PATH` from files in `$FAKE_GH`: `commits.json`,
/// `compare.json`, `runs.json`, `run.json`, `jobs.json` and `log.txt`.
fn fake_gh(dir: &Path) -> PathBuf {
    let gh = dir.join("gh");
    executable(
        &gh,
        r#"#!/bin/sh
case "$2" in
  */commits\?*) cat "$FAKE_GH/commits.json" ;;
  */compare/*) cat "$FAKE_GH/compare.json" ;;
  */workflows/ci.yml/runs*) cat "$FAKE_GH/runs.json" ;;
  */jobs\?per_page=100) cat "$FAKE_GH/jobs.json" ;;
  */logs) cat "$FAKE_GH/log.txt" ;;
  */actions/runs/*) cat "$FAKE_GH/run.json" ;;
  *) echo "fake gh: unexpected $*" >&2; exit 1 ;;
esac
"#,
    );
    gh
}

fn shard_job(id: u32, name: &str, minutes: u32, conclusion: &str) -> String {
    format!(
        r#"{{"id": {id}, "name": "Tests + coverage ({name})", "conclusion": "{conclusion}", "started_at": "2026-12-17T10:00:00Z", "completed_at": "2026-12-17T{:02}:{:02}:00Z"}}"#,
        10 + minutes / 60,
        minutes % 60
    )
}

fn budget_tool(gh: &Path, data: &Path, args: &[&str]) -> Output {
    Command::new("python3")
        .arg(repo_root().join("tools/ci-time-budget.py"))
        .args(args)
        .env("CI_TIME_BUDGET_GH", gh)
        .env("FAKE_GH", data)
        .env("GITHUB_REPOSITORY", "owner/repo")
        .env_remove("GITHUB_OUTPUT")
        .current_dir(repo_root())
        .output()
        .unwrap()
}

/// `regression-report` writes the report only for a run over the threshold, naming
/// the slow shard, the job-timeout reading of `cancelled`, its slowest binary
/// against its weight, the test libtest flagged, and the fix; under the clear
/// fraction it says `state=clear`, which closes the issue.
#[test]
fn a_main_run_over_thirty_minutes_is_reported() {
    let dir = scratch("ci_time_budget_regression");
    let gh = fake_gh(&dir);
    std::fs::write(
        dir.join("run.json"),
        r#"{"html_url": "https://example.invalid/run/7", "head_sha": "0123456789abcdef", "display_title": "a merge"}"#,
    )
    .unwrap();
    std::fs::write(dir.join("log.txt"), shard_log(false)).unwrap();
    let jobs = |slow: u32| {
        format!(
            r#"{{"jobs": [{}, {}, {}]}}"#,
            shard_job(1, "core 1/2", slow, "cancelled"),
            shard_job(2, "core 2/2", 12, "success"),
            r#"{"id": 3, "name": "Clippy", "conclusion": "success", "started_at": "2026-12-17T10:00:00Z", "completed_at": "2026-12-17T11:30:00Z"}"#
        )
    };

    std::fs::write(dir.join("jobs.json"), jobs(45)).unwrap();
    let report = dir.join("report.md");
    let out = budget_tool(
        &gh,
        &dir,
        &["regression-report", "7", "--output", &report.display().to_string()],
    );
    assert!(out.status.success(), "{}", text(&out));
    assert!(text(&out).contains("state=regressed"), "{}", text(&out));
    let body = std::fs::read_to_string(&report).unwrap();
    for part in [
        "took up to **45 min**, over the 30 min budget",
        "| core 1/2 | 45.0 | cancelled |",
        "killed by its `timeout-minutes`",
        "- 800 s `alpha`",
        "- 800 s own, 800 s wall: `alone_heavy` (alpha)",
        r#"cfg_attr(not(feature = "slow-tests")"#,
        "refresh-weights --force",
    ] {
        assert!(body.contains(&part), "the report lacks `{part}`:\n{body}");
    }
    assert!(!body.contains("Clippy"), "a non-shard job was read as a shard:\n{body}");

    // 20 min: under the threshold and under 0.75 of it — the issue closes.
    std::fs::write(dir.join("jobs.json"), jobs(20)).unwrap();
    let _ = std::fs::remove_file(&report);
    let out = budget_tool(
        &gh,
        &dir,
        &["regression-report", "7", "--output", &report.display().to_string()],
    );
    assert!(out.status.success(), "{}", text(&out));
    assert!(text(&out).contains("state=clear"), "{}", text(&out));
    assert!(!report.exists(), "a run under budget wrote a report");
    // 25 min: under the threshold but over 0.75 of it — the issue stays as it is.
    std::fs::write(dir.join("jobs.json"), jobs(25)).unwrap();
    let out = budget_tool(&gh, &dir, &["regression-report", "7"]);
    assert!(text(&out).contains("state=ok"), "{}", text(&out));
}

fn refresh_fixture(dir: &Path, compare: &str) {
    std::fs::write(dir.join("commits.json"), r#"[{"sha": "aaaaaaaaaaaa"}]"#).unwrap();
    std::fs::write(dir.join("compare.json"), format!(r#"{{"status": "{compare}"}}"#)).unwrap();
    let runs: Vec<String> = (1..=3)
        .map(|i| {
            format!(
                r#"{{"id": {i}, "head_sha": "h{i}", "html_url": "https://example.invalid/{i}"}}"#
            )
        })
        .collect();
    std::fs::write(dir.join("runs.json"), format!(r#"{{"workflow_runs": [{}]}}"#, runs.join(", ")))
        .unwrap();
    std::fs::write(
        dir.join("jobs.json"),
        format!(
            r#"{{"jobs": [{}, {}]}}"#,
            shard_job(11, "core 1/1", 20, "success"),
            shard_job(12, "TTE/CTMM endpoints 1/1", 20, "success")
        ),
    )
    .unwrap();
    // A `gh run view --log` excerpt with a unit bundle (693 s) and `agq` (32 s).
    std::fs::copy(
        repo_root().join("tests/fixtures/ci_test_shard/gh_run_view_log_excerpt.txt"),
        dir.join("log.txt"),
    )
    .unwrap();
}

/// `refresh-weights` averages three green runs into both weights files, naming the
/// runs in the header; it waits while fewer than three runs contain the last
/// change to the weights (runs before it may still carry tests that change moved
/// to the slow tier), and never writes the repository's files from a test.
#[test]
fn the_weights_refresh_averages_three_runs_that_contain_the_last_weights_change() {
    let dir = scratch("ci_time_budget_refresh");
    let gh = fake_gh(&dir);
    let out_dir = dir.join("out");
    std::fs::create_dir_all(&out_dir).unwrap();
    let out_arg = out_dir.display().to_string();

    refresh_fixture(&dir, "behind");
    let out = budget_tool(&gh, &dir, &["refresh-weights", "--output-dir", &out_arg]);
    assert!(out.status.success(), "{}", text(&out));
    assert!(text(&out).contains("Only 0 green `main` runs contain"), "{}", text(&out));
    assert!(text(&out).contains("changed=false"), "{}", text(&out));
    assert_eq!(std::fs::read_dir(&out_dir).unwrap().count(), 0, "it wrote weights while waiting");

    refresh_fixture(&dir, "ahead");
    let out = budget_tool(&gh, &dir, &["refresh-weights", "--output-dir", &out_arg]);
    assert!(out.status.success(), "{}", text(&out));
    assert!(text(&out).contains("changed=true"), "{}", text(&out));
    for suite in ["core", "endpoints"] {
        let w =
            std::fs::read_to_string(out_dir.join(format!("ci-test-weights-{suite}.txt"))).unwrap();
        assert!(w.contains("green `main` runs 1, 2, 3"), "{w}");
        let body: Vec<&str> = w.lines().filter(|l| !l.starts_with('#')).collect();
        assert!(body.contains(&"693 <unit>"), "{w}");
        assert!(body.contains(&"32 agq"), "{w}");
        assert!(body.iter().any(|l| l.ends_with(" lib:estimation::agq")), "{w}");
    }
}

/// The two scheduled workflows: triggers, least permissions declared, the issue
/// found by its label, the refresh never pushing to `main` and labelled
/// `no-changelog`; and both shard matrices in `ci.yml` carry the job timeout.
#[test]
fn the_workflows_are_wired_as_the_budget_needs() {
    let read = |f: &str| std::fs::read_to_string(repo_root().join(f)).unwrap();
    let refresh = read(".github/workflows/ci-weights-refresh.yml");
    for part in [
        "  schedule:\n",
        "  workflow_dispatch:\n",
        "permissions:\n  contents: read\n",
        "      actions: read",
        "      contents: write",
        "      pull-requests: write",
        "tools/ci-time-budget.py refresh-weights",
        "--label no-changelog",
        "git switch -c \"$branch\"",
        "Allow GitHub Actions to create and approve pull requests",
    ] {
        assert!(refresh.contains(part), "ci-weights-refresh.yml lacks `{part}`");
    }
    assert!(
        !refresh.contains("push origin main") && !refresh.contains("push origin HEAD:main"),
        "the refresh must never push to main"
    );
    let regression = read(".github/workflows/ci-time-regression.yml");
    for part in [
        "  workflow_run:\n    workflows: [CI]\n    types: [completed]\n    branches: [main]\n",
        "permissions:\n  contents: read\n",
        "      issues: write",
        "      actions: read",
        "tools/ci-time-budget.py regression-report",
        "label=ci-time-regression",
        "--label ci-time-regression",
    ] {
        assert!(regression.contains(part), "ci-time-regression.yml lacks `{part}`");
    }
    let ci = read(".github/workflows/ci.yml");
    for job in ["\n  coverage-pr:\n", "\n  endpoints:\n"] {
        let body = &ci[ci.find(job).unwrap() + job.len()..];
        let body = &body[..body.find("    steps:").expect("the job has steps")];
        assert!(body.contains("    timeout-minutes: 45\n"), "`{job}` has no 45 min timeout");
    }
}
