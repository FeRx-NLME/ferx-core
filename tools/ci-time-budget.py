#!/usr/bin/env python3
"""Keep the per-PR coverage shards inside their time budget (#3665).

    tools/ci-time-budget.py refresh-weights [--runs N] [--summary PATH] [--force]
                                            [--output-dir DIR]
    tools/ci-time-budget.py publish-refresh BRANCH --result changed|unchanged|skipped
                                            --run-url URL
                                            [--summary PATH] [--report PATH] [--dry-run]
    tools/ci-time-budget.py regression-report RUN_ID [--threshold-min M] [--output PATH]

`refresh-weights` rewrites `tools/ci-test-weights-{core,endpoints}.txt` from the
coverage-shard logs of the last N (default 3) green `main` CI runs: per run, the
shards' logs are concatenated and read by `tools/ci-test-shard.py weights`, and
the N results are averaged (an entry absent from a run counts as 0). The files
are only rewritten when an entry moved by more than a noise margin, and only
from runs that contain the last commit to change the weights (a PR that gates a
slow test refreshes them). `--force` drops both conditions, for a refresh by hand.
It prints `result=changed`, `result=unchanged` (every entry within the margin) or
`result=skipped` (too few runs contain that commit; nothing was compared), and
`changed=true|false`. `ci-weights-refresh.yml` runs it weekly and opens a PR.

`publish-refresh` runs after the workflow pushed BRANCH. It opens the refresh
PR; when GitHub Actions may not open pull requests in the repository (that exact
`gh pr create` error, nothing else), it opens or updates ONE tracking issue
(label `ci-weights-refresh`) that names the branch and the command to open the
PR, and succeeds. Either way it closes the refresh PRs it supersedes and deletes
refresh branches no open PR uses (found by head branch, never by title; only
`ci/weights-refresh-YYYYMMDD-N` names over a day old). That clean-up is best
effort: once the PR or issue exists, a failure there warns and the run succeeds.
An `unchanged` run closes the issue and deletes stale branches; a `skipped` run
touches nothing. `--dry-run` only prints what it would do.

`regression-report` reads one CI run's shard jobs. If its slowest coverage shard
took over the threshold (default 30 min), it writes a markdown report of the slow
shards, their slowest binaries and the tests libtest flagged at 60 s, with the
fix recipe. `ci-time-regression.yml` runs it after every `main` run and keeps one
`ci-time-regression` issue up to date.

Both read GitHub through the `gh` CLI (`GH_TOKEN`), and print `key=value` lines
to `$GITHUB_OUTPUT` when it is set. The parsing is `tools/ci-test-shard.py`'s.
"""

import importlib.util
import json
import os
import re
import subprocess
import sys
import tempfile
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
_spec = importlib.util.spec_from_file_location("ci_test_shard", ROOT / "tools" / "ci-test-shard.py")
shard = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(shard)

REPO = os.environ.get("GITHUB_REPOSITORY", "FeRx-NLME/ferx-core")
SHARD_JOB = re.compile(r"^Tests \+ coverage \((core|TTE/CTMM endpoints) (\d+)/(\d+)\)$")
SUITE_OF_JOB = {"core": "core", "TTE/CTMM endpoints": "endpoints"}
SUITES = ("core", "endpoints")
# A weights entry is news when it moves by more than this many seconds AND this
# fraction of its old value: one runner differs from the next by up to 3.6x (#3665)
# on single binaries, and averaging three runs takes most, not all, of that out.
# Seconds of the shard's wall time: a process's own over the runner's four CPUs.
NOISE_SECS = 15.0
NOISE_FRAC = 0.5
THRESHOLD_MIN = 30.0
# The open issue is closed once a run's slowest shard is under this share of the
# threshold, so a run near the line does not open and close it in turn.
CLEAR_FRAC = 0.75


def die(msg):
    sys.exit(f"ci-time-budget: {msg}")


# The gh that `gh_api` invokes; overridable so the tests can serve recorded answers.
GH = os.environ.get("CI_TIME_BUDGET_GH", "gh")


def gh_api(path, raw=False):
    def call(*extra):
        return subprocess.run([GH, "api", *extra, path], capture_output=True, text=True,
                              encoding="utf-8", errors="replace")
    r = call()
    # Newer gh refuses to print a response with terminal escapes (a job log's
    # colours) unless told to; older gh has no such flag, so only retry with it.
    if r.returncode != 0 and "--allow-escape-sequences" in r.stderr:
        r = call("--allow-escape-sequences")
    if r.returncode != 0:
        die(f"gh api {path} failed: {r.stderr.strip()}")
    return r.stdout if raw else json.loads(r.stdout)


def output(**kv):
    """`key=value` for the workflow's later steps."""
    path = os.environ.get("GITHUB_OUTPUT")
    for k, v in kv.items():
        print(f"{k}={v}")
        if path:
            with open(path, "a") as f:
                f.write(f"{k}={v}\n")


def shard_jobs(run_id):
    """`[(suite, k, n, job)]` of one run's coverage shards."""
    jobs = gh_api(f"repos/{REPO}/actions/runs/{run_id}/jobs?per_page=100")["jobs"]
    out = []
    for j in jobs:
        m = SHARD_JOB.match(j["name"])
        if m:
            out.append((SUITE_OF_JOB[m.group(1)], int(m.group(2)), int(m.group(3)), j))
    return sorted(out, key=lambda x: (x[0], x[1]))


def job_minutes(job):
    if not job.get("started_at") or not job.get("completed_at"):
        return None
    t = [datetime.fromisoformat(job[k].replace("Z", "+00:00"))
         for k in ("started_at", "completed_at")]
    return (t[1] - t[0]).total_seconds() / 60


def job_log(job_id, cache):
    path = Path(cache) / f"{job_id}.txt"
    if not path.exists():
        path.write_text(gh_api(f"repos/{REPO}/actions/jobs/{job_id}/logs", raw=True),
                        encoding="utf-8")
    return path


# --- refresh-weights ---------------------------------------------------------

def weights_commits():
    """The last `main` commit that changed each weights file: runs from before
    it may still carry tests a later PR moved to the slow tier (such a PR
    refreshes the weights, as AGENTS.md asks)."""
    out = []
    for suite in SUITES:
        c = gh_api(f"repos/{REPO}/commits?sha=main&per_page=1"
                   f"&path=tools/ci-test-weights-{suite}.txt")
        if c:
            out.append(c[0]["sha"])
    return out


def contains(head, commit):
    """Whether `head` has `commit` in its history."""
    status = gh_api(f"repos/{REPO}/compare/{commit}...{head}")["status"]
    return status in ("ahead", "identical")


def green_runs(count, after=()):
    """The newest `count` green `push` runs of CI on `main` whose head contains
    every commit in `after` and whose every coverage shard succeeded:
    `[(run, jobs)]`, or fewer when there are not that many yet."""
    runs = gh_api(f"repos/{REPO}/actions/workflows/ci.yml/runs"
                  f"?branch=main&event=push&status=success&per_page=30")["workflow_runs"]
    out = []
    for r in runs:
        if not all(contains(r["head_sha"], c) for c in after):
            break  # newest first: every older run lacks it too
        jobs = shard_jobs(r["id"])
        if {s for s, *_ in jobs} == set(SUITES) and all(
                j["conclusion"] == "success" for *_, j in jobs):
            out.append((r, jobs))
        if len(out) == count:
            break
    return out


def average(weights):
    """The mean of each entry over the runs, an entry absent from a run as 0;
    binaries under DEFAULT_WEIGHT and `lib:` modules under 1 s dropped."""
    keys = set().union(*weights)
    out = {}
    for k in keys:
        v = sum(w.get(k, 0.0) for w in weights) / len(weights)
        if v >= (1.0 if k.startswith(shard.LIB) else shard.DEFAULT_WEIGHT):
            out[k] = v
    return out


def weights_text(suite, w, runs):
    ids = ", ".join(str(r["id"]) for r in runs)
    head = (
        f"# Per-binary test seconds for tools/ci-test-shard.py, suite `{suite}` (#2167).\n"
        "# `<unit>` is the unit-test bundle's wall time (summed over the lib parts) and\n"
        "# `lib:<module>` the summed seconds of that module's unit tests, which place the\n"
        "# lib-part filters. Only balances the shards — a stale or missing entry never\n"
        "# drops a test.\n"
        "#\n"
        f"# Written by `tools/ci-time-budget.py refresh-weights` from the coverage-shard\n"
        f"# logs of green `main` runs {ids}: per run, the shards'\n"
        f"# logs concatenated and read by `tools/ci-test-shard.py weights {suite}`, then the\n"
        "# runs averaged (an entry absent from a run counting as 0). Binaries under 3 s\n"
        "# and `lib:` lines under 1 s are omitted. `ci-weights-refresh.yml` runs it weekly.\n"
    )
    bins = sorted(((k, v) for k, v in w.items() if not k.startswith(shard.LIB)),
                  key=lambda kv: (-round(kv[1]), kv[0]))
    libs = sorted(((k, v) for k, v in w.items() if k.startswith(shard.LIB)),
                  key=lambda kv: (-round(kv[1]), kv[0]))
    return head + "".join(f"{v:.0f} {k}\n" for k, v in bins + libs)


def changes(old, new):
    """`[(entry, old, new)]` that moved beyond the noise margin, largest first."""
    out = []
    for k in set(old) | set(new):
        a, b = old.get(k, 0.0), new.get(k, 0.0)
        if abs(b - a) > NOISE_SECS and abs(b - a) > NOISE_FRAC * a:
            out.append((k, a, b))
    return sorted(out, key=lambda x: -abs(x[2] - x[1]))


def plan_line(suite, n, p):
    """The planner's slowest and fastest shard, or why it could not run."""
    try:
        _, _, load = shard.plan(suite, n, p)
    except (SystemExit, Exception) as e:  # no cargo, say, on a dry run
        return f"(planner unavailable: {e})"
    return f"{min(load):.0f}-{max(load):.0f} s per shard"


def refresh_weights(count=3, summary=None, force=False, out_dir=None):
    after = () if force else sorted(set(weights_commits()))
    runs = green_runs(count, after)
    if len(runs) < count:
        msg = (f"Only {len(runs)} green `main` runs contain the last change to the "
               f"weights ({', '.join(c[:9] for c in after)}); waiting for {count}. "
               "The files are unchanged.")
        print(msg)
        if summary:
            Path(summary).write_text(f"## Shard weights refresh\n\n{msg}\n", encoding="utf-8")
        output(changed="false", result="skipped")
        return
    shard_plan = {"core": (5, 1), "endpoints": (7, 6)}  # ci.yml's `plan` arguments
    lines = ["## Shard weights refresh", "",
             "Runs: " + ", ".join(f"[{r['id']}]({r['html_url']})" for r, _ in runs), ""]
    changed = []
    with tempfile.TemporaryDirectory() as tmp:
        new = {}
        for suite in SUITES:
            per_run = []
            for r, jobs in runs:
                cat = Path(tmp) / f"{suite}-{r['id']}.log"
                with open(cat, "w", encoding="utf-8") as f:
                    for s, _, _, j in jobs:
                        if s == suite:
                            f.write(job_log(j["id"], tmp).read_text(encoding="utf-8"))
                out = Path(tmp) / f"{suite}-{r['id']}.txt"
                shard.weights_from_log(suite, cat, output=out)
                per_run.append(shard.read_weights(out))
            new[suite] = average(per_run)
        for suite in SUITES:
            old = shard.load_weights(suite)
            moved = changes(old, new[suite])
            before = plan_line(suite, *shard_plan[suite])
            lines += [f"### {suite}", "", f"{len(moved)} entries moved by more than "
                      f"{NOISE_SECS:.0f} s and {NOISE_FRAC:.0%}.", ""]
            if moved:
                lines += ["| entry | old (s) | new (s) |", "|---|---|---|"]
                lines += [f"| `{k}` | {a:.0f} | {b:.0f} |" for k, a, b in moved[:25]]
                lines += [""] if len(moved) <= 25 else [f"| ... {len(moved) - 25} more | | |", ""]
            if moved or force:
                path = (Path(out_dir) / shard.weights_path(suite).name if out_dir
                        else shard.weights_path(suite))
                path.write_text(weights_text(suite, new[suite], [r for r, _ in runs]),
                                encoding="utf-8")
                changed.append(suite)
                if not out_dir:
                    after = plan_line(suite, *shard_plan[suite])
                    lines += [f"Planner (`plan {suite} {shard_plan[suite][0]} --lib-parts "
                              f"{shard_plan[suite][1]}`): {before} before, {after} after.", ""]
    if not changed:
        lines += ["Every entry is within the noise margin; the files are unchanged."]
    report = "\n".join(lines) + "\n"
    print(report)
    if summary:
        Path(summary).write_text(report, encoding="utf-8")
    output(changed="true" if changed else "false",
           result="changed" if changed else "unchanged")


# --- publish-refresh ---------------------------------------------------------

PR_TITLE = "ci: refresh the test-shard weights"
BRANCH_PREFIX = "ci/weights-refresh-"
# The only branch names clean-up may delete: what the workflow pushes, dated.
REFRESH_BRANCH = re.compile(r"^ci/weights-refresh-(\d{8})-\d+$")
# A branch without an open PR is deleted only once its name's date is this many
# days back, so one opened by hand from the tracking issue minutes ago survives.
STALE_DAYS = 2
ISSUE_LABEL = "ci-weights-refresh"
ISSUE_TITLE = "ci: shard weights refresh ready for review"
# `gh pr create`'s error when the repository setting "Allow GitHub Actions to
# create and approve pull requests" is off. Only this error falls back to the
# tracking issue; any other failure fails the job.
PR_DENIED = "github actions is not permitted to create or approve pull requests"
SETTING = ("Settings > Actions > General > Workflow permissions > "
           "\"Allow GitHub Actions to create and approve pull requests\"")


def gh(*args, check=True):
    """Run `gh ARGS`; dies on failure unless `check` is false."""
    r = subprocess.run([GH, *args], capture_output=True, text=True,
                       encoding="utf-8", errors="replace")
    if check and r.returncode != 0:
        die(f"gh {' '.join(args[:3])} failed: {r.stderr.strip()}")
    return r


def pr_denied(stderr):
    """Whether `gh pr create` failed only because Actions may not open PRs."""
    return PR_DENIED in stderr.lower()


def tracking_issues():
    """The numbers of the open tracking issues, found by label and title."""
    r = gh("issue", "list", "--repo", REPO, "--label", ISSUE_LABEL, "--state", "open",
           "--limit", "200", "--json", "number,title")
    return [i["number"] for i in json.loads(r.stdout or "[]") if i["title"] == ISSUE_TITLE]


def open_refresh_prs():
    """`{number: (head, title)}` of the open pull requests from a refresh branch,
    found by head branch alone: a PR retitled by its reviewer or opened by hand
    still protects its branch."""
    r = gh("pr", "list", "--repo", REPO, "--state", "open", "--limit", "1000",
           "--json", "number,headRefName,title")
    return {p["number"]: (p["headRefName"], p.get("title", ""))
            for p in json.loads(r.stdout or "[]") if p["headRefName"].startswith(BRANCH_PREFIX)}


def json_pages(text):
    """The items of `gh api --paginate`'s output: one JSON array per page."""
    dec, i, out = json.JSONDecoder(), 0, []
    while i < len(text):
        if text[i].isspace():
            i += 1
            continue
        page, i = dec.raw_decode(text, i)
        out += page
    return out


def stale_branches(keep, open_heads, today=None):
    """Refresh branches other than `keep` that no open pull request uses, named
    exactly as the workflow names them and dated `STALE_DAYS` or more back."""
    r = gh("api", "--paginate", f"repos/{REPO}/git/matching-refs/heads/{BRANCH_PREFIX}")
    names = [x["ref"].removeprefix("refs/heads/") for x in json_pages(r.stdout)]
    today = today or datetime.now(timezone.utc).date()
    out = []
    for b in names:
        m = REFRESH_BRANCH.match(b)
        if not m or b == keep or b in open_heads:
            continue
        try:
            day = datetime.strptime(m.group(1), "%Y%m%d").date()
        except ValueError:
            continue
        if (today - day).days >= STALE_DAYS:
            out.append(b)
    return out


def pr_command(branch):
    return (f"gh pr create --repo {REPO} --base main --head {branch} "
            "--label no-changelog --fill")


def issue_body(branch, summary, run_url):
    server = os.environ.get("GITHUB_SERVER_URL", "https://github.com")
    compare = f"{server}/{REPO}/compare/main...{branch}"
    table = summary.replace("## Shard weights refresh", "### Measured changes", 1)
    return (
        f"The weekly shard weights refresh ([run]({run_url})) found entries that moved "
        f"beyond the noise margin and pushed them to `{branch}`. GitHub Actions may not "
        "open pull requests in this repository, so the refresh waits here.\n\n"
        f"Compare: {compare}\n\n"
        "To open the pull request (any clone, `gh` signed in):\n\n"
        f"```sh\n{pr_command(branch)}\n```\n\n"
        "`--fill` takes the commit message as the description: paste the \"Measured "
        "changes\" section below into the pull request's description. A pull request "
        "opened this way runs its checks as usual. Review the moved "
        "entries: a binary that grew because of a new slow test should be gated "
        "instead (AGENTS.md, \"CI time budget\").\n\n"
        f"{table}\n"
        "This issue is kept by `ci-weights-refresh.yml`: each later run replaces this "
        "body with its own branch, and closes the issue once the weights are within "
        "the noise margin or the workflow could open the pull request itself. For the "
        f"latter, a repository admin enables {SETTING}.\n"
    )


def publish_refresh(branch, summary_path, result, run_url, dry=False, report=None):
    """After `refresh-weights` printed `result` (and, unless `dry`, the push of
    `branch`): open the refresh PR, or, when Actions may not open PRs, keep one
    tracking issue that names the branch. Prints `mode=pr|issue|none|skipped|dry-run`."""
    if result not in ("changed", "unchanged", "skipped"):
        die(f"--result must be changed, unchanged or skipped, not {result!r}")
    summary = (Path(summary_path).read_text(encoding="utf-8")
               if summary_path and Path(summary_path).exists() else "")
    notes = ["## Publishing the refresh", ""]

    def say(line):
        notes.append(line)
        print(line)

    def warn(line):
        """A `::warning::` annotation on the run, and the line in the report."""
        notes.append(f"**Warning:** {line}")
        print(f"::warning::{line}")

    def finish(mode):
        if report:
            with open(report, "a", encoding="utf-8") as f:
                f.write("\n".join(notes) + "\n")
        output(mode="dry-run" if dry else mode)

    issues = tracking_issues()
    open_prs = open_refresh_prs()

    def did(verb, past):
        return f"Would {verb}" if dry else past

    def clean_up(keep, why, close_prs=True):
        """One refresh at a time: close the refresh PRs `keep` supersedes (those
        still titled as this workflow or `--fill` titles them; a retitled one is
        left to its reviewer), and delete the refresh branches no open PR uses."""
        heads = {head for head, _ in open_prs.values()}
        for num, (head, title) in sorted(open_prs.items()):
            if close_prs and head != keep and title.startswith(PR_TITLE):
                say(f"{did('close', 'Closed')} superseded refresh PR #{num} ({head}).")
                if not dry:
                    gh("pr", "close", str(num), "--repo", REPO, "--delete-branch",
                       "--comment", f"Superseded: {why}.")
        for b in stale_branches(keep, heads):
            say(f"{did('delete', 'Deleted')} stale branch `{b}`.")
            if not dry:
                gh("api", "-X", "DELETE", f"repos/{REPO}/git/refs/heads/{b}")

    def close_issues(why):
        for num in issues:
            say(f"{did('close', 'Closed')} tracking issue #{num}: {why}.")
            if not dry:
                gh("issue", "close", str(num), "--repo", REPO, "--comment", f"{why} ({run_url}).")

    def best_effort(step):
        """`step` after the PR or issue exists: a failure warns, never fails the
        run, so a rerun does not open the refresh a second time."""
        try:
            step()
        except SystemExit as e:
            warn(f"Clean-up after publishing failed, left as it is: {e}")

    if result == "skipped":
        say("The refresh was skipped (too few green runs to compare); the tracking "
            "issue and the refresh branches are left as they are.")
        return finish("skipped")
    if result == "unchanged":
        say("No entry moved beyond the noise margin; nothing to open.")
        close_issues("the weights are within the noise margin again")
        best_effort(lambda: clean_up(None, "", close_prs=False))
        return finish("none")

    body = (f"{summary}\nOpened by `ci-weights-refresh.yml` ({run_url}). Review the "
            "moved entries: a binary that grew because of a new slow test should be "
            "gated instead (AGENTS.md, \"CI time budget\"). Checks do not start on a "
            "pull request opened by GitHub Actions: close and reopen it to run them.\n")
    if dry:
        say(f"Would push `{branch}` and run `gh pr create --base main --head {branch} "
            f"--label no-changelog --title \"{PR_TITLE}\"`.")
        say("If Actions may not open pull requests, would "
            + (f"update tracking issue #{issues[0]}" if issues
               else f"open tracking issue \"{ISSUE_TITLE}\" (label `{ISSUE_LABEL}`)")
            + f" with `{pr_command(branch)}`.")
        clean_up(branch, f"the refresh moved to `{branch}`")
        return finish("dry-run")

    with tempfile.NamedTemporaryFile("w", suffix=".md", delete=False, encoding="utf-8") as f:
        f.write(body)
    r = gh("pr", "create", "--repo", REPO, "--base", "main", "--head", branch,
           "--label", "no-changelog", "--title", PR_TITLE, "--body-file", f.name, check=False)
    os.unlink(f.name)
    if r.returncode == 0:
        m = re.search(r"/pull/(\d+)", r.stdout)
        new = m.group(1) if m else r.stdout.strip()
        say(f"Opened refresh PR #{new}. Close and reopen it to start its checks.")
        best_effort(lambda: clean_up(branch, f"replaced by #{new}"))
        best_effort(lambda: close_issues(f"the refresh is pull request #{new}"))
        return finish("pr")
    if not pr_denied(r.stderr):
        print(r.stderr, file=sys.stderr)
        die(f"gh pr create failed (above); the branch `{branch}` is pushed")

    warn(f"Needs action: GitHub Actions may not open pull requests here "
        f"({SETTING} is off), so the refresh is held in a tracking issue. Open the pull "
        f"request with `{pr_command(branch)}` and paste the moved-entries table into "
        f"its description. Branch: `{branch}`.")
    with tempfile.NamedTemporaryFile("w", suffix=".md", delete=False, encoding="utf-8") as f:
        f.write(issue_body(branch, summary, run_url))
    try:
        if issues:
            gh("issue", "edit", str(issues[0]), "--repo", REPO, "--body-file", f.name)
            say(f"Updated tracking issue #{issues[0]}.")
        else:
            gh("label", "create", ISSUE_LABEL, "--repo", REPO, "--color", "C5DEF5",
               "--description", "Shard weights refresh waiting for a PR (ci-weights-refresh.yml)",
               check=False)
            r = gh("issue", "create", "--repo", REPO, "--title", ISSUE_TITLE,
                   "--label", ISSUE_LABEL, "--body-file", f.name)
            say(f"Opened tracking issue {r.stdout.strip()}.")
    finally:
        os.unlink(f.name)
    def close_duplicates():
        for extra in issues[1:]:
            gh("issue", "close", str(extra), "--repo", REPO, "--comment",
               f"Duplicate of #{issues[0]}.")
    best_effort(close_duplicates)
    best_effort(lambda: clean_up(branch, f"the refresh moved to `{branch}`"))
    return finish("issue")


# --- regression-report -------------------------------------------------------

def regression_report(run_id, threshold_min=THRESHOLD_MIN, out_path=None, cache=None):
    run = gh_api(f"repos/{REPO}/actions/runs/{run_id}")
    jobs = shard_jobs(run_id)
    timed = [(s, k, n, j, job_minutes(j)) for s, k, n, j in jobs]
    timed = [x for x in timed if x[4] is not None]
    if not timed:
        print(f"run {run_id} has no finished coverage shard; nothing to report")
        output(state="none")
        return
    worst = max(m for *_, m in timed)
    print(f"run {run_id}: slowest coverage shard {worst:.1f} min "
          f"(threshold {threshold_min:.0f} min)")
    if worst <= threshold_min:
        output(state="clear" if worst < CLEAR_FRAC * threshold_min else "ok",
               worst=f"{worst:.1f}")
        return
    lines = [
        f"The per-PR coverage shards of `main` run [{run_id}]({run['html_url']}) "
        f"(`{run['head_sha'][:9]}`, {run.get('display_title', '')}) took up to "
        f"**{worst:.0f} min**, over the {threshold_min:.0f} min budget. Every PR waits "
        "for the slowest shard.", "",
        "| shard | minutes | result |", "|---|---|---|",
    ]
    lines += [f"| {s} {k}/{n} | {m:.1f} | {j['conclusion']} |"
              for s, k, n, j, m in sorted(timed, key=lambda x: -x[4])]
    tmp = cache or tempfile.mkdtemp()
    for s, k, n, j, m in sorted(timed, key=lambda x: -x[4]):
        if m <= threshold_min:
            continue
        lines += ["", f"### {s} {k}/{n}: {m:.0f} min"]
        if j["conclusion"] == "cancelled":
            lines += ["", "The job was cancelled, which is how a job killed by its "
                          "`timeout-minutes` reports."]
        try:
            log = job_log(j["id"], tmp).read_text(encoding="utf-8", errors="replace")
        except SystemExit as e:  # a log GitHub no longer serves: report the times alone
            lines += ["", f"(no log: {e})"]
            continue
        measured, slow = shard.log_timings(log.splitlines())
        weights = {shard.binary_key(b): v for b, v in shard.load_weights(s).items()}
        lines += ["", "Slowest binaries (`finished in`, against `tools/ci-test-weights-"
                      f"{s}.txt`):", ""]
        for b, secs in sorted(measured.items(), key=lambda kv: -kv[1])[:5]:
            ref = weights.get(b)
            lines.append(f"- {secs:.0f} s `{b}`" + (f" (weight {ref:.0f} s)" if ref else ""))
        if slow.secs:
            lines += ["", "Tests libtest flagged at 60 s (own time: each instant shared "
                          "among that binary's slow tests running then):", "",
                      shard.slow_lines(slow)]
    lines += [
        "", "### What to do", "",
        "1. A test above that takes minutes per PR belongs in the slow tier: add "
        "`#[cfg_attr(not(feature = \"slow-tests\"), ignore = \"slow: opt in with "
        "--features slow-tests\")]` and keep a cheap per-PR copy (fewer draws, a "
        "coarser grid, `outer_maxiter = 0`) that still catches the same defect. "
        "See AGENTS.md, \"CI time budget\".",
        "2. A binary far over its weight with no slow test unbalances the shards: "
        "the weekly `ci-weights-refresh.yml` PR fixes that, or by hand: "
        "`python3 tools/ci-time-budget.py refresh-weights --force`.",
        "",
        f"This issue is kept up to date by `ci-time-regression.yml` after each `main` "
        f"run, and closed once a run's slowest shard is under "
        f"{CLEAR_FRAC * threshold_min:.0f} min.",
    ]
    report = "\n".join(lines) + "\n"
    print(report)
    if out_path:
        Path(out_path).write_text(report, encoding="utf-8")
    output(state="regressed", worst=f"{worst:.1f}")


def main(argv):
    args = argv[1:]
    opts = {}
    pos = []
    i = 0
    while i < len(args):
        a = args[i]
        if a in ("--runs", "--summary", "--threshold-min", "--output", "--cache",
                 "--output-dir", "--result", "--run-url", "--report"):
            opts[a[2:]] = args[i + 1]
            i += 2
        elif a in ("--force", "--dry-run"):
            opts[a[2:]] = True
            i += 1
        else:
            pos.append(a)
            i += 1
    if pos[:1] == ["refresh-weights"] and len(pos) == 1:
        refresh_weights(int(opts.get("runs", 3)), opts.get("summary"), opts.get("force", False),
                        opts.get("output-dir"))
    elif pos[:1] == ["publish-refresh"] and len(pos) == 2:
        publish_refresh(pos[1], opts.get("summary"), opts.get("result", ""),
                        opts.get("run-url", ""), opts.get("dry-run", False), opts.get("report"))
    elif pos[:1] == ["regression-report"] and len(pos) == 2:
        regression_report(pos[1], float(opts.get("threshold-min", THRESHOLD_MIN)),
                          opts.get("output"), opts.get("cache"))
    else:
        die(__doc__)


if __name__ == "__main__":
    main(sys.argv)
