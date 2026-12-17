#!/usr/bin/env python3
"""Keep the per-PR coverage shards inside their time budget (#3665).

    tools/ci-time-budget.py refresh-weights [--runs N] [--summary PATH] [--force]
                                            [--output-dir DIR]
    tools/ci-time-budget.py regression-report RUN_ID [--threshold-min M] [--output PATH]

`refresh-weights` rewrites `tools/ci-test-weights-{core,endpoints}.txt` from the
coverage-shard logs of the last N (default 3) green `main` CI runs: per run, the
shards' logs are concatenated and read by `tools/ci-test-shard.py weights`, and
the N results are averaged (an entry absent from a run counts as 0). The files
are only rewritten when an entry moved by more than a noise margin, and only
from runs that contain the last commit to change the weights (a PR that gates a
slow test refreshes them). `--force` drops both conditions, for a refresh by hand. `ci-weights-refresh.yml` runs it weekly and opens a PR.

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
from datetime import datetime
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
NOISE_SECS = 60.0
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
    r = subprocess.run([GH, "api", path], capture_output=True, text=True,
                       encoding="utf-8", errors="replace")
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
        output(changed="false")
        return
    shard_plan = {"core": (6, 3), "endpoints": (4, 4)}  # ci.yml's `plan` arguments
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
    output(changed="true" if changed else "false")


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
                 "--output-dir"):
            opts[a[2:]] = args[i + 1]
            i += 2
        elif a == "--force":
            opts["force"] = True
            i += 1
        else:
            pos.append(a)
            i += 1
    if pos[:1] == ["refresh-weights"] and len(pos) == 1:
        refresh_weights(int(opts.get("runs", 3)), opts.get("summary"), opts.get("force", False),
                        opts.get("output-dir"))
    elif pos[:1] == ["regression-report"] and len(pos) == 2:
        regression_report(pos[1], float(opts.get("threshold-min", THRESHOLD_MIN)),
                          opts.get("output"), opts.get("cache"))
    else:
        die(__doc__)


if __name__ == "__main__":
    main(sys.argv)
