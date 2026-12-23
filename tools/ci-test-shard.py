#!/usr/bin/env python3
"""Split a CI test run into balanced shards (#2167, #2182).

    tools/ci-test-shard.py run SUITE K N [--lib-parts P] [--output PATH]
                           [--manifest DIR] [--list-all] -- BUILD_ARGS... [-- HARNESS...]
    tools/ci-test-shard.py invocations SUITE K N [--lib-parts P]
    tools/ci-test-shard.py plan SUITE N [--lib-parts P]
    tools/ci-test-shard.py check SUITE N DIR [--result R] [--budget-min M]
    tools/ci-test-shard.py check-nn CORE_DIR NN_DIR [--list PATH]
    tools/ci-test-shard.py weights SUITE LOG [--output PATH]
    tools/ci-test-shard.py budget SUITE LOG [--dry-run]

SUITE is `core` (`Tests + coverage (core)`: the lib and bin unit tests plus every
integration binary in the workspace) or `endpoints` (`Tests + coverage (TTE/CTMM
endpoints)`: the lib unit tests plus the feature-gated binaries listed in
`tools/ci-endpoint-tests.txt`). Each job is a matrix whose shard K of N runs
`run SUITE K N ... -- BUILD_ARGS`, and an upload job sends the N lcov files to
Codecov as one upload.

The `slow` and `slow-nn` suites are `slow-tests.yml` (#2182), and their `run` is a
plain `cargo test`, not cargo-llvm-cov. `slow` is core's target set minus the
`--exclude`d packages, plus the doc tests a bare `cargo test` also ran; `slow-nn`
is the lib unit tests plus `tools/slow-nn-tests.txt`, the binaries that gain a
test under `nn`. Their `run` writes a manifest (see `run_tests`), and the summary
job's `check` turns the shards' manifests into one verdict: a sharded run is green
only if every test target ran on exactly one shard, every binary ran every test
its own `--list` names (none filtered), every shard reported, and no test failed.
`check-nn` diffs the nn leg's `--list` of every binary against the core shards',
so a binary that gains a test under `nn` cannot be missing from the nn list.

Two units of work are scheduled:

* **Integration binaries**, whole. Splitting by binary, not by test (`cargo
  nextest --partition`), keeps the libtest harness: a `OnceLock` fixture shared by
  the tests of one binary (`fit_inputs_tests.rs`, `run_covariance_inner_scope.rs`,
  ...) is computed once per binary, not once per test.
* **The unit-test bundle** (`--lib --bins` for core, `--lib` for endpoints), split
  into P *lib parts* with libtest name filters. It is one binary per package, and
  at 900-1200 s it was the floor of whichever shard ran it. Parts 1..P-1 each run
  `-- FILTER...` (a test runs if its name CONTAINS any filter); part P, the *rest*,
  runs `-- --skip FILTER...` over every filter of the other parts. A test either
  contains one of those filters or it does not, so the parts together run every
  test at least once, whatever the weights say — a module the weights file has
  never heard of lands in the rest. Filters are file-level module paths
  (`estimation::profile::`), so the tests of one source file, and any fixture they
  share, stay in one part. Part p runs on shard p.

The integration target list comes from `cargo metadata` (core) or the endpoint
list (checked against `cargo metadata`), never from the weights file, so a new
test file is always run: with no weight it is scheduled at DEFAULT_WEIGHT. Stale
weights only unbalance the shards; they can never drop a test.

`run` executes every cargo-llvm-cov invocation of the shard with `--no-report`, which
builds the binaries and queues them; `ci-test-runner.py` then runs the queue, one process
per CPU, and a last call writes the lcov file with `--no-run`. Both halves of that matter, and both
were measured (cargo-llvm-cov 0.8): an invocation WITHOUT `--no-report` deletes
the profiles of the invocations before it, and the `report` subcommand takes no
`--workspace`, so it silently drops every `crates/*` source from the report.
`--no-run --workspace` reads all accumulated profiles across the workspace.

The time budget (#3665, AGENTS.md "CI time budget"): `run` times every test that
libtest flags as running for over 60 s and lists it in the job summary. A test
over BUDGET_LIMIT fails the shard, unless the runner as a whole ran that much
slower than the weights (`runner_slowdown`) or the test is listed, with a reason,
in `tools/ci-test-budget-allow.txt`. `CI_TEST_BUDGET=dry-run` reports what would
fail without failing; `budget SUITE LOG` applies the same rule to a downloaded log.
"""

import json
import os
import re
import subprocess
import sys
import tempfile
import time
from datetime import date
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
ENDPOINT_TESTS = ROOT / "tools" / "ci-endpoint-tests.txt"
# Seconds assumed for a binary the weights file does not name. Most binaries
# take a few seconds; a new heavy one is caught at the next `weights` refresh.
DEFAULT_WEIGHT = 3.0
# Extra compile a shard pays for linking the lib unit-test harness, on top of the
# rlib and integration binaries every shard builds. Measured on #2168's run
# 39331279992: core 1/4 (lib harness + small binaries) compiled in 9m56s, the
# integration-only shards in 3m34s-5m13s.
LIB_HARNESS_COMPILE = 300.0
UNIT = "<unit>"  # the whole unit-test bundle's wall time
OWN_UNIT = "ferx_model[unit]"  # the bundle of a suite's `own` shard, kept out of UNIT
LIB = "lib:"  # prefix of a per-module unit-test weight (summed test seconds)
TEST = "test:"  # prefix of one unit test's seconds, which order `ci-test-runner.py`'s queue
TEST_WEIGHT_MIN = 10.0
RUNNER = ROOT / "tools" / "ci-test-runner.py"
SLOW_NN_TESTS = ROOT / "tools" / "slow-nn-tests.txt"
SUITES = {
    # The engine crates' unit tests run in `endpoints` only: its features are a superset,
    # and all but five of them ran in both suites (41-68 of its 46-73 min of test time).
    # `harness`: leaving ferx-core out drops its dev-dependency features, so cargo builds the
    # engine a second time for the shard's integration binaries (150 s).
    "core": {"unit": ["--exclude", "ferx-core", "--exclude", "ferx-model", "--lib", "--bins"],
             "harness": 150.0},
    # `own`: ferx-model's unit tests get the last shard to themselves. Their harness is the
    # longest compile of the build (206 of 325 s) for 2 min of tests, and that shard
    # needs no ferx-core at all.
    "endpoints": {"unit": ["-p", "ferx-core", "--lib"], "own": ["-p", "ferx-model", "--lib"],
                  "harness": 120.0},
    # `doc`: a bare `cargo test` also runs the doc tests, and `--doc` cannot share
    # an invocation with `--lib`. `exclude`: the packages the workflow's build args
    # `--exclude`; `run` refuses build args that disagree, so the target set the
    # planner schedules is the one cargo builds.
    "slow": {"unit": ["--lib", "--bins"], "doc": True, "exclude": ["docs-lint", "patterns-lint"]},
    "slow-nn": {"unit": ["--lib"], "exclude": ["docs-lint", "patterns-lint"]},
}
TEST_SUITES = ("slow", "slow-nn")  # `run` is plain `cargo test` + a manifest
# The cargo that `run` invokes; overridable so the guard test can record the calls.
CARGO = os.environ.get("CI_TEST_SHARD_CARGO", "cargo")
# The per-test time budget of the fast tier (#3665). libtest itself flags a test at
# BUDGET_WARN; one over BUDGET_LIMIT seconds of its own time (`SlowTests.alone`),
# after allowing for the runner's own slowdown, fails its shard. The same tests have
# run 3.6x apart on two runners, hence the slowdown allowance; and the same test on
# the same commit read 135 s and 318 s of its own time on two equally fast runners
# (`a_kink_kind_is_refused_where_curvature_is_read`, waiting with three siblings of
# `eta_density_fit` on one pool), hence a limit about twice the worst per-PR test.
# The tests the #3665 regression added read 2542-6094 s (`every_copula_family_fits`).
BUDGET_WARN = 60.0
BUDGET_LIMIT = 600.0
BUDGET_ALLOW = Path(os.environ.get("CI_TEST_BUDGET_ALLOW",
                                   ROOT / "tools" / "ci-test-budget-allow.txt"))
# A binary weighed at less than this says little about the runner's speed.
SLOWDOWN_MIN_WEIGHT = 20.0
# The largest runner slowdown allowed for: the widest spread measured (#3665).
SLOWDOWN_MAX = 3.6
GATE_RECIPE = ('add #[cfg_attr(not(feature = "slow-tests"), ignore = "slow: opt in with '
               '--features slow-tests")] and keep a cheap per-PR copy (AGENTS.md, '
               '"CI time budget"), or list it with a reason in '
               'tools/ci-test-budget-allow.txt')


def die(msg):
    sys.exit(f"ci-test-shard: {msg}")


def weights_path(suite):
    return ROOT / "tools" / f"ci-test-weights-{suite}.txt"


_META = []


def workspace_packages():
    if not _META:
        _META.append(json.loads(
            subprocess.run(
                ["cargo", "metadata", "--no-deps", "--format-version", "1"],
                cwd=ROOT, check=True, capture_output=True, text=True,
            ).stdout
        )["packages"])
    return _META[0]


def workspace_test_targets(exclude=()):
    """Integration-test target names across the workspace (unique, checked)."""
    names = [
        t["name"]
        for p in workspace_packages()
        if p["name"] not in exclude
        for t in p["targets"]
        if "test" in t["kind"] and t.get("test", True)
    ]
    dups = sorted({n for n in names if names.count(n) > 1})
    if dups:
        # `--workspace --test NAME` would select the target in every package.
        die(f"test target names are not unique: {dups}")
    return sorted(names)


def read_list(path):
    out = []
    for line in path.read_text().splitlines():
        line = line.split("#", 1)[0].strip()
        if line:
            out.append(line)
    return out


def test_targets(suite):
    every = workspace_test_targets(SUITES[suite].get("exclude", ()))
    if suite in ("core", "slow"):
        return every
    path = SLOW_NN_TESTS if suite == "slow-nn" else ENDPOINT_TESTS
    listed = read_list(path)
    unknown = sorted(set(listed) - set(every))
    if unknown:
        die(f"{path.name} names test targets that do not exist: {unknown}")
    if len(set(listed)) != len(listed):
        die(f"{path.name} lists a target twice")
    return sorted(listed)


def binary_key(name):
    """A target name as the manifest spells its binary (`-` -> `_`, as rustc does)."""
    return name.replace("-", "_")


def expected_binaries(suite):
    """Every binary a full run of SUITE must report, keyed as `run` keys them:
    `<name>[unit]` for a lib or bin unit-test bundle, `doctest:<lib>` for the doc
    tests, the bare name for an integration binary. From `cargo metadata`, not
    from the planner, so `check` does not agree with the planner by construction."""
    spec = SUITES[suite]
    unit = spec["unit"]
    out = set()
    for p in workspace_packages():
        if p["name"] in spec.get("exclude", ()):
            continue
        for t in p["targets"]:
            kinds = t["kind"]
            lib = any(k in ("lib", "rlib", "dylib", "proc-macro") for k in kinds)
            if lib and t.get("test", True):
                out.add(f"{binary_key(t['name'])}[unit]")
            if lib and spec.get("doc") and t.get("doctest", True):
                out.add(f"doctest:{binary_key(t['name'])}")
            if "bin" in kinds and "--bins" in unit and t.get("test", True):
                out.add(f"{binary_key(t['name'])}[unit]")
    out.update(binary_key(t) for t in test_targets(suite))
    return sorted(out)


def read_weights(path):
    w = {}
    if Path(path).exists():
        for line in read_list(Path(path)):
            secs, name = line.split()
            w[name] = float(secs)
    return w


def load_weights(suite):
    return read_weights(weights_path(suite))


def lpt(items, bins, load):
    """Longest-processing-time-first; deterministic for fixed inputs."""
    out = [[] for _ in range(bins)]
    for name, secs in sorted(items, key=lambda kv: (-kv[1], kv[0])):
        k = min(range(bins), key=lambda i: (load[i], i))
        out[k].append(name)
        load[k] += secs
    return out


ROOT_TESTS = "-"  # `lib:-`: unit tests at a crate root, never named by a filter


def lib_groups(w):
    """`(filter, seconds)` per file-level module in the weights, nested and
    overlapping modules folded into the outermost one.

    libtest's filter is a SUBSTRING match, so `api::` also selects
    `api::levels::tests::x`, and `estimation::run_covariance::` every module
    below it. Two such modules in different parts would run the inner one twice,
    so a module whose `path::` contains another's is weighed with that one."""
    mods = {k[len(LIB):]: v for k, v in w.items() if k.startswith(LIB)}
    mods.pop(ROOT_TESTS, None)
    # A weights file written before `module_of` mapped a root `tests::x` to ROOT_TESTS.
    mods.pop("tests", None)
    groups = {}
    for m, secs in mods.items():
        owners = [a for a in mods if f"{a}::" in f"{m}::"]
        root = min(owners, key=lambda a: (len(a), a))
        groups[root] = groups.get(root, 0.0) + secs
    return [(f"{g}::", v) for g, v in groups.items()]


def lib_parts(w, p):
    """P lists of module filters; the LAST is the rest and is always empty here —
    it runs `--skip` over the union of the others."""
    if p == 1:
        return [[]]
    groups = lib_groups(w)
    if len(groups) < p - 1:
        die(f"--lib-parts {p} needs per-module unit-test weights (`lib:` lines) "
            f"for at least {p - 1} modules; refresh the weights file")
    # The rest takes its share as part P; the modules LPT puts there are simply
    # not named, so they (and every module the weights do not know) run as rest.
    parts = lpt(groups, p, [0.0] * p)
    named = [sorted(x) for x in parts[: p - 1]]
    if any(not x for x in named):
        die(f"--lib-parts {p}: a filtered part came out empty, which would run "
            f"EVERY unit test; use fewer parts")
    return named + [[]]


def part_seconds(w, filters_by_part):
    """Predicted wall seconds of each lib part: the unit bundle's measured wall
    time, shared in proportion to the summed test seconds of each part."""
    total = sum(v for k, v in w.items() if k.startswith(LIB))
    unit = w.get(UNIT, DEFAULT_WEIGHT)
    if not total:
        return [unit] + [0.0] * (len(filters_by_part) - 1)
    groups = dict(lib_groups(w))
    named = [sum(groups[f] for f in fs) for fs in filters_by_part[:-1]]
    shares = named + [total - sum(named)]
    return [unit * s / total for s in shares]


def shared_shards(suite, n):
    """How many shards the lib parts and binaries share: all but an `own` one."""
    return n - 1 if "own" in SUITES[suite] and n > 1 else n


def plan(suite, n, p):
    if not 1 <= p <= shared_shards(suite, n):
        die(f"--lib-parts {p} is outside 1..{shared_shards(suite, n)}")
    w = load_weights(suite)
    filters = lib_parts(w, p)
    secs = part_seconds(w, filters)
    load = [0.0] * n
    for i in range(p):
        load[i] = secs[i] + SUITES[suite].get("harness", LIB_HARNESS_COMPILE)
    targets = [(t, w.get(t, DEFAULT_WEIGHT)) for t in test_targets(suite)]
    shared = load[:shared_shards(suite, n)]
    binaries = lpt(targets, len(shared), shared)
    load[:len(shared)] = shared
    if "own" in SUITES[suite]:
        load[n - 1] += w.get(OWN_UNIT, DEFAULT_WEIGHT) + SUITES[suite]["harness"]
        binaries += [[]] * (n - len(shared))
    return filters, binaries, load


def invocations(suite, k, n, p):
    """The cargo target/filter arguments of each invocation shard K runs."""
    if not 1 <= k <= n:
        die(f"shard {k} is outside 1..{n}")
    filters, binaries, _ = plan(suite, n, p)
    out = []
    if k <= p:
        unit = list(SUITES[suite]["unit"])
        if p == 1:
            out.append(unit)
        elif k < p:
            out.append(unit + ["--"] + filters[k - 1])
        else:
            rest = sorted(f for fs in filters[:-1] for f in fs)
            out.append(unit + ["--"] + [a for f in rest for a in ("--skip", f)])
    if k == n and "own" in SUITES[suite]:
        out.append(list(SUITES[suite]["own"]))
    if k == 1 and SUITES[suite].get("doc"):
        out.append(["--doc"])
    tests = [a for t in binaries[k - 1] for a in ("--test", t)]
    if tests:
        out.append(tests)
    if not out:
        die(f"shard {k}/{n} of {suite} has nothing to run; use fewer shards")
    return out


def split_build(rest):
    """`--`-separated cargo build args from `run`'s own options."""
    if "--" not in rest:
        die("run: pass the cargo build arguments after `--`")
    i = rest.index("--")
    return rest[:i], rest[i + 1:]


ENGINE_CRATES = ["-p", "ferx-core", "-p", "ferx-model"]
ENGINE_UNITS = ("ferx_core[unit]", OWN_UNIT)


def with_engine_crates(build):
    """BUILD selecting both engine crates when it selects no package itself.

    Since #3041 the model layer is its own crate, `ferx-model`. A root-only
    `cargo test` builds it as a dependency but never runs its unit tests, and the
    endpoints job's build args select nothing (the workflow file pins them). So
    the selection lives here: args that name a package (`-p`, `--workspace`) are
    kept as written."""
    selects = any(a in ("-p", "--package", "--workspace") or a.startswith("--package=") for a in build)
    return list(build) if selects else ENGINE_CRATES + list(build)


def run(suite, k, n, p, output, build):
    """Every invocation with `--no-report` (one without it deletes the profiles
    of the ones before), then one `--no-run --workspace` report. Keeps going
    after a failing invocation, like `--no-fail-fast` within one, and exits
    non-zero if any failed.

    The log is folded into `::group::` sections (build, tests, report: cargo's
    `Finished` line ends a build), each phase is timed, and `drift_warnings`
    holds every binary's `finished in` against its weight. The phase times and
    the runner's CPUs go to the job summary, so a slow shard says whether it was
    the build, the tests, or the machine."""
    own_build, build = build, with_engine_crates(build)
    measured = {}  # binary key -> seconds, from its `test result:` line
    slow = SlowTests()
    phases = {"build": 0.0, "tests": 0.0, "report": 0.0}
    failed = []
    invs = invocations(suite, k, n, p)
    tmp = tempfile.TemporaryDirectory()
    queue = Path(tmp.name) / "queue"
    queue.touch()
    env, queued, ran = runner_env(queue), [], []
    for i, inv in enumerate(invs, 1):
        if "--" in inv:
            j = inv.index("--")
            targets, harness = inv[:j], inv[j:]
        else:
            targets, harness = inv, []
        # An invocation that names its crate builds that one only.
        sel = own_build if "-p" in targets else build
        cmd = [CARGO, "llvm-cov", "--no-report", "--no-fail-fast", *sel, *targets, *harness]
        if timed_phases(cmd, f"invocation {i}/{len(invs)}", phases, measured, slow, env,
                        started=queued) != 0:
            failed.append(" ".join(targets))
    if timed_phases([sys.executable, str(RUNNER), "drain", str(queue)],
                    f"{len(queued)} binaries", phases, measured, slow, first="tests",
                    started=ran) != 0:
        failed.append("tests")
    if sorted(ran) != sorted(queued):
        failed.append(f"cargo started {len(queued)} binaries, the queue ran {len(ran)}")
    cmd = [CARGO, "llvm-cov", "--no-run", *build, "--lcov", "--output-path", output]
    print("::group::report: lcov export", flush=True)
    t0 = time.monotonic()
    print("+ " + " ".join(cmd), flush=True)
    if subprocess.run(cmd, cwd=ROOT).returncode != 0:
        failed.append("report")
    phases["report"] = time.monotonic() - t0
    print("::endgroup::", flush=True)
    drift = drift_warnings(suite, k, n, p, measured)
    dry = os.environ.get("CI_TEST_BUDGET") == "dry-run"
    slowdown = runner_slowdown(load_weights(suite), measured, slow.binaries_over(BUDGET_LIMIT))
    over = budget_verdict(slow, slowdown, read_allow(), dry)
    shard_summary(suite, k, n, p, phases, drift, slow, slowdown)
    if over and not dry:
        failed.append(f"time budget: {len(over)} test(s) over {BUDGET_LIMIT:.0f} s")
    if failed:
        die(f"shard {k}/{n} of {suite}: failed: {failed}")


FINISHED = re.compile(r"^\s*Finished `")
FINISHED_IN = re.compile(r"^test result: .* finished in ([\d.]+)s")
SLOW_NOTICE = re.compile(r"^test (\S+) has been running for over 60 seconds")
OUTCOME_TIME = re.compile(r"^test (\S+) \.\.\. (?:ok|FAILED|ignored)\b(?:.*<([\d.]+)s>)?")


class SlowTests:
    """Each test over BUDGET_WARN, keyed `(binary, test)`: `secs` its wall
    seconds, `spans` its `(start, end)` on the clock `feed` was given.

    libtest prints `test X has been running for over 60 seconds` once, 60 s after X
    started, so X ran from `notice - 60` to its outcome line; a `--report-time`
    suffix (`<1.234s>`) gives the length directly. `feed` takes the time a line was
    read: `time.monotonic()` in `run`, the log's stamp in `budget`."""

    def __init__(self):
        self.notice = {}
        self.secs = {}
        self.spans = {}
        self.exact = set()  # tests that reported their own seconds: alone on their CPU

    def feed(self, t, binary, line):
        m = SLOW_NOTICE.match(line)
        if m:
            self.notice[(binary, m.group(1))] = t
            return
        m = OUTCOME_TIME.match(line)
        if not m:
            return
        key = (binary, m.group(1))
        notice = self.notice.pop(key, None)
        if m.group(2) is not None:
            secs = float(m.group(2))
            self.exact.add(key)
        elif notice is not None:
            secs = BUDGET_WARN + max(t - notice, 0.0)
        else:
            return
        if secs >= BUDGET_WARN:
            self.secs[key] = secs
            self.spans[key] = (t - secs, t)

    def alone(self):
        """Seconds charged to each test: its span, each instant shared equally
        among the slow tests of its binary running then. libtest runs several
        tests at once and they share the fit pool, so a cheap test that waits
        behind a heavy one reads as slow on the wall clock (#3665: four
        `eta_density_fit` tests, 0.06-2.5 s alone, each read ~6 min); the sum
        over a binary is the time any of them was running."""
        out = {}
        for key, (a, b) in self.spans.items():
            if key in self.exact:
                out[key] = b - a
                continue
            cuts = sorted({x for (bin_, _), span in self.spans.items() if bin_ == key[0]
                           for x in span if a <= x <= b})
            share = 0.0
            for lo, hi in zip(cuts, cuts[1:]):
                n = sum(1 for (bin_, _), (s, e) in self.spans.items()
                        if bin_ == key[0] and s <= lo and e >= hi)
                share += (hi - lo) / max(n, 1)
            out[key] = share
        return out

    def binaries_over(self, limit):
        return {b for (b, _), s in self.alone().items() if s > limit}


def slow_lines(slow):
    """One markdown line per test over BUDGET_WARN, slowest first."""
    alone = slow.alone()
    return "\n".join(
        f"- {alone[key]:.0f} s own, {secs:.0f} s wall: `{key[1]}` ({key[0]})"
        for key, secs in sorted(slow.secs.items(), key=lambda kv: (-alone[kv[0]], kv[0])))


def runner_slowdown(w, measured, exclude=()):
    """How much slower than its weights this runner ran: the median of measured /
    weight over the shard's integration binaries weighed at SLOWDOWN_MIN_WEIGHT or
    more, other than `exclude` (the binaries whose own test is in question).
    Clamped to [1, SLOWDOWN_MAX]; 1 with fewer than two such binaries."""
    keyed = {binary_key(b): s for b, s in w.items()}
    ratios = sorted(
        secs / keyed[b] for b, secs in measured.items()
        if b not in exclude and not b.endswith("[unit]")
        and keyed.get(b, 0.0) >= SLOWDOWN_MIN_WEIGHT
    )
    if len(ratios) < 2:
        return 1.0
    mid = len(ratios) // 2
    med = ratios[mid] if len(ratios) % 2 else (ratios[mid - 1] + ratios[mid]) / 2
    return min(max(med, 1.0), SLOWDOWN_MAX)


def read_allow(path=None):
    """`{test: reason}` from the budget allowlist: one `TEST_NAME  # reason` per
    line, TEST_NAME as libtest prints it. An entry without a reason is refused."""
    path = Path(path or BUDGET_ALLOW)
    out = {}
    if not path.exists():
        return out
    for line in path.read_text().splitlines():
        if not line.strip() or line.lstrip().startswith("#"):
            continue
        name, _, reason = line.partition("#")
        if not reason.strip():
            die(f"{path.name}: `{name.strip()}` needs a reason after `#`")
        out[name.strip()] = reason.strip()
    return out


def budget_verdict(slow, slowdown, allow, dry=False):
    """The tests over the budget: charged over BUDGET_LIMIT seconds (`alone`)
    after dividing out the runner's slowdown, and not allowlisted. Each is an
    `::error::` naming the test, its time and the fix (a `::warning::` under
    `dry`)."""
    over = []
    alone = slow.alone()
    for (b, t), secs in sorted(alone.items(), key=lambda kv: -kv[1]):
        if secs / slowdown <= BUDGET_LIMIT:
            continue
        if t in allow:
            print(f"budget: {t} took {secs:.0f} s, allowlisted ({allow[t]})", flush=True)
            continue
        over.append((b, t, secs))
        lead = "(dry run, would fail) " if dry else ""
        gh("warning" if dry else "error",
           f"{lead}{t} ({b}) took {secs:.0f} s of its own ({slow.secs[(b, t)]:.0f} s wall), "
           f"over the {BUDGET_LIMIT:.0f} s limit for a per-PR test (this runner ran "
           f"{slowdown:.1f}x its weights). Move it to the slow tier: {GATE_RECIPE}")
    return over


def timed_phases(cmd, label, phases, measured, slow=None, env=None, first="build", started=None):
    """`cmd` streamed into a `build` group up to cargo's `Finished` line and a
    `tests` group after it (from the start, with `first="tests"`), adding each phase's seconds to `phases`, each
    binary's `finished in` seconds to `measured` and each test over a minute to
    `slow`, and each binary started to `started`. Returns the exit status."""
    cur = [None]
    t = [time.monotonic(), first]
    print(f"::group::{first}: {label}", flush=True)

    def on_line(line):
        if t[1] == "build" and FINISHED.match(line):
            now = time.monotonic()
            phases["build"] += now - t[0]
            t[0], t[1] = now, "tests"
            print(f"::endgroup::\n::group::tests: {label}", flush=True)
            return
        b = binary_of(line)
        if b is not None:
            cur[0] = b
            if started is not None:
                started.append(b)
            return
        if slow is not None:
            slow.feed(time.monotonic(), cur[0], line)
        m = FINISHED_IN.match(line)
        if m and cur[0] is not None:
            measured[cur[0]] = measured.get(cur[0], 0.0) + float(m.group(1))
            cur[0] = None

    status = stream(cmd, on_line, env)
    phases[t[1]] += time.monotonic() - t[0]
    print("::endgroup::", flush=True)
    return status


def outgrew(secs, weight):
    """A binary that took over three times its weight plus two minutes: the
    weights file no longer describes it (#3665)."""
    return secs > 3 * weight + 120


def drift_warnings(suite, k, n, p, measured):
    """A `::warning::` per binary of this shard that `outgrew` its weight (the
    unit tests against their lib part's planned share). Returns the lines, for
    the job summary. A warning, not a failure: stale weights only unbalance the
    shards."""
    w = load_weights(suite)
    filters, binaries, _ = plan(suite, n, p)
    out = []
    for t in binaries[k - 1]:
        secs, ref = measured.get(binary_key(t)), w.get(t, DEFAULT_WEIGHT)
        if secs is not None and outgrew(secs, ref):
            out.append(f"{t} took {secs:.0f} s, over 3x its {ref:.0f} s weight + 120 s")
    if k <= p:
        unit = sum(s for b, s in measured.items() if b.endswith("[unit]") and b != OWN_UNIT)
        ref = part_seconds(w, filters)[k - 1]
        if outgrew(unit, ref):
            out.append(f"the unit tests (lib part {k}/{p}) took {unit:.0f} s, over 3x "
                       f"their planned {ref:.0f} s + 120 s")
    for line in out:
        gh("warning", f"{line} — refresh {weights_path(suite).relative_to(ROOT)} "
                      f"(tools/ci-test-shard.py weights {suite} LOG)")
    return out


def cpu_model():
    try:
        for line in Path("/proc/cpuinfo").read_text().splitlines():
            if line.startswith("model name"):
                return line.split(":", 1)[1].strip()
    except OSError:
        pass
    return "?"


def shard_summary(suite, k, n, p, phases, drift, slow=None, slowdown=1.0):
    """The shard's phase times, its planned test seconds, its runner and its
    tests over BUDGET_WARN, printed and appended to the job summary."""
    _, _, load = plan(suite, n, p)
    planned = load[k - 1] - (SUITES[suite].get("harness", LIB_HARNESS_COMPILE) if k <= p else 0.0)
    lines = [
        f"### {suite} shard {k}/{n}",
        "",
        f"Runner: {os.cpu_count()} CPUs, {cpu_model()}",
        "",
        "| build (s) | tests (s) | planned tests (s) | report (s) |",
        "|---|---|---|---|",
        f"| {phases['build']:.0f} | {phases['tests']:.0f} | {planned:.0f} | "
        f"{phases['report']:.0f} |",
    ]
    lines += [""] + [f"- weight drift: {d}" for d in drift] if drift else []
    if slow is not None and slow.secs:
        lines += ["", f"Tests over {BUDGET_WARN:.0f} s (the limit is {BUDGET_LIMIT:.0f} s of "
                      f"a test's own time after this runner's {slowdown:.1f}x slowdown; "
                      f"AGENTS.md, \"CI time budget\"):", "", slow_lines(slow)]
    report = "\n".join(lines) + "\n"
    print(report, flush=True)
    if os.environ.get("GITHUB_STEP_SUMMARY"):
        with open(os.environ["GITHUB_STEP_SUMMARY"], "a") as f:
            f.write(report + "\n")


ANSI = re.compile(r"(?:\x1b|\^\[)\[[0-9;]*[A-Za-z]")
RUNNING = re.compile(r"^\s*Running (unittests )?\S+ \((.+)\)\s*$")
DOC_TESTS = re.compile(r"^\s*Doc-tests (\S+)\s*$")
LISTED = re.compile(r"^(.+): test$")
OUTCOME = re.compile(r"^test (.+?) \.\.\. (ok|FAILED|ignored)\b")
RESULT = re.compile(
    r"^test result: \w+\. (\d+) passed; (\d+) failed; (\d+) ignored; \d+ measured; "
    r"(\d+) filtered out; finished in ([\d.]+)s"
)


def binary_of(line):
    """The manifest key of the binary a cargo `Running` / `Doc-tests` line starts,
    or None. `target/.../ferx_core-<16 hex>` -> `ferx_core[unit]` for a unit-test
    bundle, `cli_ferx-<hash>` -> `cli_ferx`, `Doc-tests ferx_core` -> `doctest:ferx_core`."""
    m = RUNNING.match(line)
    if m:
        stem = re.sub(r"-[0-9a-f]{16}$", "", Path(m.group(2)).name)
        return binary_key(stem) + ("[unit]" if m.group(1) else "")
    m = DOC_TESTS.match(line)
    if m:
        return f"doctest:{binary_key(m.group(1))}"
    return None


class Manifest:
    """`manifest.tsv`, one tab-separated record per line, written as it goes so a
    shard killed by its timeout still leaves what it saw. Records:

        M key value               shard facts (suite, k, n, status, elapsed, done)
        E binary                  a binary a full run of the suite must report
        B binary                  `--list` of this shard's invocations saw it
        L binary test             ... and it lists this test
        I binary test             ... and `--list --ignored` lists this test
        XB / XL / XI              the same for `--list-all` (every binary of `slow`)
        S binary passed failed ignored filtered seconds   its `test result:` line
        R binary test outcome     one `test ... ok|FAILED|ignored` line
    """

    def __init__(self, directory):
        Path(directory).mkdir(parents=True, exist_ok=True)
        self.f = open(Path(directory) / "manifest.tsv", "w")

    def row(self, *cols):
        self.f.write("\t".join(str(c) for c in cols) + "\n")
        self.f.flush()


def read_manifest(path):
    rows = []
    for line in Path(path).read_text().splitlines():
        if line:
            rows.append(line.split("\t"))
    return rows


def runner_env(queue):
    """The environment of a coverage run: cargo hands each test binary to
    `ci-test-runner.py`, which only appends it to `queue` for `run` to drain."""
    host = next(line.split()[1] for line in subprocess.run(
        ["rustc", "-vV"], stdout=subprocess.PIPE, text=True, check=True
    ).stdout.splitlines() if line.startswith("host:"))
    var = f"CARGO_TARGET_{host.upper().replace('-', '_')}_RUNNER"
    return dict(os.environ, CI_TEST_QUEUE=str(queue), **{var: f"{sys.executable} {RUNNER}"})


def stream(cmd, on_line, env=None):
    """Run `cmd` with stderr merged into stdout — one pipe, so cargo's `Running`
    line always precedes the output of the binary it starts — echoing every line
    to the log. Returns the exit status."""
    print("+ " + " ".join(cmd), flush=True)
    proc = subprocess.Popen(
        cmd, cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
        text=True, errors="replace", bufsize=1, env=env,
    )
    for raw in proc.stdout:
        sys.stdout.write(raw)
        sys.stdout.flush()
        on_line(ANSI.sub("", raw.rstrip("\n")))
    return proc.wait()


def build_excludes(build):
    out = set()
    for i, a in enumerate(build):
        if a == "--exclude" and i + 1 < len(build):
            out.add(build[i + 1])
        elif a.startswith("--exclude="):
            out.add(a.split("=", 1)[1])
    return out


def list_phase(man, prefix, invs, build):
    """`--list` and `--list --ignored` of each invocation: what the binaries
    themselves say they hold, the oracle `check` holds the run against."""
    failed = []
    for inv in invs:
        for tag, harness in (("L", ["--list"]), ("I", ["--list", "--ignored"])):
            cur = [None]

            def on_line(line, tag=tag, cur=cur):
                b = binary_of(line)
                if b is not None:
                    cur[0] = b
                    if tag == "L":
                        man.row(prefix + "B", b)
                    return
                m = LISTED.match(line)
                if m and cur[0] is not None:
                    man.row(prefix + tag, cur[0], m.group(1))

            if stream([CARGO, "test", *build, *inv, "--", *harness], on_line) != 0:
                failed.append(f"--list {' '.join(inv)}")
    return failed


def test_build(suite, p, build):
    """`run_tests`' build args, checked against the suite: `(build, extra)`, where
    `extra` is what follows a second `--` (the harness args, e.g. `--nocapture`)."""
    if p != 1:
        die(f"{suite}: run with --lib-parts 1 — a filtered lib part cannot be "
            f"checked against the binary's own --list")
    if "--" in build:
        i = build.index("--")
        build, extra = build[:i], build[i + 1:]
    else:
        extra = []
    if "--workspace" not in build:
        die(f"{suite}: the build args must include --workspace")
    want = set(SUITES[suite]["exclude"])
    if build_excludes(build) != want:
        die(f"{suite}: the build args --exclude {sorted(build_excludes(build))}, but the "
            f"suite's target set excludes {sorted(want)}; change both together")
    if "--no-fail-fast" not in build:
        build = ["--no-fail-fast", *build]
    return build, extra


def run_phase(man, invs, build, extra):
    """Each invocation run with plain `cargo test`: an `R` row per test outcome and
    an `S` row per `test result:` line. Returns the invocations that failed."""
    failed = []
    for inv in invs:
        cur = [None]

        def on_line(line, cur=cur):
            b = binary_of(line)
            if b is not None:
                cur[0] = b
                return
            if cur[0] is None:
                return
            m = OUTCOME.match(line)
            if m:
                man.row("R", cur[0], m.group(1), m.group(2))
                return
            m = RESULT.match(line)
            if m:
                man.row("S", cur[0], *m.groups())
                cur[0] = None

        if "--" in inv:
            i = inv.index("--")
            targets, harness = inv[:i], inv[i + 1:]
        else:
            targets, harness = inv, []
        tail = ["--", *harness, *extra] if harness or extra else []
        if stream([CARGO, "test", *build, *targets, *tail], on_line) != 0:
            failed.append(" ".join(targets))
    return failed


def run_tests(suite, k, n, p, directory, list_all, build):
    """Plain `cargo test` for the `slow*` suites, writing `DIR/manifest.tsv`.

    Every invocation is first listed (`--list`, `--list --ignored`), then run with
    `--no-fail-fast`; a failing invocation does not stop the later ones, and the
    shard exits non-zero if any failed. `--list-all` also lists every binary of the
    `slow` suite, for `check-nn`. Lib parts are libtest filters, which `--list`
    honours, so a filtered part could never be held against its own `--list`:
    these suites run `--lib-parts 1` only."""
    build, extra = test_build(suite, p, build)
    invs = invocations(suite, k, n, p)
    man = Manifest(directory)
    t0 = time.monotonic()
    for key, val in (("suite", suite), ("k", k), ("n", n)):
        man.row("M", key, val)
    for b in expected_binaries(suite):
        man.row("E", b)
    failed = []
    status = "interrupted"
    try:
        failed += list_phase(man, "", invs, build)
        if list_all:
            failed += list_phase(man, "X", invocations("slow", 1, 1, 1), build)
        man.row("M", "list_secs", f"{time.monotonic() - t0:.0f}")
        t1 = time.monotonic()
        failed += run_phase(man, invs, build, extra)
        man.row("M", "test_secs", f"{time.monotonic() - t1:.0f}")
        status = "failed" if failed else "ok"
    finally:
        man.row("M", "elapsed", f"{time.monotonic() - t0:.0f}")
        man.row("M", "status", status)
        man.row("M", "done", "1")
    if failed:
        die(f"shard {k}/{n} of {suite}: failed: {failed}")


class Shard:
    def __init__(self, rows, where):
        self.where = where
        self.meta = {}
        self.expected = set()
        self.lists = {}  # prefix -> {binary: (listed set, ignored set)}
        self.summary = {}  # binary -> list of (passed, failed, ignored, filtered, secs)
        self.failed = {}  # binary -> [test]
        self.outcomes = {}  # binary -> number of `test ... ok|FAILED|ignored` lines
        for r in rows:
            self.add(r)

    def add(self, r):
        t = r[0]
        if t == "M":
            self.meta[r[1]] = r[2]
        elif t == "E":
            self.expected.add(r[1])
        elif t in ("B", "XB"):
            self.lists.setdefault(t[:-1], {}).setdefault(r[1], (set(), set()))
        elif t in ("L", "I", "XL", "XI"):
            lst, ign = self.lists.setdefault(t[:-1], {}).setdefault(r[1], (set(), set()))
            (lst if t[-1] == "L" else ign).add(r[2])
        elif t == "S":
            self.summary.setdefault(r[1], []).append(
                tuple(int(x) for x in r[2:6]) + (float(r[6]),))
        elif t == "R":
            self.outcomes[r[1]] = self.outcomes.get(r[1], 0) + 1
            if r[3] == "FAILED":
                self.failed.setdefault(r[1], []).append(r[2])


def load_shards(directory):
    found = sorted(Path(directory).rglob("manifest.tsv"))
    return [Shard(read_manifest(f), f) for f in found]


def gh(level, msg):
    print(f"::{level}::{msg}", flush=True)


def shard_errors(suite, n, all_shards, result):
    """`(shards by k, errors)`: the shard jobs' result, foreign or duplicate
    manifests, missing shards, and shards that did not finish or did not pass."""
    errors = []
    if result is not None and result != "success":
        why = (" (a job killed by timeout-minutes reports as cancelled)"
               if result == "cancelled" else "")
        errors.append(f"the {suite} shard jobs ended '{result}'{why} — see the shard logs")
    shards = {}
    for s in all_shards:
        if s.meta.get("suite") != suite or s.meta.get("n") != str(n):
            errors.append(f"{s.where}: a manifest of suite {s.meta.get('suite')} "
                          f"N={s.meta.get('n')}, not {suite} N={n}")
            continue
        k = int(s.meta["k"])
        if k in shards:
            errors.append(f"two manifests for shard {k}/{n}")
        shards[k] = s
    missing = sorted(set(range(1, n + 1)) - set(shards))
    if missing:
        errors.append(f"no manifest from shard(s) {missing} of {n} — the job never "
                      f"ran its tests, or never uploaded what it saw")
    for k, s in sorted(shards.items()):
        if s.meta.get("done") != "1":
            errors.append(f"shard {k}/{n} never finished writing its manifest "
                          f"(killed at the job's timeout?)")
        elif s.meta.get("status") != "ok":
            errors.append(f"shard {k}/{n} ended '{s.meta.get('status')}'")
    return shards, errors


def placement_errors(suite, shards):
    """`(binary -> shards that ran it, errors)`: every expected binary on exactly
    one shard, and no binary outside the suite."""
    errors = []
    expected = set().union(*(s.expected for s in shards.values())) if shards else set()
    where = {}
    for k, s in sorted(shards.items()):
        for b in s.lists.get("", {}):
            where.setdefault(b, []).append(k)
    for b in sorted(expected - set(where)):
        errors.append(f"{b}: no shard ran this test target")
    for b, ks in sorted(where.items()):
        if len(ks) > 1:
            errors.append(f"{b}: ran on several shards {ks}")
        if b not in expected:
            errors.append(f"{b}: a shard ran a binary outside the {suite} suite")
    return where, errors


def binary_errors(k, b, listed, s):
    """One binary on shard k: it ran every test its `--list` names, none
    filtered, and none failed. `ran != listed` alone covers a filter: libtest's
    passed + failed + ignored + filtered is its unfiltered `--list` count, so a
    filtered-out test always shows as a shortfall (`filtered` is reported, not
    gated on)."""
    errors = []
    runs = s.summary.get(b, [])
    ran = sum(x[0] + x[1] + x[2] for x in runs)
    filtered = sum(x[3] for x in runs)
    if listed and not runs:
        # No `test result:` line: the binary aborted (stack overflow, `abort`,
        # SIGKILL) after some of its tests reported, or never started.
        errors.append(f"{b}: no `test result:` line after {s.outcomes.get(b, 0)} of its "
                      f"{len(listed)} listed tests reported — it crashed or was killed "
                      f"(shard {k})")
    elif listed and ran == 0:
        errors.append(f"{b}: its --list names {len(listed)} tests but none "
                      f"ran (shard {k})")
    elif ran != len(listed):
        errors.append(f"{b}: ran {ran} of the {len(listed)} tests its --list "
                      f"names, {filtered} filtered out (shard {k})")
    fails = sum(x[1] for x in runs)
    if fails:
        names = " ".join(sorted(s.failed.get(b, []))) or "see the log"
        errors.append(f"{b}: {fails} test(s) FAILED (shard {k}): {names}")
    return errors


def budget_warnings(n, shards, budget_min):
    """A shard over 70% of its budget, or a binary over twice its weight, is a
    warning: the next re-balance, before it is a red night."""
    w = load_weights("slow")
    for k, s in sorted(shards.items()):
        secs = float(s.meta.get("elapsed", 0))
        if secs > 0.7 * budget_min * 60:
            gh("warning", f"shard {k}/{n} took {secs / 60:.1f} min, over 70% of its "
                          f"{budget_min} min budget — re-balance or add a shard")
        unit = 0.0
        for b, runs in s.summary.items():
            t = sum(x[4] for x in runs)
            if b.endswith("[unit]"):
                unit += t
                continue
            ref = w.get(b)
            if ref and t > 2 * ref and t > 60:
                gh("warning", f"{b} took {t:.0f} s, over twice its {ref:.0f} s weight "
                              f"— refresh tools/ci-test-weights-slow.txt")
        ref = w.get(UNIT)
        if ref and unit > 2 * ref and unit > 60:
            gh("warning", f"the unit tests took {unit:.0f} s, over twice their "
                          f"{ref:.0f} s weight")


def shard_report(suite, n, shards):
    lines = ["| shard | elapsed (min) | binaries | status |", "|---|---|---|---|"]
    for k, s in sorted(shards.items()):
        lines.append(f"| {k}/{n} | {float(s.meta.get('elapsed', 0)) / 60:.1f} | "
                     f"{len(s.lists.get('', {}))} | {s.meta.get('status', '?')} |")
    report = "\n".join(lines)
    print(report)
    if os.environ.get("GITHUB_STEP_SUMMARY"):
        with open(os.environ["GITHUB_STEP_SUMMARY"], "a") as f:
            f.write(f"### {suite}\n\n{report}\n")


def check(suite, n, directory, result=None, budget_min=None):
    """The summary job's verdict over the shards' manifests. Each failed condition
    is its own `::error::`, naming the condition; exits 1 if any fired."""
    shards, errors = shard_errors(suite, n, load_shards(directory), result)
    where, placed = placement_errors(suite, shards)
    errors += placed
    for k, s in sorted(shards.items()):
        for b, (listed, _) in sorted(s.lists.get("", {}).items()):
            errors += binary_errors(k, b, listed, s)
    if budget_min is not None:
        budget_warnings(n, shards, budget_min)
    shard_report(suite, n, shards)
    for e in errors:
        gh("error", e)
    if errors:
        sys.exit(1)
    print(f"{suite}: {len(where)} binaries over {n} shard(s), every listed test ran once")


def report_errors(errors):
    for e in errors:
        gh("error", e)
    if errors:
        sys.exit(1)


def nn_inputs(core_dir, nn_dir):
    """`(core lists, nn shard)`: every core shard's `--list`s by binary, and the
    one nn manifest with its `--list-all`; exits with an error if either is missing."""
    core = {}
    for s in load_shards(core_dir):
        for b, v in s.lists.get("", {}).items():
            core[b] = v
    nn = load_shards(nn_dir)
    errors = []
    if not core:
        errors.append(f"no core-shard lists under {core_dir}")
    if len(nn) != 1 or "X" not in nn[0].lists:
        errors.append(f"no nn --list-all manifest under {nn_dir}")
    report_errors(errors)
    return core, nn[0]


def nn_gains(core, every):
    """`(gains, errors)`: per binary both builds have, how many runnable tests nn
    adds (a test `--list` names that `--list --ignored` does not); a binary only
    one build has is an error."""
    errors = []
    for b in sorted(set(core) ^ set(every)):
        side = "core" if b in core else "nn"
        errors.append(f"{b}: only the {side} build has this binary")
    gains = {}
    for b in sorted(set(core) & set(every)):
        runnable_core = core[b][0] - core[b][1]
        runnable_nn = every[b][0] - every[b][1]
        if runnable_nn - runnable_core:
            gains[b] = len(runnable_nn - runnable_core)
    return gains, errors


def nn_list_errors(gains, ran, listed):
    """Every binary that gains a test ran in the nn job, and the list names no
    binary that gains nothing."""
    errors = []
    for b, g in sorted(gains.items()):
        if b in ran:
            continue
        if b in listed:
            # Listed but no `test result:`: the nn job timed out or the binary
            # crashed. The list is right; the nn job's own `check` names the cause.
            errors.append(f"{b}: gains {g} test(s) under nn and is listed, but the nn "
                          f"job reported no result for it — see the nn job's own check")
        else:
            errors.append(f"{b}: gains {g} test(s) under nn but the nn leg does not run "
                          f"it — add it to tools/slow-nn-tests.txt")
    for b in sorted(listed - set(gains)):
        errors.append(f"{b}: listed in tools/slow-nn-tests.txt but gains no test under "
                      f"nn — drop it")
    return errors


def check_nn(core_dir, nn_dir, list_path=SLOW_NN_TESTS):
    """The binaries the nn leg must run are exactly those that gain a runnable
    test under `nn`: a test `--list` names that `--list --ignored` does not. The
    nn leg's `--list-all` is held against the core shards' lists, binary by
    binary; the lib unit tests always run there. Read from the compiler, not
    from the source text, so a `cfg` spelled in a way a grep misses still counts."""
    core, nn = nn_inputs(core_dir, nn_dir)
    gains, errors = nn_gains(core, nn.lists["X"])
    listed = set(binary_key(t) for t in read_list(Path(list_path)))
    errors += nn_list_errors(gains, set(nn.summary), listed)
    report_errors(errors)
    print(f"nn: {len(gains)} binaries gain tests under nn, all run: "
          + " ".join(f"{b}(+{g})" for b, g in sorted(gains.items())))


def module_of(test):
    """Test module of a unit test: the path up to and including its first `tests` /
    `*_tests` segment (`estimation::profile::tests::x` -> `estimation::profile::tests`),
    ROOT_TESTS for a test at the crate root. The segment stays in, so two test files of
    one source file (`adjoint::tests`, `adjoint::phenomena_tests`) can run in two parts."""
    segs = test.split("::")
    if len(segs) == 1 or segs[0] == "tests":
        # A crate-root `tests::x` is no module worth a filter: `tests::` is a
        # SUBSTRING of every `a::tests::x` and `a_tests::x`, so naming it in a
        # part pulled the whole unit bundle into that part (core 1/6 ran 6821
        # tests for 40+ min, the other lib part 199).
        return ROOT_TESTS
    # `model_tests::` is the mirror of the model layer's source tree (#3041), not a
    # test module itself: keep descending, or one `lib:model_tests` weight would
    # make every model-layer unit test a single unsplittable block.
    first = 1 if segs[0] == "model_tests" else 0
    for i, s in enumerate(segs):
        if i >= first and (s == "tests" or s.endswith("_tests")):
            return "::".join(segs[: i + 1])
    return "::".join(segs[:-1])


def unit_test_seconds(lines, t0, threads):
    """Per-test seconds of one libtest run from the log's completion times.

    libtest starts tests in name order on `threads` workers and starts the next
    one the moment one finishes, so the i-th started test (i >= threads) started
    at the (i - threads)-th completion; test i < threads started at `t0`. A
    `--report-time` suffix (`<1.234s>`, nightly or RUSTC_BOOTSTRAP) is used
    directly when present."""
    done = []  # (completion time, name, reported secs or None)
    for ts, name, rep in lines:
        done.append((ts, name, rep))
    order = sorted(name for _, name, _ in done)
    starts = {}
    comp = sorted(ts for ts, _, _ in done)
    for i, name in enumerate(order):
        starts[name] = t0 if i < threads else comp[i - threads]
    return {
        name: (rep if rep is not None else max(ts - starts[name], 0.0))
        for ts, name, rep in done
    }


def stamp(line):
    # `search`, not `match`: a log fetched with `gh run view --log` prefixes every
    # line with `job<TAB>step<TAB>` before the timestamp (#2182).
    m = re.search(r"(\d{4}-\d\d-\d\dT(\d\d):(\d\d):(\d\d(?:\.\d+)?))Z ", line)
    if not m:
        return None
    return int(m.group(2)) * 3600 + int(m.group(3)) * 60 + float(m.group(4))


def weights_from_log(suite, log, threads=4, output=None):
    """`finished in Xs` per `Running` binary, plus per-module unit-test seconds."""
    w = {}
    mods = {}
    tests = {}
    cur = None
    seen_unit = False
    unit_lines = None
    t0 = None
    for line in Path(log).read_text(errors="replace").splitlines():
        # Both spellings of an SGR colour code: the raw ESC of a downloaded log, and
        # the caret form `^[[32m` that `gh run view --log` writes (#2182).
        line = ANSI.sub("", line)
        m = re.search(r"Running (unittests )?(\S+)", line)
        if m:
            cur = UNIT if m.group(1) else Path(m.group(2)).stem
            if cur == UNIT:
                bundle = binary_of(line[line.index("Running"):])
                if "own" in SUITES[suite] and bundle == OWN_UNIT:
                    cur = OWN_UNIT
                elif "--exclude" in SUITES[suite]["unit"] and bundle in ENGINE_UNITS:
                    cur = None  # a log from before the engine's unit tests left this suite
                seen_unit = True
            unit_lines = [] if cur == UNIT else None
            t0 = stamp(line)
            continue
        if unit_lines is not None:
            m = re.search(r" test (\S+) \.\.\. (?:ok|FAILED|ignored(?:, .*)?)(?: <([\d.]+)s>)?$", line)
            if m and stamp(line) is not None:
                rep = float(m.group(2)) if m.group(2) else None
                unit_lines.append((stamp(line), m.group(1), rep))
        m = re.search(r"test result: \w+\..*finished in ([\d.]+)s", line)
        if m and cur:
            w[cur] = w.get(cur, 0.0) + float(m.group(1))
            if cur == UNIT and unit_lines and t0 is not None:
                for name, secs in unit_test_seconds(unit_lines, t0, threads).items():
                    key = module_of(name)
                    mods[key] = mods.get(key, 0.0) + secs
                    tests[name] = tests.get(name, 0.0) + secs
            cur = None
            unit_lines = None
    if not seen_unit:
        die(f"no unit-test timings in {log}; wrong log?")
    rows = sorted(w.items(), key=lambda kv: (-kv[1], kv[0]))
    head = (
        f"# Per-binary test seconds for tools/ci-test-shard.py, suite `{suite}` (#2167).\n"
        f"# Generated by `tools/ci-test-shard.py weights {suite} <log>` from a CI log of\n"
        "# that suite; binaries under DEFAULT_WEIGHT are omitted. `<unit>` is the unit-\n"
        "# test bundle's wall time and `lib:<module>` the summed seconds of that\n"
        "# module's unit tests, which place the lib-part filters. Only balances the\n"
        "# shards — a stale or missing entry never drops a test.\n"
    )
    body = "".join(f"{s:.0f} {n}\n" for n, s in rows if s >= DEFAULT_WEIGHT)
    body += "".join(
        f"{s:.0f} {LIB}{n}\n"
        for n, s in sorted(mods.items(), key=lambda kv: (-kv[1], kv[0]))
        if s >= 1.0
    )
    body += "".join(
        f"{s:.0f} {TEST}{n}\n"
        for n, s in sorted(tests.items(), key=lambda kv: (-kv[1], kv[0]))
        if s >= TEST_WEIGHT_MIN
    )
    Path(output or weights_path(suite)).write_text(head + body)


LOG_STAMP = re.compile(r"(\d{4}-\d\d-\d\d)T(\d\d):(\d\d):(\d\d(?:\.\d+)?)Z ")


def log_timings(lines):
    """`(measured, slow)` of a CI log with timestamps (a job log, or several
    concatenated): each binary's summed `finished in` seconds, and SlowTests over
    the log's own clock. Days are counted from the first stamp, so a run past
    midnight keeps its order."""
    measured, slow, cur = {}, SlowTests(), None
    day0 = None
    for raw in lines:
        line = ANSI.sub("", raw)
        m = LOG_STAMP.search(line)
        if not m:
            continue
        day = date.fromisoformat(m.group(1)).toordinal()
        day0 = day if day0 is None else day0
        t = (day - day0) * 86400 + int(m.group(2)) * 3600 + int(m.group(3)) * 60 \
            + float(m.group(4))
        text = line[m.end():]
        b = binary_of(text)
        if b is not None:
            cur = b
            continue
        slow.feed(t, cur, text)
        m = FINISHED_IN.match(text)
        if m and cur is not None:
            measured[cur] = measured.get(cur, 0.0) + float(m.group(1))
            cur = None
    return measured, slow


def budget_from_log(suite, log, dry=False):
    """`run`'s time-budget verdict over a downloaded log of one shard."""
    measured, slow = log_timings(Path(log).read_text(errors="replace").splitlines())
    slowdown = runner_slowdown(load_weights(suite), measured, slow.binaries_over(BUDGET_LIMIT))
    print(slow_lines(slow))
    print(f"runner slowdown {slowdown:.2f}x; limit {BUDGET_LIMIT:.0f} s of a test's own time")
    over = budget_verdict(slow, slowdown, read_allow(), dry)
    if over and not dry:
        sys.exit(1)
    print(f"budget: {len(over)} test(s) over the limit" + (" (dry run)" if dry else ""))


def parse_opts(argv):
    """Positional args plus the options; `opts` holds the ones only some
    subcommands take (`--manifest`, `--list-all`, `--result`, `--budget-min`)."""
    p, output, i = 1, None, 0
    pos, opts = [], {}
    while i < len(argv):
        a = argv[i]
        if a == "--lib-parts":
            p = int(argv[i + 1])
            i += 2
        elif a == "--output":
            output = argv[i + 1]
            i += 2
        elif a in ("--manifest", "--result", "--budget-min", "--list"):
            opts[a[2:]] = argv[i + 1]
            i += 2
        elif a in ("--list-all", "--dry-run"):
            opts[a[2:]] = True
            i += 1
        else:
            pos.append(a)
            i += 1
    return pos, p, output, opts


def suite_of(name):
    if name not in SUITES:
        die(f"unknown suite `{name}`; one of {sorted(SUITES)}")
    return name


def cmd_run(rest):
    own, build = split_build(rest)
    pos, p, output, opts = parse_opts(own)
    if len(pos) != 3:
        die(__doc__)
    suite, k, n = suite_of(pos[0]), int(pos[1]), int(pos[2])
    if suite in TEST_SUITES:
        run_tests(suite, k, n, p, opts.get("manifest", "manifest"),
                  opts.get("list-all", False), build)
    else:
        run(suite, k, n, p, output or "lcov.info", build)


def cmd_invocations(pos, p, output, opts):
    for inv in invocations(suite_of(pos[0]), int(pos[1]), int(pos[2]), p):
        print(" ".join(inv))


def cmd_plan(pos, p, output, opts):
    suite, n = suite_of(pos[0]), int(pos[1])
    filters, binaries, load = plan(suite, n, p)
    for i in range(n):
        lib = f"lib part {i + 1}/{p}, " if i < p else ""
        print(f"shard {i + 1}: {load[i]:6.0f} s, {lib}{len(binaries[i]):3d} binaries: "
              f"{' '.join(binaries[i][:6])} ...")
    for i, fs in enumerate(filters[:-1], 1):
        print(f"lib part {i}: {' '.join(fs)}")


def cmd_check(pos, p, output, opts):
    budget = opts.get("budget-min")
    check(suite_of(pos[0]), int(pos[1]), pos[2], opts.get("result"),
          float(budget) if budget else None)


def cmd_check_nn(pos, p, output, opts):
    check_nn(pos[0], pos[1], opts.get("list", SLOW_NN_TESTS))


def cmd_weights(pos, p, output, opts):
    weights_from_log(suite_of(pos[0]), pos[1], output=output)


def cmd_budget(pos, p, output, opts):
    budget_from_log(suite_of(pos[0]), pos[1], opts.get("dry-run", False))


# subcommand -> (number of positional args, handler)
COMMANDS = {
    "budget": (2, cmd_budget),
    "invocations": (3, cmd_invocations),
    "plan": (2, cmd_plan),
    "check": (3, cmd_check),
    "check-nn": (2, cmd_check_nn),
    "weights": (2, cmd_weights),
}


def main(argv):
    if len(argv) < 2:
        die(__doc__)
    cmd, rest = argv[1], argv[2:]
    if cmd == "run":
        cmd_run(rest)
        return
    pos, p, output, opts = parse_opts(rest)
    if cmd not in COMMANDS or len(pos) != COMMANDS[cmd][0]:
        die(__doc__)
    COMMANDS[cmd][1](pos, p, output, opts)


if __name__ == "__main__":
    main(sys.argv)
