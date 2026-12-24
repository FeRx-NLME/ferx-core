#!/usr/bin/env python3
"""Run a coverage shard's test binaries on one queue, one process per CPU.

    ci-test-runner.py BINARY ARGS...    as cargo's `runner` (`ci-test-shard.py` sets it):
                                        append the call to $CI_TEST_QUEUE and return
    ci-test-runner.py drain QUEUE       run every call in QUEUE

rustc makes every coverage counter a locked increment, and a binary's threads share
them: 439 of the ~2,800 instructions of the ODE step. One such fit took 43-53 s on four
CPUs and 42 s on one; four processes ran four of it in 41 s. So a process gets one CPU
(`--test-threads 1`, one Rayon thread) and the shard keeps its CPUs busy with processes.

A process runs one whole integration binary, whose tests may share a fixture, or a batch
of an engine crate's unit tests (`SPLIT`), named by the binary's own `--list` under the
caller's filters. The queue starts with what the weights files know to be slowest.

A binary's output is printed when the last of its processes is done, under the `Running`
line cargo gives it: each test with its own seconds (`<1.234s>`), then one `test result:`
whose `finished in` is the binary's share of the shard's time, its seconds over the
number of processes. A call fails on an exit status, on a unit test without an outcome,
or on an integration binary without a `test result:` of its own.

At LIMIT the processes still running are killed, the test each was in fails by name and
everything is printed: a job that GitHub kills at `timeout-minutes` would show none of it.
Until then a line a minute names the tests that have run for over 60 s.
"""

import json
import os
import re
import signal
import subprocess
import sys
import threading
import time
from pathlib import Path

TOOLS = Path(__file__).resolve().parent
SPLIT = re.compile(r"^(ferx_core|ferx_model)$")
HASH = re.compile(r"-[0-9a-f]{16}$")
OUTCOME = re.compile(r"^test (.+?)(?: - should panic)? \.\.\. .*?\b(ok|FAILED|ignored)\b(?:.*<([\d.]+)s>)?")
RESULT = re.compile(r"^test result: .* finished in ([\d.]+)s")
STARTED = re.compile(r"^test (.+?)(?: - should panic)? \.\.\. ")  # flushed before the test runs
LIMIT = float(os.environ.get("CI_TEST_LIMIT") or 1800)  # with the build, under the job's 45 min
TICK = 60.0
BATCH = 8  # unit tests per process: 20 ms of start-up each, and a short tail at the end


def known_seconds():
    """The weights files: seconds of the integration binaries and of the slow unit tests."""
    out = {}
    for f in TOOLS.glob("ci-test-weights-*.txt"):
        for line in f.read_text().splitlines():
            secs, _, name = line.partition(" ")
            if name and secs.isdigit():
                name = name.removeprefix("test:")
                out[name] = max(float(secs), out.get(name, 0.0))
    return out


class Binary:
    """One queued call: its processes still to finish and what they reported."""

    def __init__(self, call, known):
        self.path, self.args = call["argv"][0], call["argv"][1:]
        self.cwd, self.env = call["cwd"], call["env"]
        name = HASH.sub("", Path(self.path).name)
        self.whole = not SPLIT.match(name)
        src = f"tests/{name}.rs"
        integration = (Path(self.cwd) / src).exists()
        self.title = src if integration else "unittests src/lib.rs"
        self.lines, self.outcome, self.reports, self.secs = [], {}, [], []
        if self.whole:
            self.tests = None
            self.tasks = [(known.get(name, 0.0), None)]
            return
        listed = subprocess.run([self.path, *self.args, "--list", "--format", "terse"],
                                cwd=self.cwd, env=self.env, stdout=subprocess.PIPE,
                                text=True, check=True).stdout
        self.tests = [x[:-len(": test")] for x in listed.splitlines() if x.endswith(": test")]
        # The rest is dealt out: neighbours tend to be equally heavy.
        rest = [t for t in self.tests if t not in known]
        n = -(-len(rest) // BATCH)
        self.tasks = [(known[t], [t]) for t in self.tests if t in known]
        self.tasks += [(0.0, rest[i::n]) for i in range(n)]

    def run(self, batch, slot, deadline, now_in):
        """One process, on the calling thread; `now_in[slot]` is the test it is in and that
        test's start. `lines` and the rest are appended to in one step each, so two slots
        may run one binary."""
        env = dict(self.env, RAYON_NUM_THREADS="1")
        # One profile per slot, merged into by each of its processes (`%m`), not one per
        # process: a profile is 14 MB.
        if "LLVM_PROFILE_FILE" in env:
            env["LLVM_PROFILE_FILE"] = env["LLVM_PROFILE_FILE"].replace(
                "%p", f"{os.getpid()}-{slot}")
        args = self.args if batch is None else ["--exact", *batch]
        if "--" in args or "--test-threads" in args:
            raise SystemExit(f"unexpected harness arguments: {args}")
        start = last = time.monotonic()
        p = subprocess.Popen([self.path, *args, "--test-threads", "1"], cwd=self.cwd, env=env,
                             stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                             start_new_session=True)
        killed = threading.Event()

        def kill():
            killed.set()
            os.killpg(p.pid, signal.SIGKILL)

        timer = threading.Timer(max(deadline - start, 0.0), kill)
        timer.start()
        seen, other, result, tail = {}, [], None, ""
        for chunk in iter(lambda: os.read(p.stdout.fileno(), 1 << 16), b""):
            *lines, tail = (tail + chunk.decode(errors="replace")).split("\n")
            for line in lines:
                m = OUTCOME.match(line)
                if m:
                    now = time.monotonic()
                    seen[m[1]] = m[2]
                    self.lines.append(f"test {m[1]} ... {m[2]} <{float(m[3] or now - last):.3f}s>")
                    last = now
                elif RESULT.match(line):
                    result = float(RESULT.match(line)[1])
                elif line.strip():
                    other.append(line + "\n")
            m = STARTED.match(tail)
            now_in[slot] = (m[1], last) if m else None
        timer.cancel()
        other.append(tail)
        code = p.wait()
        if killed.is_set() and now_in[slot]:
            name = now_in[slot][0]
            seen[name] = "FAILED"
            self.lines.append(f"test {name} ... FAILED <{time.monotonic() - last:.3f}s>")
            other.append(f"\n{name} was still running at the shard's {LIMIT:.0f} s limit\n")
        now_in[slot] = None
        self.secs.append(result if batch is None and result else time.monotonic() - start)
        lost = [t for t in batch or [] if t not in seen]
        for t in lost:
            seen[t] = "FAILED"
            self.lines.append(f"test {t} ... FAILED")
        self.outcome.update(seen)
        if code != 0 or lost or (batch is None and result is None):
            self.reports.append(f"---- exit status {code}, no outcome from {lost}, "
                                f"own time {result}\n" + "".join(other))

    def finish(self, workers):
        """Print the binary's block; True if everything in it passed."""
        n = {k: sum(v == k for v in self.outcome.values()) for k in ("ok", "FAILED", "ignored")}
        good = not self.reports and not n["FAILED"]
        good &= self.tests is None or set(self.outcome) == set(self.tests)
        print(f"     Running {self.title} ({self.path})\n\nrunning {len(self.outcome)} tests")
        print("\n".join(self.lines + self.reports))
        print(f"\ntest result: {'ok' if good else 'FAILED'}. {n['ok']} passed; {n['FAILED']} "
              f"failed; {n['ignored']} ignored; 0 measured; 0 filtered out; "
              f"finished in {sum(self.secs) / workers:.2f}s\n", flush=True)
        return good


def drain(queue):
    workers = int(os.environ.get("CI_TEST_WORKERS") or os.cpu_count() or 1)
    known = known_seconds()
    binaries = [Binary(json.loads(x), known) for x in Path(queue).read_text().splitlines()]
    tasks = [(secs, i, batch) for i, b in enumerate(binaries) for secs, batch in b.tasks]
    tasks.sort(key=lambda t: -t[0])
    left = [len(b.tasks) for b in binaries]
    print(f"{len(binaries)} binaries, {len(tasks)} processes, {workers} at a time", flush=True)
    lock, good, now_in, t0 = threading.Lock(), [], [None] * workers, time.monotonic()
    done = threading.Event()

    def tick():
        while not done.wait(TICK):
            t = time.monotonic()
            slow = [f"{x[0]} ({t - x[1]:.0f} s)" for x in list(now_in) if x and t - x[1] > 60]
            print(f"  [{t - t0:.0f} s] {len(tasks)} processes waiting; over 60 s: "
                  f"{', '.join(slow) or 'none'}", flush=True)

    threading.Thread(target=tick, daemon=True).start()

    def work(slot):
        while True:
            with lock:
                if not tasks:
                    return
                _, i, batch = tasks.pop(0)
            try:
                binaries[i].run(batch, slot, t0 + LIMIT, now_in)
            except BaseException as e:  # a slot must not die with its task unreported
                binaries[i].reports.append(f"---- the runner failed: {e!r}\n")
            with lock:
                left[i] -= 1
                if left[i] == 0:
                    good.append(binaries[i].finish(workers))

    threads = [threading.Thread(target=work, args=(i,)) for i in range(workers)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    done.set()
    for b in (b for b in binaries if not b.tasks):  # a filter that names no test
        good.append(b.finish(workers))
    return 0 if len(good) == len(binaries) and all(good) else 101


def main():
    if sys.argv[1] == "drain":
        sys.exit(drain(sys.argv[2]))
    if "--list" in sys.argv:
        os.execv(sys.argv[1], sys.argv[1:])
    env = {k: v for k, v in os.environ.items()  # a test may run cargo or the shard tool
           if k != "CI_TEST_QUEUE" and not re.match(r"CARGO_TARGET_.*_RUNNER$", k)}
    with open(os.environ["CI_TEST_QUEUE"], "a") as f:
        f.write(json.dumps({"argv": sys.argv[1:], "cwd": os.getcwd(), "env": env}) + "\n")


if __name__ == "__main__":
    main()
