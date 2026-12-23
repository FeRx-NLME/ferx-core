#!/usr/bin/env python3
"""Run a unit-test binary as one process per CPU. Cargo's `runner` in the CI test jobs:

    CARGO_TARGET_X86_64_UNKNOWN_LINUX_GNU_RUNNER="python3 .../tools/ci-test-runner.py"

rustc makes every coverage counter a locked increment, and a binary's threads share
them: 439 of the ~2,800 instructions of the ODE step. One such fit took 43-53 s on four
CPUs and 42 s on one; four processes ran four of it in 41 s. A process has its own
counters, so each CPU gets a process that runs one test at a time on one Rayon thread.

Only the engine crates' unit tests are split (`SPLIT`); any other binary, and `--list`,
is run as cargo would. The tests come from the binary's own `--list` under the caller's
filters, go out in small batches to whichever process slot is free, slowest known tests
first (`test:` lines of the weights files), and every listed test must report an outcome:
a missing one (a crash, a dropped batch) fails the run. Each outcome line carries the
test's own seconds (`<1.234s>`), which `ci-test-shard.py` reads.
"""

import os
import re
import subprocess
import sys
import threading
import time
from pathlib import Path

SPLIT = re.compile(r"^(ferx_core|ferx_model)-[0-9a-f]{16}$")
OUTCOME = re.compile(r"^test (\S+)(?: - should panic)? \.\.\. .*?\b(ok|FAILED|ignored)\b")
RESULT = re.compile(r"^test result: ")
BATCH = 8  # tests per process: 20 ms of start-up each, and a short tail at the end
TOOLS = Path(__file__).resolve().parent


def known_seconds():
    """The `test:<path>` weights: seconds of the tests worth a batch of their own."""
    out = {}
    for f in TOOLS.glob("ci-test-weights-*.txt"):
        for line in f.read_text().splitlines():
            secs, _, name = line.partition(" ")
            if name.startswith("test:"):
                out[name[len("test:"):]] = max(float(secs), out.get(name[len("test:"):], 0.0))
    return out


def batches(tests, known):
    """Known slow tests alone, slowest first; the rest dealt out so that neighbours,
    which tend to be equally heavy, land in different batches."""
    slow = sorted((t for t in tests if t in known), key=lambda t: (-known[t], t))
    rest = [t for t in tests if t not in known]
    n = -(-len(rest) // BATCH)
    return [[t] for t in slow] + [rest[i::n] for i in range(n)]


def split(binary, args):
    workers = int(os.environ.get("CI_TEST_WORKERS") or os.cpu_count() or 1)
    listed = subprocess.run([binary, *args, "--list", "--format", "terse"],
                            stdout=subprocess.PIPE, text=True, check=True).stdout
    tests = [line[:-len(": test")] for line in listed.splitlines() if line.endswith(": test")]
    queue = batches(tests, known_seconds())
    print(f"\nrunning {len(tests)} tests in {len(queue)} batches on {workers} processes", flush=True)
    outcome, reports, lock, t0 = {}, [], threading.Lock(), time.monotonic()

    def work(slot):
        env = dict(os.environ, RAYON_NUM_THREADS="1")
        # One profile per slot, merged into by each of its processes (`%m`), not one per
        # process: a profile is 14 MB.
        if "LLVM_PROFILE_FILE" in env:
            env["LLVM_PROFILE_FILE"] = env["LLVM_PROFILE_FILE"].replace(
                "%p", f"{os.getpid()}-{slot}")
        while True:
            with lock:
                if not queue:
                    return
                batch = queue.pop(0)
            p = subprocess.Popen([binary, "--exact", *batch, "--test-threads", "1"], env=env,
                                 stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                 text=True, errors="replace")
            last, other = time.monotonic(), []
            for line in p.stdout:
                m = OUTCOME.match(line)
                if not m:
                    if not RESULT.match(line) and line.strip():
                        other.append(line)
                    continue
                now = time.monotonic()
                with lock:
                    outcome[m[1]] = m[2]
                    print(f"test {m[1]} ... {m[2]} <{now - last:.3f}s>", flush=True)
                last = now
            code = p.wait()
            with lock:
                lost = [t for t in batch if t not in outcome]
                for t in lost:
                    outcome[t] = "FAILED"
                    print(f"test {t} ... FAILED", flush=True)
                if code != 0 or lost:
                    reports.append(f"---- exit status {code}, no outcome from {lost}\n"
                                   + "".join(other))

    threads = [threading.Thread(target=work, args=(i,)) for i in range(workers)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    for r in reports:
        print(r)
    n = {k: sum(v == k for v in outcome.values()) for k in ("ok", "FAILED", "ignored")}
    bad = bool(reports) or n["FAILED"] > 0 or set(outcome) != set(tests)
    print(f"\ntest result: {'FAILED' if bad else 'ok'}. {n['ok']} passed; {n['FAILED']} failed; "
          f"{n['ignored']} ignored; 0 measured; 0 filtered out; "
          f"finished in {time.monotonic() - t0:.2f}s\n", flush=True)
    return 101 if bad else 0


def main():
    binary, args = sys.argv[1], sys.argv[2:]
    if not SPLIT.match(Path(binary).name) or "--list" in args:
        os.execv(binary, [binary, *args])
    sys.exit(split(binary, args))


if __name__ == "__main__":
    main()
