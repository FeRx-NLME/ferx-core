#!/usr/bin/env bash
#
# Run a cargo command on Linux, in Docker, against this checkout — so a fit number
# measured locally is a number `main`'s CI would also produce. `--help` prints usage;
# this header is the why (#1688).
#
# Linux is the reference platform for fit numbers. macOS and Linux used to disagree on fits
# because of the OS math library, not the CPU: at cff801db `per_route_lag` reaches
# OFV -688.936445811360 on Linux arm64 AND on Linux amd64 — the same in every printed
# digit, down to the covariance eigenvalues — while native macOS arm64 stops at
# -420.33 and fails. CI (`slow-tests.yml`) runs on ubuntu-latest, so "is this red
# on main?" is a Linux question, and a Mac-only red answers a different one.
#
# The container layout is load-bearing; each piece was measured on #1688:
#
#   - The tree is mounted READ-ONLY at /ro and tar-copied to /src (without target/,
#     .git and the ignored local dirs). The `gen_*_anchor` tests rewrite committed
#     `nonmem_anchor/*.csv`, so a plain `:ro` mount fails them with ReadOnlyFilesystem
#     and a read-write mount lets a Linux run overwrite tracked files in your tree.
#     tar keeps mtimes and /src is a fixed path, so cargo's fingerprints hold across
#     runs: a warm re-run does not recompile.
#   - /src/.git is written as `gitdir: <host absolute git dir>`, and the git common dir
#     is mounted read-only at its OWN absolute path. Tests that call `git ls-files`
#     (path filter, AGENTS.md, public-API boundary) need a working repo, and a
#     worktree's `.git` file points at an absolute host path.
#   - CARGO_BUILD_JOBS defaults to 1. On Docker Desktop's default VM (8 GB) the full
#     slow sweep is OOM-killed at the default job count and at 2; at 1 it completes in
#     ~21 min with a 6.9 GB peak. Raise it with --jobs only after raising Docker's memory.
#   - RAYON_NUM_THREADS=1, as ci.yml and slow-tests.yml set it.
#   - The whole workload (copy, free-space check, `rustup toolchain install`, and
#     cargo) runs in ONE background subshell, under INT/TERM traps set first, that kill
#     every process in the container (#1693). The container's PID 1 is bash, and the
#     kernel drops a signal PID 1 has no handler for; with any step in the foreground
#     bash also defers its traps until that step exits. So the SIGINT docker forwards
#     on Ctrl-C did nothing (container still Up 10 s later, `--init` the same) and the
#     next run blocked on the cargo lock in the target volume. `wait` returns on a
#     trapped signal at once. `kill -1` reaches every process but the caller, which in
#     the container's own PID namespace is exactly the workload.
#
# What persists between runs, and why (#1694):
#
#   - The image is `ferx-linux-test:<recipe hash>`, built once by this script from
#     `rust:1` plus cmake (nlopt needs it). Installing cmake per run cost an apt
#     round-trip on every warm re-run and made an offline run exit 2.
#   - The toolchain lives in a `ferx-linux-rustup` volume, and the inner script runs
#     `rustup toolchain install` (no argument: it reads rust-toolchain.toml) before
#     cargo. rust-toolchain.toml says `stable`, which is what CI installs, so the
#     container follows CI's toolchain and rebuilds once per stable release, not per
#     run. The explicit install replaces rustup's deprecated auto-install. Offline it
#     warns and uses the toolchain the volume already holds; `rustc -V` in the marker
#     line says which.
#   - The target volume is per worktree: `ferx-linux-target-<hash of the tree path>`.
#     One shared volume let a run of tree A link against artifacts built from tree B's
#     newer files (tar keeps host mtimes and /src is a fixed path, so cargo judged
#     them fresh) and report B's tests as A's. It also serialized concurrent runs on
#     the cargo lock. A cold build costs ~25 GB of Docker VM disk, and filling that
#     disk once left containerd read-only until a restart, so a run into an empty
#     target volume first checks the free space.
#
# Before cargo runs, the container prints one marker line:
#
#     ferx-platform: Linux/<arch> <libc version> <rustc -V>
#
# Log readers (ferx-red-diff) grep for it anywhere in the log, not on line 1 — a
# `docker pull` can precede it.
#
# Not a CI gate: opt-in local tooling, so it is deliberately absent from preflight.sh.
set -euo pipefail

usage() {
  cat <<'EOF'
usage: tools/linux-test.sh [--amd64] [--jobs N] [--dry-run] -- <cargo args>

Runs `cargo <cargo args>` on Linux in Docker against a read-only copy of this
checkout. Exit status is cargo's. The image (rust:1 plus cmake) is built once, on the
first run. The toolchain comes from rust-toolchain.toml: each run calls
`rustup toolchain install`, which updates it when a new stable is out.

  --amd64     run linux/amd64 (emulated on Apple silicon; slow). Default: the host's
              native Linux arch. Each arch has its own cache volumes.
  --jobs N    CARGO_BUILD_JOBS (default 1: higher is OOM-killed on an 8 GB Docker VM)
  --dry-run   print the docker command and the in-container script; run nothing

Example (the slow-tests.yml core leg):
  tools/linux-test.sh -- test --workspace --exclude docs-lint --no-default-features \
      --features ci,survival,slow-tests --profile ci-test --no-fail-fast

The docker binary is $FERX_DOCKER (default: docker).

Caches live in Docker volumes, not in this tree (*-amd64 under --amd64):
  ferx-linux-target-<hash>   one per worktree (~25 GB each once built); the hash
                             is of the tree's path, and --dry-run prints this tree's
  ferx-linux-registry, ferx-linux-rustup   shared
A run into an empty target volume refuses to start with less than
$FERX_LINUX_MIN_FREE_GB (default 30) GB free on the Docker VM; 0 skips the check.
To reclaim the space (target volumes of deleted worktrees pile up):
  docker volume ls -q --filter name=ferx-linux-target-   # then docker volume rm ...
EOF
}

amd64=0
jobs=1
dry_run=0
while [ $# -gt 0 ]; do
  case "$1" in
    --amd64) amd64=1; shift ;;
    --jobs)
      if [ $# -lt 2 ] || ! [[ "$2" =~ ^[1-9][0-9]*$ ]]; then
        echo "linux-test: --jobs needs a positive integer" >&2
        usage >&2
        exit 2
      fi
      jobs="$2"; shift 2 ;;
    --dry-run) dry_run=1; shift ;;
    -h|--help) usage; exit 0 ;;
    --) shift; break ;;
    *)
      echo "linux-test: unknown option '$1' (cargo args go after --)" >&2
      usage >&2
      exit 2 ;;
  esac
done
if [ $# -eq 0 ]; then
  echo "linux-test: no cargo args (put them after --)" >&2
  usage >&2
  exit 2
fi

docker_bin="${FERX_DOCKER:-docker}"
script_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
tree="$(git -C "$script_dir" rev-parse --show-toplevel)"
git_dir="$(git -C "$tree" rev-parse --absolute-git-dir)"
# A worktree's git dir lives under the common dir; a main checkout's IS the common dir.
git_common="$(cd "$tree" && cd "$(git rev-parse --git-common-dir)" && pwd)"

suffix=""
platform_args=()
if [ "$amd64" -eq 1 ]; then
  # A target dir shared across arches fails at run time with `exec format error`
  # rather than rebuilding, so each arch gets its own volumes (and image tag: one
  # local tag holds one platform).
  suffix="-amd64"
  platform_args=(--platform linux/amd64)
fi

# Tagged by the recipe's hash, so editing the recipe builds a new image.
dockerfile="FROM rust:1
RUN apt-get update -qq && apt-get install -y -qq --no-install-recommends cmake \\
 && rm -rf /var/lib/apt/lists/*"
short_hash() { git hash-object --stdin | cut -c1-12; }
image="ferx-linux-test:$(printf '%s' "$dockerfile" | short_hash)$suffix"
target_volume="ferx-linux-target-$(printf '%s' "$tree" | short_hash)$suffix"
min_free_gb="${FERX_LINUX_MIN_FREE_GB:-30}"
if ! [[ "$min_free_gb" =~ ^[0-9]+$ ]]; then
  echo "linux-test: FERX_LINUX_MIN_FREE_GB must be a whole number of GB" >&2
  exit 2
fi

cargo_cmd="cargo$(printf ' %q' "$@")"

# Runs inside the container. `%q`-quoted values are substituted on the host.
inner="stop() { kill -TERM -1 2>/dev/null; wait; exit \"\$1\"; }
trap 'stop 130' INT
trap 'stop 143' TERM
(
set -euo pipefail
tar -C /ro --exclude=./target --exclude=./.git --exclude=./.claude --exclude=./.cargo -cf - . \\
  | { mkdir -p /src && tar -C /src -xf -; }
printf 'gitdir: %s\\n' $(printf '%q' "$git_dir") > /src/.git
git config --global --add safe.directory '*'
if [ $min_free_gb -gt 0 ] && [ -z \"\$(ls -A /target)\" ]; then
  free_gb=\$(( \$(df -Pk /target | awk 'NR==2 {print \$4}') / 1048576 ))
  if [ \"\$free_gb\" -lt $min_free_gb ]; then
    echo \"linux-test: cold build into an empty target volume needs ~25 GB; the Docker VM has \$free_gb GB free (< $min_free_gb). Remove stale ferx-linux-target-* volumes, or set FERX_LINUX_MIN_FREE_GB=0\" >&2
    exit 2
  fi
fi
cd /src
rustup toolchain install >/dev/null 2>&1 \\
  || echo 'linux-test: rustup toolchain install failed (offline?); using the toolchain the rustup volume holds' >&2
echo \"ferx-platform: Linux/\$(uname -m) \$(ldd --version 2>&1 | sed -n 1p) \$(rustc -V)\"
set +e
$cargo_cmd 2> >(tee /tmp/cargo.stderr >&2)
code=\$?
wait
if [ \"\$code\" -ne 0 ] && grep -q 'SIGKILL' /tmp/cargo.stderr; then
  echo 'linux-test: a process was SIGKILLed (likely out of memory) — lower --jobs or raise Docker'\"'\"'s memory' >&2
fi
exit \"\$code\"
) &
wait \$!"

docker_argv=(
  "$docker_bin" run --rm --label ferx.linux-test
  "${platform_args[@]+"${platform_args[@]}"}"
  -v "$tree:/ro:ro"
  -v "$git_common:$git_common:ro"
  -v "$target_volume:/target"
  -v "ferx-linux-registry$suffix:/usr/local/cargo/registry"
  -v "ferx-linux-rustup$suffix:/usr/local/rustup"
  -e CARGO_TARGET_DIR=/target
  -e RAYON_NUM_THREADS=1
  -e "CARGO_BUILD_JOBS=$jobs"
  "$image"
  bash -c "$inner"
)

if [ "$dry_run" -eq 1 ]; then
  echo "# image $image, built on first use from:"
  printf '%s\n' "$dockerfile"
  echo "# docker command:"
  printf '%q ' "${docker_argv[@]:0:${#docker_argv[@]}-1}"
  printf '"$inner"\n'
  echo "# inner script (\$inner):"
  printf '%s\n' "$inner"
  exit 0
fi

if ! command -v "$docker_bin" >/dev/null 2>&1; then
  echo "linux-test: docker not found ('$docker_bin' is not an executable on PATH; set FERX_DOCKER)" >&2
  exit 2
fi
if ! "$docker_bin" info >/dev/null 2>&1; then
  echo "linux-test: docker daemon not reachable (docker info failed) — start the Docker daemon and retry" >&2
  exit 2
fi

if ! "$docker_bin" image inspect "$image" >/dev/null 2>&1; then
  echo "linux-test: building $image (once; rust:1 plus cmake)" >&2
  printf '%s\n' "$dockerfile" \
    | "$docker_bin" build -q "${platform_args[@]+"${platform_args[@]}"}" -t "$image" - >/dev/null \
    || { echo "linux-test: docker build of $image failed" >&2; exit 2; }
fi

exec "${docker_argv[@]}"
