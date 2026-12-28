#!/usr/bin/env bash
#
# Run the fast CI gates locally, so "green on my machine" means what CI means.
# `--help` prints usage; this header is the why.
#
# This is #1157. `.github/workflows/ci.yml` invokes THIS SCRIPT for its `Check`,
# `Clippy` and `Format` jobs, which is the entire point: a script that merely
# *documents* the commands drifts the first time somebody edits the workflow, so
# CI has to actually execute it. Same contract as `tools/update-public-api.sh`,
# whose header makes the same argument for the public-API baseline.
#
# It exists because a green test suite is NOT a green build in this repo. The
# feature sets below are not nested: `cargo test --features ci,survival` compiles
# neither the `nn`-gated nor the `slow-tests`-gated source, so a file behind those
# cfgs can be broken while the whole suite passes. On #1133 that let one struct
# literal in `src/estimation/nn_theta_gradient_tests.rs` turn three CI jobs red
# after a local run of 158 binaries / 4634 tests reported clean:
#
#     error[E0063]: missing fields `reset_covariates` and `reset_occasions`
#                   in initializer of `types::Subject`
#
# Cost: the matrix is compile-only or near it, so warm it is fast — measured on a
# warm `target/` here, the full default run was 34s (fmt 13 · check 8 · clippy 2 ·
# public-api 15), and that was with two other cargo jobs competing for the lock.
# Cold it is a dependency build like any other; run `check` alone while iterating.
#
# If you ever time this and get minutes for the same work, check for a concurrent
# cargo FIRST. Cargo serialises on a per-`target/` lock, and a build running in a
# sibling worktree blocks this one behind a single line of output — that is not
# preflight being slow, and it inflated an early measurement of this script
# several-fold. `CARGO_TARGET_DIR` isolates it if you need a clean number.
set -euo pipefail

# Resolved BEFORE the `cd`, so `--help` and the group table work from any cwd.
script_path="${BASH_SOURCE[0]}"
repo_root="$(cd "$(dirname "$script_path")/.." && pwd)"
cd "$repo_root"

# Mirror `ci.yml`'s workflow-level `RUSTUP_TOOLCHAIN: stable`
# (`tests/preflight_owns_the_fast_gates.rs` pins the two equal).
#
# `rust-toolchain.toml` says `stable`, but it is NOT the last word: an inherited
# `RUSTUP_TOOLCHAIN`, or a `rustup override` on this directory or any parent,
# both beat it. Measured in this repo — `RUSTUP_TOOLCHAIN=stable cargo fmt
# --version` reports `rustfmt 1.9.0-stable` where a nightly override reports
# `1.10.0-nightly`. Running the fast gates on a channel CI never uses is the
# exact local/CI split this script exists to remove, and clippy is where it
# bites: the lint set differs by channel (nightly's `unused` group is larger).
#
# `:-` so a caller who sets it deliberately (bisecting a toolchain regression,
# say) still wins.
export RUSTUP_TOOLCHAIN="${RUSTUP_TOOLCHAIN:-stable}"

# ── The group list ──────────────────────────────────────────────────────────
# The ONE place groups are enumerated. Argument validation, the default
# selection, `--help` and the driver all read this array, so adding a group is
# one entry here plus its `group_<name>` function — and a mismatch between the
# two is a startup error, not a group that silently never runs.
#
# NOT named `GROUPS`: bash maintains a special array of that name holding the
# current user's numeric group IDs, and it wins. The first draft used it and
# every group name silently became a GID — `unknown group 'check' — expected one
# of: 20 12 61 ...`.
ALL_GROUPS=(changelog licenses fmt check clippy rustdoc docs patterns public-api debug-assertions release-semantics no-search)

# Groups that are NOT in the default selection.
#
# Every other group is a compile or a lint — seconds on a warm `target/`, which
# is what makes a no-argument run something you do before every push. A group
# that RUNS the unit suite is a different order of cost (its own profile hash,
# so its own full build, and then the tests), and folding it into the default
# would turn `tools/preflight.sh` from a pre-push habit into a coffee break. So
# they are opt-in by name — `tools/preflight.sh debug-assertions` — and CI runs
# each of them, which is where they have to be green.
#
# The two are a PAIR, and the pairing is the point: `debug-assertions` builds
# `ci-cov` (guards live), `release-semantics` builds `ci-fast` (guards compiled
# out, release overflow semantics). Several tests assert one thing under a live
# guard and another without one, so a mode nothing builds is a set of assertions
# nothing checks — which is exactly what #1248 briefly did to the guards-off side
# before review caught it (#1293).
#
# `debug-assertions` is the one group with NO dedicated CI job, since #1248 retired
# `Tests (debug-assertions)`. The property it checks did not go away with the job:
# it moved into `[profile.ci-cov]`, which both coverage jobs build under. So the
# guard test asserts the PROFILE for it rather than a job name.
# `release-semantics` does have a job, because no coverage job builds `ci-fast`
# any more. Both directions are pinned in
# `tests/preflight_owns_the_fast_gates.rs`.
#
# `no-search` (#3187) is the third, and not part of the pair: it RUNS the `ferx-cli`
# tests on the build without model search, and asserts that build's dependency graph.
# Its compile and lint halves sit in `check` and `clippy`, which are default.
#
# `--help` and `--list` still enumerate them, and that test pins this array, so an
# opt-in group cannot quietly become a group that nothing ever runs.
OPT_IN_GROUPS=(debug-assertions release-semantics no-search)

is_opt_in() {
  local candidate="$1" g
  for g in "${OPT_IN_GROUPS[@]}"; do
    if [ "$g" = "$candidate" ]; then
      return 0
    fi
  done
  return 1
}

# `ALL_GROUPS` minus `OPT_IN_GROUPS`, in `ALL_GROUPS` order. Derived rather than
# written out a second time: a group added to one list and forgotten in the other
# is the failure mode this whole script exists to avoid.
DEFAULT_GROUPS=()
for g in "${ALL_GROUPS[@]}"; do
  if ! is_opt_in "$g"; then
    DEFAULT_GROUPS+=("$g")
  fi
done


usage() {
  cat <<EOF
Run the fast CI gates locally, so "green on my machine" means what CI means.

  tools/preflight.sh              every fast gate, cheapest first
  tools/preflight.sh check        just the cargo check matrix (tight edit loop)
  tools/preflight.sh fmt clippy   any subset, in the order you name them
  tools/preflight.sh --list       print the commands without running them

Groups: ${ALL_GROUPS[*]}
Default: ${DEFAULT_GROUPS[*]}  (in that order)

Opt-in, i.e. NOT in a no-argument run: ${OPT_IN_GROUPS[*]}. \`debug-assertions\`
RUNS the Tier-1 suite on \`--profile ci-cov\` (#344, #1248) — \`ci-fast\` plus
\`debug-assertions\`/\`overflow-checks\`, the profile the two coverage jobs build
under. \`release\`, \`ci-test\` and \`ci-fast\` all leave the guards off, so every
\`debug_assert!\` compiles to nothing there and its invariant goes unchecked. It
is a build plus a test run rather than seconds of compile, so you name it when
you want it; CI covers the same ground inside its coverage jobs on every PR.

\`release-semantics\` is its mirror: the same Tier-1 suite on \`--profile ci-fast\`,
where the guards are compiled out and overflow wraps — the way a user's build
behaves. Both matter, and neither substitutes for the other: several tests assert
one thing under a live guard and another without it. CI runs this one as
\`Tests (release semantics)\`.

NOT covered by the DEFAULT set: the test jobs. \`cargo check --tests\` COMPILES
the test targets but runs nothing, so \`Tests + coverage (core)\` can still go red
after a green preflight. The default set gates compilation and lint, not
behaviour. Exceptions: \`docs\` and \`patterns\`, whose gates ARE their test
runs (a walk over \`docs/\`, and a parse of the test code against
\`tools/lint-rules/\` — not a fit), and the opt-in suites above.

\`no-search\` RUNS the \`ferx-cli\` tests on the binary built without its
\`search\` feature (#3187), and asserts that build does not depend on
\`ferx-search\`. CI runs it as \`No-search build\`.

\`changelog\` compiles nothing: it validates the \`changelog.d/\` fragments
(#1545). Whether a PR needs one is \`tools/changelog.sh require\`, run in CI by
\`changelog.yml\`, since only the PR knows its diff and labels.
EOF
}

is_group() {
  local candidate="$1" g
  for g in "${ALL_GROUPS[@]}"; do
    if [ "$g" = "$candidate" ]; then
      return 0
    fi
  done
  return 1
}

LIST_ONLY=0
SELECTED=()

for arg in "$@"; do
  case "$arg" in
    --list)
      LIST_ONLY=1
      ;;
    -h | --help)
      usage
      exit 0
      ;;
    -*)
      echo "preflight: unknown flag '$arg' (try --help)" >&2
      exit 2
      ;;
    *)
      if is_group "$arg"; then
        SELECTED+=("$arg")
      else
        echo "preflight: unknown group '$arg' — expected one of: ${ALL_GROUPS[*]}" >&2
        exit 2
      fi
      ;;
  esac
done

# Cheapest first, so a formatting slip fails in seconds rather than after a
# full compile. CI calls one group per job, so this order only affects local runs.
if [ ${#SELECTED[@]} -eq 0 ]; then
  SELECTED=("${DEFAULT_GROUPS[@]}")
fi

# ── Plumbing ────────────────────────────────────────────────────────────────
# `CI_JOB` names the workflow job a failure would have shown up in, so the error
# teaches the local-command → CI-job mapping instead of just failing.
CI_JOB=""
CURRENT_GROUP=""

die() {
  echo >&2
  echo "────────────────────────────────────────────────────────────────────────────" >&2
  echo "preflight FAILED in group '$CURRENT_GROUP'." >&2
  echo "  command:  $*" >&2
  # The driver blanks CI_JOB before each group, so an empty one here means the
  # group function never set it — say so rather than name a job that is not the
  # one that would go red. Before the driver blanked it, a group that forgot the
  # assignment silently inherited the PREVIOUS group's job name, which is a
  # diagnostic that confidently points at the wrong place.
  if [ -n "$CI_JOB" ]; then
    echo "  CI job:   $CI_JOB — this is what would have gone red on the PR." >&2
  else
    echo "  CI job:   (group '$CURRENT_GROUP' sets no CI_JOB — fix that in the script)" >&2
  fi
  echo "────────────────────────────────────────────────────────────────────────────" >&2
  exit 1
}

# `run` NEVER returns to its caller on failure — it exits the script.
#
# That is load-bearing, not style. The first version of this file returned a
# status and left the caller to propagate it, through a group function, through
# a `case ... esac || { ...; exit 1; }` in the driver. Bash suspends `errexit`
# for every command of an AND-OR list but the last, and propagates that
# suspension into the whole body of a function called in that context — so the
# `return 1` stopped nothing, each group reported its LAST command's status, and
# four of the five `cargo check` lines (including `ci,nn,slow-tests`, the one
# that would have caught #1133) could fail with the script printing
# "preflight OK" and exiting 0. Exiting from here deletes the propagation path
# instead of fixing one link in it: there is no caller left that can drop the
# status, whatever `errexit` is doing at the call site.
#
# `tests/preflight_owns_the_fast_gates.rs` pins this by failing each command
# position in turn behind a fake `cargo` and asserting a non-zero exit.
run() {
  echo
  echo "  \$ $*"
  if [ "$LIST_ONLY" -eq 1 ]; then
    return 0
  fi
  "$@" || die "$*"
}

# ── Groups ──────────────────────────────────────────────────────────────────

group_changelog() {
  CI_JOB="Changelog"
  # Every `changelog.d/` fragment is a well-formed single bullet in a known
  # category, and CHANGELOG.md's `[Unreleased]` is empty (#1545). No cargo at
  # all — a shell walk over one directory — so it runs first. Whether a PR that
  # needs a fragment HAS one is a different question, about the diff rather than
  # the tree; that is `tools/changelog.sh require`, run by
  # `.github/workflows/changelog.yml` because it needs the PR's labels.
  run tools/changelog.sh check
}

group_licenses() {
  CI_JOB="Licenses"
  # #3183: ferx-search is LGPL-3.0-or-later, the rest MIT, and every crate
  # tarball must carry its own texts (the 0.4.0 ferx-tools and ferx-cli
  # tarballs had none). Checks the `license` fields, the SPDX headers, the
  # license files in `cargo package --list`, and that
  # crates/ferx-cli/THIRD-PARTY-NOTICES.txt (`ferx --licenses`) matches
  # Cargo.lock. No compile.
  run tools/check-licenses.sh
}

group_fmt() {
  CI_JOB="Format"
  # `--all`: without it `cargo fmt` touches only the root package, so
  # the workspace members go unchecked (#1114).
  #
  # No `+stable`: `rust-toolchain.toml` pins the channel locally and the
  # workflow exports `RUSTUP_TOOLCHAIN: stable`. `.githooks/pre-commit` calls
  # THIS group rather than repeating the command, so the hook, the local gate
  # and CI are one owner.
  run cargo fmt --all -- --check
}

group_check() {
  CI_JOB="Check"

  # Both engine crates (#3041): `ferx-model` is a dependency of `ferx-core`, so a root-only
  # `cargo check --tests` would compile its library but never its own unit tests. The two
  # share feature names (ferx-core forwards each to ferx-model), so one feature list fits both.
  run cargo check -p ferx-core -p ferx-model --tests --no-default-features --features ci

  # `tests/tte_convergence.rs` is gated on BOTH `survival` and `slow-tests`, and no
  # other per-PR job sets both — so those Tier-3 TTE tests compile in *neither*.
  # Without this a renamed public API or changed `FitResult` field lands green and
  # only breaks the nightly slow-tests run, decoupled from the offending PR.
  # Compile-only: the tests themselves run in `slow-tests.yml` per the tier rules.
  # (#441 review finding #3.)
  run cargo check -p ferx-core -p ferx-model --tests --no-default-features --features ci,survival,slow-tests

  # This is also what COMPILE-GATES the whole feature-gated surface. The
  # `Tests + coverage (TTE/CTMM endpoints)` job builds only the handful of endpoint
  # test binaries, so a break in any *other* file under `--features ci,markov`
  # (which implies `survival`) is caught here in ~1 min, rather than by an 18-min
  # instrumented build.
  run cargo check -p ferx-core -p ferx-model --tests --no-default-features --features ci,markov

  # Same rationale for `nn`, with `slow-tests` folded in for the same reason as the
  # survival line — but the double-gated bodies are in `src/`, not `tests/`.
  # `src/nn/mod.rs`'s test module carries three `#[cfg(feature = "slow-tests")]`
  # items (`l2_shrinks_weights_and_modulator_variation` and its two helpers),
  # `#[cfg]`ed out rather than `#[ignore]`d because codecov measures `src/` and an
  # ignored body would read as missed patch lines (#293). Their own doc comment
  # names THIS command as what catches their bit-rot, and no other per-PR job
  # enables `nn` and `slow-tests` together. (The comment here used to cite
  # `tests/nn_fit_smoke.rs` / `tests/nn_fit_convergence.rs`; both dropped their
  # `#![cfg(feature = "slow-tests")]` in 7796919d and are now `nn`-only — #1446.)
  # One cheap check covers the whole `nn` surface — `src/nn`, the `[covariate_nn]`
  # parser, the θ-gradient module, and every nn-gated test file. This is the exact
  # line that would have caught #1133's E0063, and #1446's E0425, before the push.
  run cargo check -p ferx-core -p ferx-model --tests --no-default-features --features ci,nn,slow-tests

  # The workspace members (#1114). `-p` rather than `--workspace` so the `ferx-core`
  # targets above are not rebuilt, and the feature is package-qualified
  # (`ferx-core/ci`) because `ci` belongs to `ferx-core`, not to the members — a
  # bare `--features ci` here fails outright with "none of the selected packages
  # contains this feature". Qualified this way it resolves to the SAME feature set
  # as the lines above, so the members link the rlib already built instead of
  # forcing a second `ferx-core` compile under a different feature hash.
  #
  # `ferx-cli/search` by name: `--no-default-features` reaches every selected package,
  # so without it the eight search subcommands and their tests drop out of this line
  # with the line still green (#3187).
  run cargo check -p ferx-tools -p ferx-search -p ferx-cli --tests --no-default-features --features ferx-core/ci,ferx-cli/search

  # The other side of that feature: the binary built WITHOUT model search (#3187), so a
  # search-only import or helper left ungated in `ferx-cli` fails here, not in the first
  # downstream build that turns `search` off. Same `ferx-core/ci` hash as above.
  run cargo check -p ferx-cli --tests --no-default-features --features ferx-core/ci
}

group_clippy() {
  CI_JOB="Clippy"

  # Library code must not call the operating system's math library: its last bit differs
  # between macOS and Linux, and a fit with it (`clippy.toml`, `ferx_model::math`). Denied on
  # the `--lib` lines, which see no test code. Test code may use the system's functions, so
  # the lines that lint it switch the two lints off rather than print every use.
  local PORTABLE_MATH="-Dclippy::disallowed_methods -Dclippy::disallowed_types"
  local TEST_MATH="-Aclippy::disallowed_methods -Aclippy::disallowed_types"

  # `-Dunused` is what makes this a GATE rather than a log, and it is the whole of
  # #1470.
  # `cargo clippy` exits 0 on every warn-level diagnostic: only clippy's
  # `correctness` group is deny-by-default, which is why #1023 caught 6
  # `approx_constant` findings — those were ERRORS. Everything else is printed and
  # waved through, rustc's own lints included. Measured on `origin/main` at bd6785b:
  # this group printed `warning: unused import: `individual_nll_into``
  # (src/estimation/saem.rs:18, left behind by #1452 when it moved the SAEM E-step onto
  # `individual_nll_prepared`), then printed `preflight OK` and exited 0. The gate saw
  # the defect and reported green — so the local run and the CI job agreed, on the
  # wrong answer, across the six commits that landed on `main` after it.
  #
  # Why the `unused` GROUP and not `-Dwarnings`. `-Dwarnings` is not reachable from
  # here: the ferx-core command alone PRINTS 819 warn-level clippy findings today —
  # 272 `field_reassign_with_default`, 74 `too_many_arguments`, 67 `type_complexity`,
  # 55 `doc_lazy_continuation`, 51 `neg_cmp_op_on_partial_ord`, … — so denying
  # everything would be an 800-finding cleanup wearing a CI change as a hat. (Count
  # the printed diagnostics, not cargo's per-unit counters: those read 356 for `lib`
  # and 579 for `lib test`, and 354 of the second number is the first counted again,
  # so adding them overstates the total by a third. Measured that way once here, and
  # the corrected figures are the ones above.) It would also put a MOVING surface in
  # the gate: clippy's warn-level lint set grows with every toolchain roll (see the
  # note below), so an unrelated PR would go red on a lint that did not exist when it
  # was opened. `unused` is smaller on the first count and SLOWER, not still, on the second.
  # Measured with `rustc -W help` on the three toolchains installed here: the group holds
  # 23 lints on `stable` and on `nightly-2026-05-29`, and 25 on the `nightly` of
  # 2026-08-29 — `repeated_reprs` and `unreachable_cfg_select_predicates` joined it
  # inside three months of the nightly channel (CI ran nightly until #3238). So the argument is blast radius and recovery, not
  # stasis: a couple of lints a quarter, each stating that one item is unused, where the
  # fix is deleting the item rather than an 800-finding cleanup. Do not write this down as
  # "long-stable" again — one `rustc -W help` is the measurement.
  #
  # Two consequences worth knowing before you hit one. Denying a GROUP also promotes its
  # allow-by-default members: `unused_extern_crates` and `unused_macro_rules` are `allow`
  # in `rustc -W help` but in `unused`, so a `macro_rules!` arm nothing invokes is an
  # error here even though a plain build never mentions it. And `dead_code` never
  # fires on a `pub` item and counts a test-only reader as a use under `--all-targets` —
  # which is exactly what the two `#[cfg(test)]`s in #1470 rely on, and the reason a green
  # run means "nothing unused among non-`pub` items", not "no dead code". The tree is
  # clean under all of that: the findings it had were the saem.rs import above, a
  # `JointPkTteSolve` field only a test reads (`src/stats/likelihood.rs`) and
  # `MstepScoreSa::failure_total`, all three resolved in #1470.
  #
  # It rides in the argument vector, after `--`, for two reasons. `run` echoes `$*`, so
  # `--list` shows what will actually run (the same argument `group_rustdoc` makes for
  # its `env RUSTDOCFLAGS=` form). And cargo applies `--` args only to the packages it
  # is building, never to registry dependencies, so unlike `RUSTFLAGS=-Dunused` this
  # changes no dependency fingerprint and forces no second dependency build. Measured:
  # adding the flag re-checked `ferx-core`, `ferx-tools` and `ferx-cli` and not one of
  # the ~80 registry crates.
  #
  # What it does NOT cover: `slow-tests` is off here, so an unused item inside a
  # `slow-tests`-gated body is still invisible. Denying it would also be wrong — the
  # scheduled slow-tests job that compiles that code is where it is used.
  #
  # `markov` and `nn` so the CTMM module and the covariate-NN / DCM stack are linted
  # too (both compiled out of the base `ci` build). `markov = ["survival"]`, so this
  # covers the whole non-Gaussian endpoint surface as well.
  #
  # `--all-targets` is load-bearing. Without it the default target selection covers
  # only lib and bins, and roughly a third of this repo — every `#[cfg(test)]`
  # module, every sibling `*_tests.rs`, and all of `tests/` — gets no lint coverage.
  # That gap hid 6 `approx_constant` ERRORS (not warnings) that the default
  # invocation exits 0 on (#1023).
  #
  # NOTE: CI installs the CURRENT stable every run, so after a stable release its
  # lint set is newer than a local toolchain you have not updated — one of those 6
  # (`EULER_GAMMA`, `src/stats/special.rs`) is invisible to an old clippy. Run
  # `rustup update stable` before trusting a green result here.
  run cargo clippy -p ferx-core -p ferx-model --no-default-features --features ci,markov,nn --all-targets -- -Dunused $TEST_MATH

  # The same gate on the feature set ferx-core SHIPS with (`default = []`, which is what
  # ferx-r builds). The line above cannot see it: `markov` implies `survival`, so an item
  # whose only reader is `#[cfg(feature = "survival")]` counts as used there and is dead
  # here. `-Dunused` is not additive across feature sets — a superset build proves
  # nothing about a subset — and the one `check` line without `survival` is a `cargo
  # check`, which denies nothing. That is how four parser items from #1924 (read only by
  # the survival-gated refusal in `api/validation.rs`) warned in every default build for
  # weeks with every gate green (#2075). `ci` alone rather than a bare default build so
  # it shares the `check` group's feature hash; `ci` adds no source of its own.
  #
  # `--lib`, NOT `--all-targets`, and that is the point of the line rather than a speed
  # trade. Under `--all-targets` a `#[cfg(test)]` reader counts as a use, so a
  # production helper that only a test calls still warns in ferx-r's build while this
  # line passes. ferx-r compiles the lib alone; so does this. Test code is linted by
  # the feature-rich `--all-targets` line above.
  run cargo clippy -p ferx-core -p ferx-model --no-default-features --features ci --lib -- -Dunused $PORTABLE_MATH

  # The same no-dev-dependency `--lib` build on every feature ferx-core ships (#3041).
  # ferx-core dev-depends on `ferx-model` with `test-support`, and cargo unifies that
  # feature into any build that compiles a test target — every `check --tests` line, the
  # `--all-targets` line above, every `cargo test`. Several ferx-model types are
  # `#[non_exhaustive]` only when `test-support` is OFF (`WarningCode`, `AdaptiveRule`,
  # `MixtureSpec`, …), so those builds all see them exhaustive: a wildcard-less match or a
  # struct literal in ferx-core compiles there and fails with E0004/E0639 in ferx-r's
  # build. The line above builds without dev-deps but on `ci` alone, so `markov`/`nn`-gated
  # code would slip past it; this line is the one that sees it as ferx-r does.
  run cargo clippy -p ferx-core -p ferx-model --no-default-features --features ci,markov,nn --lib -- -Dunused $PORTABLE_MATH

  # Same package-qualified-feature trick as `check`, so the members reuse the
  # `ferx-core` build the line above just produced. `--tests` here (unlike the
  # ferx-core line) because the members' test code is a meaningful share of their
  # line count while they are still small.
  #
  # The `--` args reach EVERY `-p` package, not just the last one — worth stating
  # because the opposite would make half this line decoration, and it is not obvious
  # from cargo's docs. Verified by injecting an unused import into each crate on its
  # own: ferx-tools alone and ferx-cli alone each give `error: unused import` and
  # exit 101 from this exact command.
  # `ferx-cli/search` for the reason given in `group_check` (#3187).
  run cargo clippy -p ferx-tools -p ferx-search -p ferx-cli --tests --no-default-features \
    --features ferx-core/ci,ferx-core/markov,ferx-core/nn,ferx-cli/search -- -Dunused $TEST_MATH

  # The no-search binary (#3187). `-Dunused` is the point: an item read only by a search
  # subcommand is dead here, and `-Dunused` is per feature set, so the line above cannot
  # see it. `ferx-core/ci` alone shares the `--lib` line's ferx-core build.
  run cargo clippy -p ferx-cli --tests --no-default-features --features ferx-core/ci -- -Dunused $TEST_MATH

  # The members' library code under the same ban.
  run cargo clippy -p ferx-tools -p ferx-search --lib --no-default-features \
    --features ferx-core/ci,ferx-core/markov,ferx-core/nn -- -Dunused $PORTABLE_MATH
}

group_docs() {
  CI_JOB="Docs lint"
  # The structural gate on `docs/**/*.qmd` (#1163): section size, heading levels,
  # duplicate anchors, dead internal links. `docs-lint` depends on nothing — not
  # even `ferx-core` — so this group is a seconds-long compile and never touches
  # the cache the other groups warm.
  #
  # This is the one group that also RUNS its tests rather than only compiling
  # them: the corpus check IS the gate, and it is a filesystem walk, not a fit.
  run cargo test -p docs-lint

  # `docs-lint` is outside the `Clippy` group's package list (which is scoped to
  # `ferx-core` and the library/CLI members), so without this line the crate would be
  # linted by nothing. Cheap: the compile above already warmed it.
  #
  # `-Dunused` for the same reason as `group_clippy`, and it has to be repeated here
  # rather than inherited: this is a separate `cargo clippy` invocation, so a crate
  # whose lint coverage exists only because of this line would otherwise keep exactly
  # the exit-0 hole #1470 closed everywhere else.
  run cargo clippy -p docs-lint --all-targets -- -Dunused
}

group_patterns() {
  CI_JOB="Patterns lint"
  # Source-pattern lints (#2634), rule files and the shrink-only baseline under
  # `tools/lint-rules/`. `nan-fold` lints test code; `recorded-value-read` (#2786) lints
  # `src/` production code for a `.plain()` value read a recording could reach, and starts at
  # zero (nothing for it in the baseline). Both run in `cargo test -p patterns-lint`.
  #
  # (`nan-fold`, in detail:) The first rule is `nan-fold`: a
  # `x = x.max(e)` / `.fold(…, f64::max)` in a test discards NaN, so the
  # assertion passes on the finite rows and a solver returning NaN goes green —
  # the hole AGENTS.md documents and `pktte_tdep_nonmem_anchor` shipped with.
  #
  # Same shape as the `docs` group, for the same reason: the corpus check IS a
  # test (`crates/patterns-lint/tests/patterns_corpus.rs`), a parse of the source tree
  # rather than a fit, so running it is the gate. The crate depends on no
  # workspace crate (only `syn`), so this never touches the `ferx-core` build.
  run cargo test -p patterns-lint

  # Outside the `Clippy` group's package list, like `docs-lint`; `-Dunused` for
  # the same reason as there.
  run cargo clippy -p patterns-lint --all-targets -- -Dunused
}

group_rustdoc() {
  CI_JOB="Rustdoc"
  # `env RUSTDOCFLAGS=...` rather than a `RUSTDOCFLAGS=... run cargo ...` prefix.
  # Both reach rustdoc — bash exports an assignment prefix into the function and
  # on to the child — but `run` echoes `$*`, and the prefix form is not part of
  # `$*`. `--list` would then print a `cargo doc` line that does NOT fail on
  # warnings, which is the one thing `--list` exists to tell you truthfully. The
  # `env` form is in the argument vector, so what is printed is what runs.
  #
  # `-Dwarnings` unspaced for the same reason: it survives copy-paste without
  # quoting.
  #
  # One feature set, unlike `check`'s five, and that is not an oversight:
  # `markov` implies `survival` and `slow-tests` gates only `#[cfg_attr(...)]`
  # test attributes, so `ci,markov,nn` IS the union of the production cfgs. The
  # non-nesting trap that makes `check` a matrix does not exist here. (Clippy
  # takes this same set for the same reason.)
  #
  # `cargo doc` documents the library only — `#[cfg(test)]` modules and sibling
  # `*_tests.rs` files are not rustdoc'd, so a doc link in test code is not
  # gated. That is fine: it renders nowhere.
  run env RUSTDOCFLAGS=-Dwarnings cargo doc -p ferx-core -p ferx-model --no-deps --no-default-features \
    --features ci,markov,nn

  # The members, for the same reason clippy checks them separately (#1114):
  # a workspace-root `cargo doc` documents only the root package, so
  # `ferx-tools`, `ferx-search` and `ferx-cli` would be gated by nothing.
  run env RUSTDOCFLAGS=-Dwarnings cargo doc -p ferx-tools -p ferx-search -p ferx-cli --no-deps \
    --no-default-features --features ferx-core/ci,ferx-core/markov,ferx-core/nn,ferx-cli/search
}

group_public_api() {
  CI_JOB="Public API baseline"
  # Owns its own pinned nightly and pinned `cargo-public-api`, and self-installs
  # both — so the FIRST run of this group downloads a toolchain and builds
  # rustdoc JSON from cold. For a tight edit loop name the groups you want
  # (`tools/preflight.sh check clippy`); this one is in the default set because
  # forgetting it is how a widened surface reaches the PR.
  #
  # Regenerate with `tools/update-public-api.sh` (no `--check`) when a widening
  # is intended, and say in the PR which tool needs each added item.
  run tools/update-public-api.sh --check
}

group_debug_assertions() {
  CI_JOB="Tests + coverage (core k/4) / Tests + coverage (TTE/CTMM endpoints)"
  # #344, as folded into #1248. The `debug_assert!` guards used to be dead in
  # every CI job: `ci-test` and `ci-fast` both `inherits = "release"`, so all ~180
  # of them compiled to nothing. That was not theoretical — a real off-by-one in
  # `compute_max_stack` (`src/parser/model_parser.rs`) tripped its own
  # `debug_assert!` on any expression containing an `if`, and four lib tests
  # panicked under the dev profile while CI stayed green through the whole thing
  # (fixed in #342).
  #
  # #344 closed that with a dedicated `Tests (debug-assertions)` job on the DEV
  # profile. #1248 retired that job and put the guards where the coverage is
  # measured instead, via `[profile.ci-cov]` (`ci-fast` + `debug-assertions` +
  # `overflow-checks`). Two reasons, both measured:
  #
  #  * the dev-profile job cost 32-42 min of CI, the critical path and ~2x the
  #    next-longest job, while `ci-cov` costs essentially nothing on top of the
  #    coverage jobs that had to run anyway (`--workspace --tests`: 133 s with the
  #    guards off, 133 s with `debug-assertions`, 147 s with `overflow-checks` too);
  #  * on a release-derived profile the guards' condition lines are regions that
  #    can never execute, so every multi-line `debug_assert!` was permanently-missed
  #    patch lines against the 90% Codecov gate (#1248). Running them under the
  #    coverage profile flips 63 such lines from 0 to >0 in `--lib` scope alone.
  #
  # So this group now builds `--profile ci-cov` — the SAME profile CI measures
  # under — rather than the dev default. It is also why the group is much cheaper
  # than it was: release-optimised fits, not unoptimised ones.
  #
  # `--lib` only: Tier-1 unit tests, which is where the guards live
  # (`debug_assert!` sits next to the invariant, in `src/`). CI additionally runs
  # them across the `tests/` binaries, because its coverage jobs pass `--tests`
  # anyway; compiling 120-odd of those locally is the cost this group avoids.
  #
  # `env FERX_REQUIRE_DEBUG_ASSERTIONS=1` in the ARGUMENT VECTOR, not as a shell
  # assignment prefix and not an `export` up in this function. Both of those would
  # reach the child just the same, but `run` echoes `$*`, so only this form appears
  # in `--list` — and what `--list` prints is what the guard test can assert and
  # what a developer can copy. Same reasoning as `RUSTDOCFLAGS` in `group_rustdoc`.
  #
  # It arms `debug_assertion_canary` (`src/lib_tests.rs`), which fails the run if
  # `debug_assert!` turns out to compile to nothing. Without it this whole group is
  # an invariant held by ABSENCE — nothing in `cargo test --lib --features ci`
  # distinguishes a build with the guards live from one without, so a
  # `[profile.ci-cov] debug-assertions = false`, a stray
  # `CARGO_PROFILE_CI_COV_DEBUG_ASSERTIONS`, or a `--profile` that quietly reverted
  # to `ci-fast` would neuter it with every test still green. The canary is opt-in
  # precisely because every OTHER job legitimately runs with the guards off.
  run env FERX_REQUIRE_DEBUG_ASSERTIONS=1 cargo test --lib -p ferx-core -p ferx-model --profile ci-cov \
    --no-default-features --features ci

  # The feature-gated surface, for the same non-nesting reason `check` is a matrix
  # rather than one line: `--features ci` compiles neither `src/survival`,
  # `src/markov`, `src/categorical` nor `src/nn`, and all four carry
  # `debug_assert!`s. Without this line their guards would be as dead here as they
  # were in every job before #1248. `markov` implies `survival`, so `ci,markov,nn`
  # is the union of the production cfgs — the same set `clippy` and `rustdoc` take,
  # and for the same reason. In CI this half is the endpoints coverage job.
  run env FERX_REQUIRE_DEBUG_ASSERTIONS=1 cargo test --lib -p ferx-core -p ferx-model --profile ci-cov \
    --no-default-features --features ci,markov,nn
}

group_release_semantics() {
  CI_JOB="Tests (release semantics)"
  # The guards-OFF half of the pair, and the reason it exists is #1293 review
  # feedback on #1248. Pointing both coverage jobs at `ci-cov` fixed the coverage
  # ceiling but left NO per-PR job running the crate with `debug_assertions = false`
  # and release overflow semantics — which is what a user actually runs. Before
  # #1248 the coverage jobs themselves were that lane; afterwards the only
  # guards-off runs were the scheduled/post-merge `ci-test` ones, so a release-only
  # regression could merge green.
  #
  # It bites hardest on the tests #1248 rewrote. `continuous_value()` and
  # `max_scaled_deviation()` each have two correct behaviours — panic under a live
  # guard, NaN fallback without one — and the NaN arm is the documented user
  # behaviour. Under `ci-cov` only the panic arm runs.
  #
  # `--lib` on the DEFAULT features (`ci` is a no-op): the endpoints coverage job runs
  # the same unit tests on `ci,markov,nn` with the guards on, so between them each PR
  # covers both feature sets and both guard states with two runs, not three (`core` ran
  # them a third time). The tests that exist only without a feature run here. Guards off
  # WITH the features is nightly (`slow-tests.yml`, `ci-test`): `markov` daily, all of
  # `nn` on Sundays.
  # It does NOT restore guards-off `tests/` binaries — those cost the 120-odd
  # binary compile this lane is shaped to avoid, and `slow-tests.yml` plus the
  # nightly coverage job still run them on `ci-test` with the guards off.
  #
  # `ci-fast`, explicitly rather than by omission: the point is release semantics,
  # and the dev default would give neither those nor the optimisation.
  #
  # `env FERX_REQUIRE_NO_DEBUG_ASSERTIONS=1` arms the INVERSE canary
  # (`src/lib_tests.rs`). Without it the lane's value rests on `ci-fast` never
  # acquiring `debug-assertions`, and if it did this job would quietly become a
  # second copy of the coverage jobs with every test still green.
  # `ferx-core` itself at opt-level 0, as `ci-cov` builds it (see `Cargo.toml`); by
  # `--config`, because `ci-fast` also builds the numerical anchors.
  run env FERX_REQUIRE_NO_DEBUG_ASSERTIONS=1 cargo test --lib -p ferx-core -p ferx-model --profile ci-fast \
    --config profile.ci-fast.package.ferx-core.opt-level=0 --no-default-features --features ci
}

group_no_search() {
  CI_JOB="No-search build"
  # `ferx-cli` with its default-on `search` feature OFF (#3187). The compile and lint
  # halves are in `check` and `clippy`; this group holds what they cannot show.
  #
  # The graph first: an unconditional `ferx-search` edge (or a member feature that turns
  # it back on) builds and passes every test below while the binary still carries the
  # whole search layer.
  run tools/no-search-tree.sh

  # The CLI tests on that build: the search names still dispatch, to the
  # built-without-search error, and every other tool behaves as in the default build.
  # The dev profile: the fits these tests run are small (the whole run is ~2 s locally),
  # so an optimised build would cost more compile than it saves.
  run cargo test -p ferx-cli --no-default-features --features ferx-core/ci
}

# ── Drive ───────────────────────────────────────────────────────────────────

# A group named in `ALL_GROUPS` with no `group_<name>` function would print its
# banner and silently run nothing. Fail at startup instead, before any compile.
for g in "${ALL_GROUPS[@]}"; do
  fn="group_${g//-/_}"
  if ! declare -F "$fn" >/dev/null; then
    echo "preflight: internal error: group '$g' has no $fn function" >&2
    exit 3
  fi
done

if [ "$LIST_ONLY" -eq 1 ]; then
  echo "preflight would run (in order):"
fi

for g in "${SELECTED[@]}"; do
  CURRENT_GROUP="$g"
  # Blank per group: see `die`. Leaving the previous group's value in place makes
  # a forgotten assignment invisible instead of loud.
  CI_JOB=""
  echo
  echo "══ $g ═══════════════════════════════════════════════════════════════════"
  # A plain command, deliberately: no `||` here, so nothing suspends `errexit`
  # for the function body. `run` exits on failure anyway; this keeps the driver
  # from re-introducing the swallow if that ever changes.
  "group_${g//-/_}"
done

echo
if [ "$LIST_ONLY" -eq 1 ]; then
  echo "(--list: nothing was executed)"
else
  echo "preflight OK — ${SELECTED[*]}"
  if [ ${#SELECTED[@]} -lt ${#DEFAULT_GROUPS[@]} ]; then
    echo "note: this was a SUBSET. A full run is 'tools/preflight.sh' with no arguments."
  fi
fi
