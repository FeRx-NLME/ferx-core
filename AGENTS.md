# AGENTS.md

This file provides guidance to AI coding agents (Claude Code, Codex, Copilot, and any other tool that reads the [AGENTS.md](https://agents.md) convention) when working with code in this repository.

## Project Overview

ferx-core is a Rust-based Nonlinear Mixed Effects (NLME) modeling engine for population pharmacokinetics/pharmacodynamics, similar to NONMEM. It offers several estimation methods — FOCE/FOCEI (the default family), Laplace/AGQ, SAEM, importance sampling (IMP/IMPMAP), full Bayesian MCMC, and others (`EstimationMethod` in `types.rs`; implementations under `src/estimation/`) — with analytical PK solutions and an ODE solver.

## Code style: parsimony

Prefer the simplest solution that solves the problem.

- Write the least code that does the job correctly. No speculative generality, extra options, or layers that nothing asks for yet.
- Factor shared logic into functions rather than duplicating it. If two code paths compute the same thing, they should call the same function — a second copy will drift (see "two implementations disagree" under Tests). Exception: equal in exact arithmetic is not the same function where float association is pinned (e.g. `variance_at` vs `variance_at_scaled`); read the site comment before merging such a pair.
- Keep functions small and single-purpose; extract a helper when a block *you are already changing* has a nameable job.
- A PR fixes its issue, not the area around it; a neighbouring defect gets its own issue.
- Reuse existing helpers before writing new ones — search the codebase first.
- Delete dead code rather than leaving it commented out or behind a flag nothing enables (feature-gated `nn`/`survival` code is not dead).
- Parsimony governs production code. It is not a reason to drop test assertions, or comments recording a measured number.

## Sibling repositories

The R wrapper package lives at `../ferx-r`. When a sibling `ferx-core` checkout exists, ferx-r's `src/Makevars` patches `ferx-core`, `ferx-tools` and `ferx-search` in from it for that one build, via `tools/sibling-cargo-build.sh` (ferx-r #353). Never hand-write a `[patch]` into ferx-r's `src/rust/.cargo/config.toml`; Makevars truncates that file on every build. When a `pub` API change lands here, expect a matching PR in `ferx-r`.

A "local" ferx-r build may not contain your change:

- It builds whatever is checked out at `../ferx-core`: the main checkout, **not** your `.claude/worktrees/` worktree. (By hand, `FERX_CORE_SIBLING=<abs path>` points the wrapper elsewhere.)
- Run from a ferx-r worktree, it builds the pinned revision unless the `.claude/worktrees/ferx-core` symlink exists there.
- Cargo applies the patch only when the sibling's version **equals** the locked one, so a PR that bumps `version` here makes local ferx-r builds refuse (only one crate matches) or fall back to the pin (neither does) until the lock is bumped.

Read the wrapper's last line: `ferx: the sibling supplied BOTH …` or `ferx: WARNING the sibling was NOT used …`.

ferx-r's **CI** builds from the ferx-core commit pinned in `ferx-r/src/rust/Cargo.lock`. A ferx-r PR that needs a new ferx-core commit must bump that lock via `ferx-r/tools/update-ferx-core-lock.sh` (never a bare `cargo update`, which moves the pin to today's `main` and every registry crate with it); otherwise CI fails with `error[E0603]: ... is private`.

**Downstream repos pin ferx-core transitively.** `ferxtranslate` (and anything built on the R package) pins **ferx-r**, whose `Cargo.lock` pins ferx-core. A merge here reaches them only after two bumps, in order: ferx-r's `Cargo.lock`, then the downstream ferx-r pin. Tell a downstream maintainer that two-step and the current lock rev, never "pin ferx-core at `<sha>`". `ferx-r/src/rust/Cargo.toml` says `branch = "main"`, but **the lock is the pin**:

```bash
git -C ../ferx-r show origin/main:src/rust/Cargo.lock | grep -A2 'name = "ferx-core"'
```

## Worktree isolation

When working on any branch other than `main`, use `EnterWorktree` at the start of the session, so uncommitted WIP from one session cannot contaminate another sharing the same checkout.

## Workspace layout and the public-API boundary

```
ferx-core/                       # repo root = ferx-core package + workspace root
├─ Cargo.toml                    # [package] ferx-core + [workspace] members
├─ src/                          # estimators, fit orchestration, and the public facade
├─ api/                          # both public-API baselines, diffed in CI
└─ crates/
   ├─ ferx-model/                # the model/numerics layer; ferx-core re-exports it (#3041)
   ├─ ferx-tools/                # depends on ferx-core
   ├─ ferx-search/               # depends on ferx-tools and ferx-core
   ├─ ferx-cli/                  # depends on all three; [[bin]] name = "ferx"
   ├─ docs-lint/                 # dev tooling; depends on NOTHING
   └─ patterns-lint/             # dev tooling; test-code lints, depends only on `syn`
```

- **The root package must stay `ferx-core`, and `ferx-tools` and `ferx-search` must stay at `crates/ferx-tools` and `crates/ferx-search`.** ferx-r's Makevars looks for all three there; moving any of them breaks its local builds.
- **Boundary rule.** `ferx-model` owns model compilation and numerical kernels. `ferx-core` owns fitting one model to one dataset, including estimation and fit-dependent statistics such as NPDE. `ferx-tools` owns many fits of a given model (bootstrap, GAM screening, the `run_in_lanes` fit queue). `ferx-search` owns many fits over a space of models (the `.ferxsearch` layer and search tools). `ferx-cli` handles argument parsing, printing, and exit codes. Library dependencies point down the stack: `ferx-search` → `ferx-tools` → `ferx-core` → `ferx-model`. `ferx-model` is the only workspace crate `ferx-core` may depend on. Keep workspace dependencies out of `ferx-model`, including dev-dependencies. `tests/public_api_boundary.rs` guards the core/tool/search API boundaries and the `ferx-model` version pin. Keep `docs-lint` and `patterns-lint` independent of the workspace crates in both directions so their CI jobs stay fast (#969, #2634).
- **Licenses follow the boundary** (#3183). `ferx-search` is LGPL-3.0-or-later (see its `NOTICE`). `ferx-model`, `ferx-core`, `ferx-tools`, and the `ferx-cli` source are MIT. Keep the engine and tools libraries independent of `ferx-search`. The CLI links it through `ferx-cli/search`. Moving code from `ferx-search` into an MIT crate requires its authors' agreement. Every `.rs` file under `crates/ferx-search` starts with `// SPDX-License-Identifier: LGPL-3.0-or-later`. A `Cargo.lock` change that adds or bumps a dependency of `ferx-cli` means regenerating `crates/ferx-cli/THIRD-PARTY-NOTICES.txt` with `tools/third-party-notices.py` (`ferx --licenses` prints it). `tools/preflight.sh licenses` checks all of this.
- **Widening the public API is a design step.** Any new `pub` item fails the `Public API baseline` CI job until the baseline is regenerated in the same PR (`tools/update-public-api.sh`, `--check` is what CI runs; #1114). Say in the PR description which tool needs each added item and why the existing surface does not suffice.
  - **No `#[doc(hidden)] pub`.** `cargo public-api` omits such items, so it bypasses the gate; `tests/public_api_boundary.rs` bans it. An item is either public API or `pub(crate)`.
  - Anything `ferx-tools` or `ferx-search` needs must also make sense from ferx-r, which consumes `ferx-core` as an ordinary external crate.
- **Engine features are forwarded by `ferx-core` to `ferx-model`.** With both engine packages selected, use their shared feature names, as in `tools/preflight.sh`. For a command scoped to a consumer package, qualify the engine features with `ferx-core/`, for example `--features ferx-core/ci`. Keep the `ferx-model/test-support` feature on the `ferx-core` dev-dependency. The default CLI includes `ferx-cli/search`. Include that feature explicitly in the CLI preflight commands that use `--no-default-features` (`tests/preflight_owns_the_fast_gates.rs`, #3187).

**`ferx-model`: the layer below the estimators (#3041).** The data types, the parser and its
JIT, the closed-form and ODE engines, the sensitivities, the likelihood kernels and the data
reader and output writer live in `crates/ferx-model/src/`. Edit the implementation there when
changing a moved module. Its library can be reused after edits confined to `ferx-core`.

- **`ferx-model` must stay independent of `ferx-core`.** Keep estimators, `api`, and `io::fitrx`
  in `ferx-core`. The parser's `.fitrx` reader for `[priors] from_fit` is injected by
  `ferx-core` at its parsing and bundle entry points.
- **Keep `ferx-core` as the consumer API.** Its moved modules are inline facades with explicit
  public re-exports. Keep implementation changes in `ferx-model` and preserve those re-export
  paths unless making an intentional API change. `tools/update-public-api.sh` gates both
  `api/ferx-core-public-api.txt` and `api/ferx-model-public-api.txt` (the shape of every item
  ferx-core re-exports, which `cargo public-api` lists in ferx-core as bare `pub use` lines).
- **A crate-private member ferx-core needs stays `pub(crate)`** and is reached through the
  sealed traits of `ferx_model::internal` (`use ferx_model::internal::*;`), which ferx-core never
  re-exports. Never `pub` it — that widens ferx-core's API through the re-exported type.
- **Test-only code ferx-core's tests use is `cfg(any(test, feature = "test-support"))`, and so
  is everything that reads it** (a hook set by a test and read only under `cfg(test)` tests
  nothing). A `ferx-model` unit test that needs `fit()` lives in `src/model_tests/`, mounted at
  its original module path so libtest filters still match.
- **Version the engine crates together.** Keep `ferx-model`'s version equal to `ferx-core`'s
  and keep the normal dependency pinned to that exact version. Publish `ferx-model` before
  the matching `ferx-core` release.


## First-time setup

```bash
git config core.hooksPath .githooks   # pre-commit hook: blocks commits that fail rustfmt
```

## Before you push: `tools/preflight.sh`

**A green test suite is not a green build.** CI feature sets are not nested — `cargo test --features ci,survival` compiles neither the `nn`- nor the `slow-tests`-gated source — so run the fast gates before pushing (#1133, #1157):

```bash
tools/preflight.sh            # fmt, the cargo check feature matrix, clippy, rustdoc, docs, patterns, public-API, changelog, licenses
tools/preflight.sh check      # just the check matrix, for a tight edit loop
tools/preflight.sh --list     # show the commands without running them
```

The default run leaves out two opt-in groups that run the unit suite: `tools/preflight.sh debug-assertions` (no CI job of its own; the coverage jobs' `ci-cov` profile covers it, #1248) and `release-semantics` (#1293).

CI's `Check`, `Clippy`, `Format`, `Rustdoc`, `Changelog`, `Licenses`, `Docs lint`, `Patterns lint` and `Tests (release semantics)` jobs and the pre-commit hook call this same script, so they cannot drift. **Add a new gate to the script (`ALL_GROUPS`), not to the workflow.** The default run gates compilation and lint, not behaviour (except `docs` and `patterns`, which run their lint crate's tests) — the test jobs can still go red after a green preflight. `tests/preflight_owns_the_fast_gates.rs` pins the arrangement; when editing the script, keep `run` **exiting** (not returning) on failure, since bash suspends `errexit` inside AND-OR lists.

Things to know:

- Clippy runs `--all-targets -- -Dunused`. `cargo clippy` exits 0 on warnings, so `-Dunused` is what turns a left-behind import/item into a failure (#1470). It is deliberately not `-Dwarnings` (hundreds of style findings, and CI installs the current stable, whose lint set moves with each release). Fix an unused-item error by deleting the item. The gate's limits: `dead_code` never fires on a `pub` item; under `--all-targets` a test-only reader counts as a use; an unused item inside a `slow-tests` body is not compiled. `-Dunused` also promotes `unused_macro_rules`. "Used" is per feature set: an item read only from a `#[cfg(feature = "survival")]` body is dead in the default build ferx-r ships, so the group also lints `--lib` alone under `ci`, where a test-only reader does not count (#2075) — gate such an item on the same feature as its reader.
- `rustdoc` checks both engine crates and `docs` checks `.qmd` files. Fix broken intra-doc links at the link. Use inline code for internal targets and resolvable paths for public targets. A reference from `ferx-model` to an item defined in `ferx-core` needs inline code. Keep the rustdoc lint active for the whole crate.

## Build & Run Commands

```bash
cargo build                                   # library (debug)
cargo build --release --workspace             # or: -p ferx-cli. A bare `cargo build --release` builds no `ferx`
cargo run --release -p ferx-cli -- examples/warfarin.ferx --data data/warfarin.csv
cargo run --release -p ferx-cli -- examples/warfarin.ferx --simulate
```

The binary is called `ferx` and outputs `{model}-fit.yaml` (estimates) and `{model}-sdtab.csv` (per-subject diagnostics).

## Tests

Put a new test in the lowest tier whose constraints it fits.

**Tier 1 — Fast unit tests** (`#[cfg(test)]` modules under `src/` and `crates/ferx-model/src/`). Test the smallest helper that isolates the behaviour and avoid calling `fit()`. Run both unit suites with `cargo test --lib -p ferx-core -p ferx-model`, or select the package that owns the test for a focused run. In the largest files the test module lives in a sibling file (`#[cfg(test)] #[path = "<file>_tests.rs"] mod tests;`) — **add new tests to the sibling when one exists.** api's siblings live under `src/api/tests/`. A module-scope `#[cfg(test)]` helper stays in the parent.

**Tier 2 — Integration tests** (`tests/*.rs`). Call the public API but return immediately (`Ok` after a handful of outer iterations, or `Err`). No convergence loops. Run on every PR (coverage shards) and nightly.

**Tier 3 — Slow convergence tests.** Full fits to convergence, gated:

```rust
#[test]
#[cfg_attr(not(feature = "slow-tests"), ignore = "slow: opt in with --features slow-tests")]
fn test_my_new_estimator() { ... }
```

A test that calls `fit()` and expects an immediate `Err` needs no gate.

**The gate marks a fit to convergence** (#1132). An anchor that evaluates once (a NONMEM objective at `maxiter = 0`, a frozen mrgsolve table) is Tier 2 and is not gated by default, however slow its oracle was to produce; `tests/anchor_gating.rs` enforces this for the listed anchors. The one reason to gate it anyway is measured CI cost **plus** a named per-PR test that dies on the same mutation; `anchor_gating.rs` records the anchors kept nightly this way. Measure in `Tests + coverage (core)`: local `ci-cov` times ran 6–22× off.

**A reconverged-FD case table is a shard floor** (#2786). Each `fd_oracle` / `parity` cell can cost 60–120 s and libtest runs a test on one thread, so wrap such tables in `oracle_cells(cases, per_pr)` (`sens/ode_adjoint_tests.rs`): all cells under `slow-tests`, per PR only the cells that catch the named defect. Time new oracles on the test binary: `cargo test --no-run <args>` prints its path, then `RUSTC_BOOTSTRAP=1 <binary> <filter> -Zunstable-options --report-time` (stable rejects `-Z` without it). Set it on the binary only, never on `cargo`, in a workflow or in `build.rs`: under `cargo` it recompiles 17 crates, and 17 again on the next plain build. Smoke fits that assert only a finite objective need a few outer iterations, not 60.

**Every new feature requires a test**, and bug fixes require a regression test that fails without the fix.

**Every new feature that produces numerical results requires a comparison with NONMEM output** (estimates, OFV, residuals, diagnostics), in the feature's docs page or the PR description. A control stream committed under `nonmem_anchor/` gets a row in `nonmem_anchor/README.md`'s catalogue table in the same PR (`tests/nonmem_anchor_index.rs` enforces it, #1024). Exceptions, only when there is genuinely no NONMEM spelling of the quantity (not when the construction is merely hard):

- *Adaptive / feedback dosing (#391):* NONMEM has no feedback dosing. Use a degenerate oracle (at supplied η, a controller re-emitting a fixed regimen equals `simulate()` bit-for-bit; the adaptive η stream is keyed by subject id, #947), the frozen-schedule replay verifier, and reproduction of a published **mrgsolve** dynamic-dosing example.
- *Survival terms with no NONMEM/survreg estimator* (e.g. recurrent left truncation under gap-time RTTE, #740): use exact hand-computed closed forms and reduction to an already-anchored term. On the simulate side, `entry = 0` must be bit-identical to the non-truncated draw, and a simulated left-truncated stream must refit under the convention it was drawn from.
- *Hazard times at or before a subject's first record* (#1223): use exact hand-computed values, agreement across every production caller (asserted per caller), and a differential pair straddling the boundary. Callers routed to the same engine are not independent geometries; the PR says which is which. A merely awkward anchor is still required (`ss_chz_r5_drug_lag`, #1220).

### CI time budget

Every PR waits for the slowest `Tests + coverage` shard, normally under 10 min. `tools/ci-test-runner.py` runs a shard's binaries side by side, one process per CPU with one fit thread each, so a test of the thread pool must set its own width. One PR's slow tests once made it 50–130 min for everyone (#3665), so the budget is enforced:

- **60 s: warning.** libtest prints `has been running for over 60 seconds`; the shard's job summary lists every such test with its time. Treat it as a reason to slim the test or gate it.
- **600 s: failure.** `tools/ci-test-shard.py run` fails the shard when a test takes over 600 s of its *own* time: the wall time shared with the other slow tests of its binary running alongside it, then divided by the runner's slowdown against the weights (runners differ up to 3.6×). The error names the test and the fix. `tools/ci-test-budget-allow.txt` lists exceptions, each with a reason; prefer the fix.
- **45 min: the shard job is killed** (`timeout-minutes`) and the required check goes red.

The fix is the Tier-3 gate plus a cheap per-PR copy that dies on the same mutation (fewer draws, a coarser grid, `outer_maxiter = 0`, `oracle_cells`), with the CI seconds in the comment:

```rust
#[test]
#[cfg_attr(not(feature = "slow-tests"), ignore = "slow: opt in with --features slow-tests")]
fn every_copula_family_fits() { ... }   // nightly
#[test]
fn every_copula_family_scores_under_focei() { ... }   // per PR
```

A PR that gates tests also subtracts them from `tools/ci-test-weights-{core,endpoints}.txt`. The weights only balance the shards; when they go stale one shard carries the new slow work:

- **Weekly:** `ci-weights-refresh.yml` regenerates them from three green `main` runs and, when an entry moved beyond noise, pushes a `ci/weights-refresh-*` branch and opens a `no-changelog` PR. Close and reopen that PR to start its checks (PRs opened by Actions run none). If the repository setting Settings > Actions > General > Workflow permissions > "Allow GitHub Actions to create and approve pull requests" is off, it instead keeps one `ci-weights-refresh` issue naming the branch and the `gh pr create` command; open the PR from there and paste the issue's moved-entries table into its description. Review it; a binary that grew because of a new slow test should be gated instead. Clean-up deletes only `ci/weights-refresh-YYYYMMDD-N` branches over a day old that no open PR uses, whatever that PR's title. Dispatch with `dry_run: true` to see what it would do.
- **By hand:** `python3 tools/ci-time-budget.py refresh-weights --force` (needs `gh`; writes both files).
- **After every `main` run:** `ci-time-regression.yml` opens or updates one `ci-time-regression` issue when the slowest shard exceeds 30 min, naming the binaries and tests. Act on it; it closes itself once a run is back under 22 min.

To check a downloaded shard log against the limit: `python3 tools/ci-test-shard.py budget core LOG --dry-run`.

### Oracle and assertion rules

- **Keep every side of the object under test non-degenerate.** A single-dose dataset cannot test a dose event's incoming side (state is zero before the first dose; #1060, #1073). Pair dose-event anchors with a multi-dose case, and make sure the quantity under test actually varies across the boundary: put a covariate on the compartment the dose *lands in*, and use an `init(...)` baseline where a first dose would start from zero. A fixture asserted against ferx's own predictor, or two ferx engines sharing upstream code, can agree on a wrong answer (#1079), so the *external* reference must see both sides.
- **When an anchor fails, vary one input at a time.** The pair differing by a single number localises the defect (`nonmem_anchor/tvcov_lag_saltation*`).
- **The oracle has to be more accurate than the difference you are about to call a defect** (#1124, #1130). An ODE twin at default tolerances is not automatically an oracle (relative accuracy degrades as a state approaches `abstol`). Gate the comparison on the condition for the oracle to outrank the disagreement, and remember that swapping oracles changes the experiment (#1171). When unsure which side is wrong, compute the quantity a third way outside both engines.
- **Measure tolerances; never justify them with a story** (PR #1174). Print the worst realised error, put it in the comment, choose the bound from it with stated headroom. A bound far looser than the realised error is a test that has stopped testing.
- **Library code never calls the OS math library.** Its last bit differs between macOS and Linux, and fits with it (#1688). Use `ferx_model::math` (`x.pexp()`, `x.pln()`, `x.ppowf(y)`, … through `PortableMath`) and draw random numbers through `ferx_model::dist`; `ferx-tools` and `ferx-search` call the `libm` crate directly. `tools/preflight.sh clippy` denies the `f64` methods and `rand_distr` samplers in library code (`clippy.toml`). A test that compares bits uses the same functions for its expected value.
- **Linux is the reference platform for fit numbers.** A fit that differs on macOS is a defect, not a reason to widen a band; numbers recorded before `ferx_model::math` may still be platform-specific. Get Linux numbers with `tools/linux-test.sh -- <cargo args>` (prints a `ferx-platform:` marker line) or `gh workflow run slow-tests.yml --ref <branch> -f nocapture=true` (prints the output of *passing* tests too).
- **When two implementations disagree, the fix is one implementation**, shared by both callers (#1223). If two callers genuinely cannot share, record the asymmetry at the call site.
- **A green test is not evidence that it can fail.** Common holes:
  - A differential pair must straddle the gate under the *old* behaviour (#1166); assert the straddle itself.
  - A fast path (`if xs.is_empty()`) can make the mutation unreachable.
  - `f64::max`/`f64::min` discard `NaN`, as do `filter_map(…ok())` and `unwrap_or(0.0)`; assert `is_finite()` before folding. This is linted in test code (`nan-fold`, `tools/preflight.sh patterns`, #2634): use `// nan-ok: <reason>` for a justified exception, and never add to the shrink-only `tools/lint-rules/baseline.txt`.
  - `is_finite()` cannot see a sentinel (e.g. `1e20` for a repelled subject); bound the magnitude instead (#1223).
  - Two redundant gates cover for each other: when both reject the same inputs, deleting either stays green (#1229, #1311). Collapse to one. A predicate that cannot change the answer for any input that reaches it is the degenerate case — delete it.
  - A shared branch serving several inputs needs an assertion on what makes them different (a keyword, a name) **and its negative**, e.g. ``contains("`block_kappa`") && !contains("block_omega")`` (#1229). Then mutate: swapping the discriminator must redden that input's test *and only* that one.
- **Name the regression each assertion catches, and check it can reach it** — by mutation for a regression test; for an anchor, by feeding it the failure it exists to catch. Ask what the *smallest* edit removing the fix is and which test dies (#1171); mutate each side of a twin separately (#1223). The `Nightly mutants` workflow (`mutants.yml`, #2633) lists surviving mutants from each day's merged `src/` diff — a backstop for the hand check, not a substitute (`--lib`-only, never mutates string literals).
- **A user-facing message is code** (#1405, PR #1456). Enumerate the message's input space *before* writing its prose; delete each sentence in turn and name the test that dies; and where a claim is conditional, assert both sides of its gate in one test, so a gate stuck on either branch reddens it.

**Every change to an analytic sensitivity, gradient, marginal, or likelihood path requires a dual-vs-FD parity test** (Tier 1), against central finite differences of the `T = f64` production objective (EBE re-found at every point), to a measured tolerance. Follow the reconverged-FD oracles `fd_oracle` / `fd_oracle_agq` (outer gradient), `hessian_gaps_for` (R-matrix) and `objective_gaps` in `sens/ode_adjoint_tests.rs`, plus the per-kernel `*_g_dual_matches_fd` checks (`sens/propagate.rs`). Parity pins the derivative against the value path, not the value path itself. Models or subjects outside the recorders' scope must route to FD via the scope predicates (`adjoint::model_in_scope` / `recorder_in_scope`, `analytic_inner_grad_supported_model`, `cov_width_declines`); unit-test that routing. Check which engine each fixture actually ran on — the `FitResult` FD-fallback warning tells you; a fixture that routes to FD says nothing about the plan path (#1210).

**Coverage is gated per PR**: Codecov `patch` ≥90% on the diff. Slow tests don't run on PRs, so unit / Tier-2 tests provide coverage. Exclude code from coverage by role (dev tooling, generated code, test scaffolding), never because it reads red (#293).

### Third-party output, text and data

Never commit another tool's text: its listings, logs or documentation (#3182). Numbers it produced are fine.

- **Fixtures:** commit our own inputs (control stream, config, data) and the extracted numbers, with the tool version and the command to regenerate them. No NONMEM listings (`.lst`) or PsN logs: they carry license-holder details and the tool's own text. `tools/nonmem-extract.py run.lst` writes the numbers of a listing to `run.nm.json`. Numeric tables (`.ext`, `.phi`, `.tab`, `.cov`) are fine. `tools/preflight.sh patterns` fails on a committed listing.
- **Comments and docs:** cite a paper or name the tool; do not quote or closely paraphrase its manual or source. Say "compatible with", not "verbatim", and only after checking against a named version.
- **Source:** do not read PsN (GPL) or pyDarwin (GPL) source to write code here; pyDarwin's published documentation, default numbers and option names are fine. Pharmpy (LGPL) source may inform model search only (`crates/ferx-search`, LGPL since #3181). Record the source used in the PR.
- **Data:** record the source and license beside every third-party dataset.

## Documentation

Docs live in `docs/` as a [Quarto](https://quarto.org/) website. Edit and commit only `docs/**/*.qmd` (and `docs/_quarto.yml` to add pages to navigation). `docs/_site/` is generated, git-ignored, and deployed by CI — never commit it. Styling stays aligned with `../ferx-nlme.github.io`.

`docs/llms.txt` is the curated index for language models (built into `llms-full.txt` by `docs/_llms.py`); a new user-facing page worth an agent's attention gets a line there, as an absolute site URL (checked by docs-lint R4, #3073). The user-facing counterpart of this file is `docs/agents.qmd`.

Any user-visible change must update the relevant page — typically `docs/model-file/fit-options.qmd`, `docs/model-file/individual-parameters.qmd`, `docs/estimation/*.qmd`, or `docs/faq.qmd`.

**Docs lint** (`crates/docs-lint`, CI job `Docs lint`, #1163): run `cargo run -p docs-lint -- --check` after editing a page. Rules: R1 a leaf section stays under 5,000 characters; R2 no skipped heading levels; R3 no duplicate heading ids; R4 internal links resolve, including `#anchor`. Pandoc's slugs are rarely what a hand-written anchor assumes (`## 3. Communication` → `#communication`, `## A — b` → `#a-b`); see `docs/development/docs-lint.qmd`. The R1 baseline (`docs/.lint-baseline`) is a ratchet — never add entries; split the section instead. After splitting a baselined section run `--update-baseline`, since a stale entry is itself a failure; use it only to record a shrink. For a chunk that genuinely cannot be split, put `<!-- lint-disable R1 -->` on the line above its heading **with a reason**, rarely.

## Architecture

### Model Pipeline

```
.ferx file → parser/model_parser.rs → CompiledModel
NONMEM CSV  → io/datareader.rs       → Population
(CompiledModel, Population) → api/fit.rs:fit() → FitResult
FitResult → io/output.rs → sdtab CSV + fit YAML
```

### Estimation

FOCE/FOCEI use nested optimization: an **outer loop** (`estimation/outer_optimizer.rs`) over population parameters (theta, omega, sigma) and an **inner loop** (`estimation/inner_optimizer.rs`) finding each subject's EBEs. The optimizer works in a transformed space — log theta/sigma, Cholesky omega (`estimation/parameterization.rs`). Other methods (SAEM, IMP, Bayes, Laplace, …) live in their own files under `estimation/` and reuse the same model, likelihood, and sensitivity machinery. Optimizer selection (`optimizer = auto`) and Gauss-Newton are described in `docs/estimation/optimizers.qmd` and `docs/estimation/gauss-newton.qmd`.

### Key Modules

Since #3041 the model/numerics modules (`types`, `parser`, `pk`, `ode`, `sens`, most of `stats`,
`nn`, `survival`, `markov`, `categorical`, `edit`, `io::{datareader,output}`) live under
`crates/ferx-model/src/`; paths below and elsewhere in this file are relative to whichever crate
holds the module, and their fit-dependent unit tests under `src/model_tests/`.

| Module | Purpose |
|--------|---------|
| `types.rs` | Core structs: `CompiledModel`, `Population`, `Subject`, `FitResult`, `FitOptions`, `EstimationMethod` |
| `api/` | Public API: `fit.rs`, `run.rs`, `simulate.rs`, `predict.rs`, `postfit.rs`, `validation.rs`, …; `mod.rs` re-exports |
| `pool.rs`, `entry_refusals.rs`, `levels.rs`, `covariate_stats.rs`, `occasions.rs` | Crate-level (not in `api/`) so code below `api` can use them without depending on it (#3041) |
| `parser/model_parser.rs` | Parses `.ferx` model DSL into `CompiledModel` |
| `pk/` | Analytical PK solutions with superposition |
| `ode/` | ODE solvers (`solver.rs` RK45 default, `rosenbrock.rs` stiff) and predictions. Every method implements the same `Stepper` trait, so every feature must work with every method |
| `dosing.rs` | Dose resolution and steady-state equilibration, shared by pk/ode/sens |
| `estimation/` | Estimators, covariance/SE step (`covariance.rs`), parameterization |
| `stats/likelihood.rs` | Individual and population negative log-likelihoods |
| `stats/residual_error.rs` | Residual error models and IWRES/CWRES; sole owner of residual-variance math. `variance_at` (`(f·σ)·(f·σ)`) is deliberately not collapsed into `variance_at_scaled` (`((f·f)·σ)·σ`): they differ by ~1 ULP and every bare-σ R/OFV/CWRES is pinned to the former. `ruv_scale` is applied by each **caller**, never inside `residual_rd` |
| `sens/` | `PkNum` trait, generic `*_g<T>` kernels, and the adjoint that records them into compiled per-subject plans: exact gradients, `H` and R-matrix for FOCE/FOCEI/Laplace/AGQ |
| `io/datareader.rs` | NONMEM-format CSV reader |

### Model File Format (.ferx)

Custom DSL with blocks, e.g. `[parameters]`, `[individual_parameters]`, `[structural_model]`, `[error_model]`, `[fit_options]`, `[odes]`, `[simulation]`. The list is closed-world: `BLOCK_REGISTRY` in `parser/model_parser.rs` is the full set, and an unlisted block fails with `E_UNKNOWN_BLOCK` (#1040). See `examples/`.

### Warning and Error Conventions

Warnings and non-fatal issues go into `FitResult.warnings`, never directly to stderr; the CLI handles display.

### Analytic Sensitivities (`sens/` over `PkNum`)

Closed-form PK solutions, event-driven propagators and ODE solvers are written once as generic `*_g<T: PkNum>` functions (`sens/`, `pk/event_driven.rs`, `ode/`). `T = f64` gives predictions; the adjoint (`sens/ode_adjoint.rs`) records the same functions into a Cranelift-compiled per-subject plan, replayed by forward and reverse passes for exact derivatives. `Dual2` and `jet::DualT` remain as plain forward types (test oracles, and local derivatives recorded into a plan; `DualT` is production code). Edit the generic version — there is no second copy.

## Changelog

**In the same PR as any user-facing change, add a fragment** `changelog.d/<N>.<category>.md` — never edit `CHANGELOG.md` directly (#1545). `<N>` is the issue/PR number (`-2`, `-3` suffix for extra entries), `<category>` one of `added`, `changed`, `deprecated`, `removed`, `fixed`, `security`, `performance`. Body: exactly one user-facing bullet with the `#NN` reference (see `changelog.d/README.md`). The gate is path-triggered: any PR touching `src/`, `crates/ferx-cli/`, `crates/ferx-tools/` or `crates/ferx-search/` (test files excluded) fails without a fragment, so a non-user-facing one, such as an internal refactor, takes the **`no-changelog`** label instead. Never delete or rename another PR's fragment. `tools/changelog.sh check` validates. A cross-repo change may also need a ferx-r `changelog.d/` fragment, which has its own categories (`breaking`, `feature`, `fix`, `docs`, `internal`); never edit ferx-r's `NEWS.md`.

## Priority labels

Issues and PRs carry GitHub labels `P0`–`P3` (correctness severity × how common the trigger): `P0` silent wrong results in common use; `P1` wrong results in realistic use, or a loud failure blocking common workflows; `P2` edge-case correctness, important features, UX/diagnostics; `P3` performance, refactors, nice-to-haves, research. The applied label is the source of truth, not a priority written in the title.

## Pull Requests

When creating a PR, read `.github/PULL_REQUEST_TEMPLATE.md` and fill every section before calling `gh pr create`. Its **Tests** section asks for *Same pattern elsewhere* and *Consumers checked* (#2637); use rust-analyzer find-references for the counts.

After reviewing a PR, always post your comments on the PR.
