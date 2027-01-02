# Fit Options

The optional `[fit_options]` block configures the estimation method and optimizer settings.

## Syntax

    [fit_options]
      key = value

Every line is a `key = value` pair, and a line that is not one is a **parse error** naming the repair — it is not ignored:

    [fit_options]
      method saem       # rejected

    [fit_options]: `method saem` is not a `key = value` pair — did you mean
    `method = saem`? Every `[fit_options]` line assigns one key with `=`; a line
    without it is rejected, not ignored.

Before 0.4.0 such a line was dropped without a diagnostic. That is worth spelling out because of what the dropped line usually is: `method` written without its `=` differs from the accepted spelling by one character, the surrounding DSL is *not* uniformly `key = value` (`[parameters]` and `[error_model]` lines are not), and the consequence is that the fit silently runs the **default estimator**. A run that falls back from SAEM to FOCEI is a different algorithm, not a perturbed start, and its objective is not comparable to the one you asked for. `ferx check` reported the file VALID, and only the `{model}-fit.yaml` recorded the method that actually ran. See [\#1390](https://github.com/FeRx-NLME/ferx-core/issues/1390).

`;` does not start a comment in a `.ferx` file — use `#` or `//`. A line carrying one (`method = saem ; run 3`, or a whole line commented out with a leading `;`) says so rather than reporting an unknown key.

## General Options

Keys that apply to every estimation method, grouped by the machinery each one controls. Method-specific keys live in their own sections further down ([AGQ](#agq-specific-options), [SAEM](#saem-specific-options), [VI](#vi-specific-options), [SIR](#sir-sampling-importance-resampling), [IMP](#importance-sampling-imp), [IMPMAP](#impmap-importance_sampling_map)).

- [Run control](#run-control)
- [Outer optimizer](#outer-optimizer)
- [Inner loop (EBE)](#inner-loop-ebe)
- [Covariance and standard errors](#covariance-and-standard-errors)
- [ODE solver tolerances](#ode-solver-tolerances)
- [ODE stepper selection](#ode-stepper-selection)
- [Data handling and diagnostics](#data-handling-and-diagnostics)

### Run control

What runs, how long, and how it is resumed or traced.

| Key | Values | Default | Description |
|----|----|----|----|
| `method` | `foce`, `focei`, `laplace`, `saem`, `gn`, `gn_hybrid`, `impmap`, `imp` (only as final chain stage) | `focei` | Estimation method (or single-stage method in a chain). See [chained fits](../estimation/index.llms.md#method-chaining). When neither this key nor a wrapper’s `method` argument is set, the engine falls back to `focei` and emits a warning so the implicit choice is visible — set `method` here to silence it. `foce` is FOCE **without** η–ε interaction (NONMEM `METHOD=1`) and `focei` FOCE with it (`METHOD=1 INTER`); the choice also fixes the objective every post-fit step scores — the sdtab CWRES, SIR’s importance weights, the standalone `run_sir` / `run_covariance`, and the reported `interaction` (#1710). |
| `threads` | positive integer, `0`, `auto` | `auto` | Number of Rayon worker threads for per-subject parallelism. A positive integer pins the count. `0`/`auto` (or omitting the key) uses the engine’s default: a positive `RAYON_NUM_THREADS` if set, else available cores − 1 (at least 2 where two cores exist, at least 1), capped at 8 — see [containers](#threads-containers) and [choosing a thread count](#choosing-a-thread-count). A pinned count is an upper bound on the whole fit, `n_starts > 1` included: a multi-start fit runs its start fan-out and the per-subject loops underneath it on the same pinned pool. The CLI’s `--threads` flag mirrors this key (see `ferx --help`) and **overrides it** when both are given: an explicit `ferx model.ferx --threads 1` wins over a file that says `threads = 8`, and a warning names both counts. `--threads 0` / `--threads auto` counts as explicit too — it asks for the engine default by name, so it also overrides a pinned count (#1416). |
| `maxiter` | integer | `500` | Outer budget: objective evaluations on the NLopt optimizers, iterations on `trust_region` / `gn` ([details](#maxiter-budget)). `maxiter = 0` is *evaluation only* (NONMEM `MAXEVAL=0`): the engine runs one inner EBE solve at the initial parameters and reports the objective there with no outer optimisation — useful for scoring a fixed parameter set or computing standard errors at known estimates (with `covariance = true`). How-to: [evaluate the OFV at given parameter values](../faq.llms.md#evaluate-ofv). |
| `checkpoint` | `true`, `false` | `true` | Periodically save a resume point so a run that is interrupted (e.g. `Ctrl-C`, a crashed job) can be restarted from where it stopped instead of from scratch (#755). The CLI writes `{model}.tmp` next to the other outputs and, on the next run of the same model + data, resumes from it automatically; the file is deleted on successful completion. The write is throttled to `checkpoint_interval_secs`, so a run that finishes before the first interval leaves nothing behind. Restart is *coarse*: the population estimates (θ/Ω/Σ) at the last save are used as the new starting point and the fit continues — not a bit-exact optimizer-state resume — so the resumed run may take a few extra iterations to re-converge. What is saved depends on the stage’s method. A **deterministic** stage (`foce`, `focei`, `laplace`, `gn`, `gn_hybrid`) saves the **best point it has reached**, not the last one evaluated (#1317): the objective is evaluated at every point the optimizer probes, including the trial steps a line search rejects, so saving the current evaluation could record a throwaway point far from the fit’s actual position — the file’s `iter` and `ofv` are then the evaluation index and the (unpenalized) objective at that best point. A **`saem`** stage instead saves its *latest* state, which is what a correct continuation of the stochastic-approximation chain resumes from; its `ofv` is that iteration’s conditional NLL, not a best-so-far and not comparable to a deterministic stage’s. `method_chain` and `stage_idx` in the file say which stage wrote it. A change to the model or data invalidates the checkpoint (a hash check), and the run silently starts fresh. A checkpoint whose value for a `FIX` parameter differs from the model’s is not resumed either, with a warning that names the parameter. With `n_starts > 1` only start 0 is saved, until it finishes; the other starts run again. Pass the CLI flag `--clean` to force a fresh start (it deletes any existing `{model}.tmp` first). Set `checkpoint = false` to disable saving entirely. |
| `checkpoint_interval_secs` | integer | `300` | Minimum wall-clock seconds between checkpoint writes. Larger values reduce I/O overhead but lose more progress on an interrupt; smaller values save more often. Only used when `checkpoint = true`. |
| `optimizer_trace` | `true`, `false` | `false` | Write a per-iteration CSV to `/tmp/ferx_trace_<pid>_<ts>.csv`. The path is stored in `FitResult::trace_path`. Useful for diagnosing convergence problems or comparing optimizers. See [Optimizer Trace](#optimizer-trace). |

#### Choosing a thread count

The per-subject loops (FOCE/FOCEI inner EBE solves and outer gradient, the SAEM E-step, the Gauss–Newton population gradient, the analytic covariance assembly) are what `threads` spreads. More threads therefore help most when there are many subjects and each one is expensive (ODE models, IOV, wide `Dual2` gradients); small analytic models may see little benefit from extra threads.

Measured on an 8-core / 16-thread AMD Ryzen 7 7840U (Zen 4), wall time, median of 3 (#1917):

| Model | `threads = 4` | `8` (physical cores) | `16` (SMT) |
|----|----|----|----|
| pembrolizumab FOCEI, 303 subjects | 16.9 s | 10.8 s | 9.9 s |
| busulfan FOCEI ODE + IOV, 299 subjects | 26.9 s | 15.4 s | 13.7 s |

On that machine, going from 4 to 8 threads cut wall time by 36–43 %. Going from 8 to 16, onto the SMT siblings of the same cores, saved a further 7–11 % but cost about 70 % more CPU time. This is one CPU and two models; scaling depends on the host and the model, so treat these as a starting point and time your own fit:

- **The default** (available cores − 1, at least 2 where two cores exist, capped at 8) is a sensible start.
- **For a long fit**, try `threads` up to the number of *physical* cores. On the machine above, that is where most of the wall-time gain was.
- **Threads beyond the physical cores** (SMT / hyper-threads) bought little wall time for a lot of CPU there. On a shared machine, or with several fits running side by side, giving each fit fewer threads is usually the better use of the cores; see `PoolPlan` in the [fitting API](../api/fitting.llms.md#splitting-the-thread-budget-poolplan).
- **CPUs with mixed core types** (efficiency cores on Apple Silicon or Intel hybrids) were not measured. Benchmark a few counts on your host rather than assuming a rule.

The thread count changes speed only. With the same binary, data, model and seed, estimates do not depend on it (#703).

#### Containers, CPU quotas and `RAYON_NUM_THREADS`

“Available cores” is Rust’s `std::thread::available_parallelism()`, which on Linux honours the container’s cgroup CPU quota rather than the host’s core count. Measured in Docker on an 18-core host (`nproc` reports 18 in every case, because it ignores the quota):

| `docker run` flag | cores ferx sees | default `threads` |
|-------------------|-----------------|-------------------|
| none              | 18              | 8 (the cap)       |
| `--cpus 8`        | 8               | 7                 |
| `--cpus 4`        | 4               | 3                 |
| `--cpus 2`        | 2               | 2                 |

So a job given 8 CPUs runs 7 workers by default. To use all of them, set `threads = 8`, pass `--threads 8`, or set `RAYON_NUM_THREADS=8` in the job’s environment.

A positive integer in `RAYON_NUM_THREADS` is a pin, used as given: no “minus one” and no cap at 8 (#2800). It sits **below** every explicit count. In order, a fit uses:

1.  `threads = N` from the R package’s `ferx_fit()` argument, the CLI’s `--threads N`, or `[fit_options] threads = N`, in that precedence (#1416);
2.  `RAYON_NUM_THREADS`, when it is a positive integer;
3.  the default in the table above.

`threads = 0`, `threads = auto` and `--threads auto` name the engine default, so the variable applies to them. A value that is not a non-negative integer (`x`, `-2`, `8` with a space) is ignored, and the fit warns and names it. `0` and an empty value mean “the default”, as they do for Rayon, and are not warned about. A count above the available CPUs, whether from the variable or from `threads`, is honoured but warned about, because the workers then time-share the cores. When a fit has more workers than subjects, the note that says so also says where the count came from.

The variable is read **once per process**, the first time ferx sizes a worker pool (any fit, prediction or simulation), because the shared worker pool is sized then and cannot be resized. Changing it later in the same R session or process has no effect; pass `threads` for a different count.

**Bootstrap.** `ferx-tools`’ bootstrap with no `threads` set runs as many replicates at once as Rayon’s own default pool is wide (or, when called from inside a Rayon pool, as that pool has workers). Rayon parses `RAYON_NUM_THREADS` exactly as above, so a positive value sizes the replicate lanes too, and an unusable one is ignored there as well — silently, since Rayon does not warn. Without the variable the two defaults differ: a fit uses the capped default above, while a bootstrap uses one lane per logical CPU, since each replicate is pinned to one thread. A bootstrap with `threads = N` runs `N` replicates at once whatever the variable says.

#### Worker reuse for repeated fits

Default fits share a persistent worker pool. Unpinned fits with the same fit-level ODE overrides and the same non-default `inner_optimizer` / `ebe_warm_start` also share a persistent pool keyed by those settings, so changing a tolerance does not multiply worker counts for concurrent calls. A positive `threads` value explicitly budgets the fit and exclusively leases a pool for the call; an idle pool with the same width and settings can be reused, while concurrent pinned fits keep independent budgets. This preserves the per-fit budgets assigned by `PoolPlan`. Each fit’s workers carry that fit’s own ODE and inner-loop settings, so concurrent fits with different settings do not affect each other, and none of them changes the settings of a later call ([\#426](https://github.com/FeRx-NLME/ferx-core/issues/426)).

Either way, a requested worker count sizes **one** pool: the one the fit runs on. The CLI’s `--threads N` used to size Rayon’s process-global pool as well, so a run held `2N` worker threads to do `N` threads of work — the extra `N` measured 0.0% busy for the whole fit. Since \#1460 the flag only declares the width, and `ferx --threads N` runs with `N` workers plus the main thread.

The same count applies to parallel work that is not a fit — GAM covariate screening, standalone `run_sir` / `run_covariance`, the NCA initial-estimate pass and `npde`. Those used to spread over every logical CPU regardless of the flag (`ferx gam --threads 2` screened 15 wide on a 15-core host), because they run outside any ferx pool and a bare parallel loop there belongs to Rayon’s global pool. A tool built on ferx-core gets the same behaviour by wrapping its parallel loop in `install_on_engine_pool`.

The caches ordinarily retain at most twice the automatic thread budget across all settings (at most 16 workers each). Older entries are evicted. When a single pool is wider than that budget, it can remain as the sole most-recent entry so a repeated explicit wide configuration still avoids rebuilding its workers. Active fits keep their requested width; the idle limits are not process-wide limits on concurrent fitting. Worker stacks remain 32 MiB each, which is reserved capacity rather than necessarily resident memory.

During FOCE/FOCEI optimization, the same pool serves the inner EBE solves and outer gradient evaluations. The main NLopt and built-in BFGS/L-BFGS paths evaluate each subject’s marginal contribution immediately after its EBE solve. The mixed analytic/FD gradient path also finishes each subject’s fallback in the same task. This reduces synchronization between stages while preserving subject-order reductions. Workers still use Rayon’s normal idle policy; pool reuse does not mean keeping idle CPU cores busy continuously.

IOV inner solves also reuse per-event PK parameter buffer capacity between likelihood probes. Each probe still evaluates the current parameters and every event’s covariates, time, and occasion; stored numerical values are not reused.

### Outer optimizer

The population-parameter search: which algorithm, when it stops, and whether a global pre-search runs first. See [Optimizer Choices](#optimizer-choices) for how to pick one.

#### Algorithm and stopping rules

| Key | Values | Default | Description |
|----|----|----|----|
| `optimizer` | `auto`, `bobyqa`, `slsqp`, `nlopt_lbfgs`, `mma`, `trust_region` (plus deprecated aliases `bfgs`/`lbfgs` → `nlopt_lbfgs`) | `auto` | Outer-loop optimisation algorithm. Applies to `method = foce` / `focei` and to the FOCEI polish phase of `method = gn_hybrid`. The default `auto` picks per model: `nlopt_lbfgs` when the exact analytic FOCE/FOCEI gradient is available, and `bobyqa` when only finite differences are (a model no recorder serves, or `gradient = fd`); a `[mixture]` model follows the same rule (#3025) — see the [Outer Optimizers](../estimation/optimizers.llms.md) page for the applicability matrix and the benchmarking (#490) behind these defaults. The fit output records the resolved pick (e.g. `auto (nlopt_lbfgs)`). Ignored (with a runtime warning) under `method = saem` / `imp` / `gn`. `bfgs` and `lbfgs` are deprecated aliases that now select `nlopt_lbfgs` (the hand-rolled built-in BFGS/L-BFGS is slated for removal — see \#483). |
| `outer_xtol` | float | `1e-4` | Relative **step** tolerance: how far the optimizer’s step must shrink before it declares success. `1e-4` in scaled log-space is a ~0.01% move on the natural parameter scale. Affects `bobyqa` (the `auto` pick for FD-objective models — `gradient = fd`), where it is NLopt’s `xtol_rel`, and `trust_region`, where it is the step limb of the no-progress stopping rule (#1000; see [Trust-region convergence reporting](../estimation/optimizers.llms.md#trust-region-convergence-reporting)). The remaining gradient-based NLopt optimizers use their own fixed internal tolerances. The exception is a fit with a `profile`d block running L-BFGS or SLSQP: every leg runs at `xtol_rel = min(outer_xtol, 1e-6)`, and a stop counts as converged only once a fresh leg from the best point lowers the OFV by no more than `1e-6` (#2285; see [Profiled level blocks](../model-file/parameters.llms.md#profiled-level-blocks)). For `bobyqa` this is a first stop, not the last: a stop on either tolerance is followed by polish legs at `min(outer_xtol, 1e-7)` / `min(outer_ftol, 1e-10)` from the best point, and the last leg’s stop decides `converged` (#1782; see [A BOBYQA tolerance stop is polished](../estimation/optimizers.llms.md#bobyqa-tolerance-polish)). Must be positive and finite. |
| `outer_ftol` | float | auto | Relative **objective** tolerance: the relative OFV change below which the optimizer stops. Applies to `bobyqa` (NLopt `ftol_rel`) and to `trust_region`, where it is the objective limb of the no-progress stopping rule (#1000; see [Trust-region convergence reporting](../estimation/optimizers.llms.md#trust-region-convergence-reporting)) — both resolve it the same way. **Unset = auto**: `1e-8` for a pure-TTE model and `1e-6` otherwise. The TTE tightening fixes \#469 — on the near-flat frailty-ω² ridge of a *nonlinear* hazard parameter (the whole ridge spans \<0.01 OFV) the historical `1e-6` stopped the optimizer short, leaving the variance above its own minimum (a Weibull shape-frailty read ω² 0.204 vs the NONMEM/nlmixr2 0.175 consensus; at `1e-8` it lands 0.176). The `1e-6` floor for non-TTE fits is deliberate: a TTE hazard objective is evaluated *exactly*, but on a **noisy** objective (ODE solver error, FD-inner FOCE such as LTBS) `1e-8` is unreachable, so BOBYQA grinds toward its maxeval budget instead of converging (≈3× the evaluations on an ODE fit). A fit with a `profile`d block running L-BFGS or SLSQP also reads it, and its auto value there is `1e-8`: the profile objective is re-solved to ~1e-9, and `1e-6` stopped it mid-descent (#2285; see [Profiled level blocks](../model-file/parameters.llms.md#profiled-level-blocks)). Set an explicit value to pin it for every model — e.g. `outer_ftol = 1e-8` to tighten an LTBS flat-ridge fit, accepting the cost. Must be positive and finite. |
| `steihaug_max_iters` | integer | adaptive | Max CG iterations for the Steihaug subproblem (only used when `optimizer = trust_region`). Default (unset) uses `ceil(sqrt(n_params)).clamp(5, n_params)` — typically 5 for standard NLME models. Set explicitly (e.g. `steihaug_max_iters = 50`) to pin the budget. |
| `trust_region_hessian` | `bhhh`, `exact`, `auto` | `bhhh` | Curvature of the `trust_region` quadratic model ([\#3638](https://github.com/FeRx-NLME/ferx-core/issues/3638)). `bhhh` uses `4 Σ dᵢdᵢᵀ` (rank at most the number of subjects). `exact` uses the exact adjoint Hessian of the objective, the matrix the covariance step builds, made positive definite by an eigenvalue-absolute-value modification. `auto` uses the exact Hessian only on iterations where the BHHH matrix is rank-deficient on the free parameters (fewer subjects than free parameters, or a condition number above 1e8). Any iteration where the exact Hessian is out of scope (mixtures, covariate-NN penalties, `analytic_cov_hessian = false`, a subject outside the adjoint) or not finite keeps BHHH. |

#### What `maxiter` counts

On the NLopt optimizers (`nlopt_lbfgs`, which `auto` usually picks, `slsqp`, `mma` and `bobyqa`) `maxiter` caps **objective evaluations**, not iterations: `maxiter × (n + 1)` for `n` packed parameters (FIXed ones and every Ω-block entry included; a fit with a `profile`d block counts only its free set), plus `40 × (n + 1)` for `bobyqa`, and a fit’s `n_iterations` counts those evaluations (#1430). A mid-descent or basin-shift restart runs on what is left of that budget; a run resumed after a θ on the log-packing floor gets a fresh one, so its `n_iterations` can exceed it ([details](../estimation/optimizers.llms.md#log-packing-floor)). `optimizer = trust_region` and `method = gn` count iterations. `method = gn_hybrid` runs its Gauss–Newton phase on `maxiter` iterations and its FOCEI polish on a fixed `maxiter = 100`, whatever non-zero value you set (at `maxiter = 0` the polish does not run).

`maxiter = 0` (evaluation only, see the row in [Run control](#run-control)): the reported fit is marked not-converged, and the parameters are returned unchanged — except that the start is still clamped into the optimizer’s bounds, so a parameter that begins outside them is evaluated at the bound: a `theta` with a `W_THETA_INIT_OUTSIDE_BOUNDS` warning, a free `omega ~ 0.0` silently; `FIX` avoids both.

#### Gradient method

| Key | Values | Default | Description |
|----|----|----|----|
| `gradient` (alias `gradient_method`) | `auto`, `fd` (`ad` is retired and refused with `E_AD_RETIRED`) | `auto` | How every gradient of the fit is taken. `auto` uses the exact analytic `Dual2` sensitivities wherever the model is in their scope and finite differences elsewhere. `fd` forces central finite differences everywhere: the inner (EBE) η-gradient, the outer gradient, and the covariance step’s R-matrix, which then falls back to the finite-difference stencil. One exception: when `nlopt_lbfgs`, `slsqp` or `mma` stops in a FOCE / FOCEI fit without IOV or a `[mixture]`, ferx [verifies the stop](../estimation/optimizers.llms.md#fixed-ebe-stop-verified) with a re-run on the exact gradient where the model has one, which can move the estimates; the fit warns when it did. For a fit on finite differences only, for example to cross-check the exact gradient, also set `reconverge_gradient_interval = 1` or use `optimizer = bobyqa`. Because `optimizer = auto` follows the outer gradient, `fd` also moves `auto` from `nlopt_lbfgs` to `bobyqa` on a model in analytic scope, and `ferx check` warns about that coupling (`W_AUTO_OPTIMIZER_FOLLOWS_GRADIENT`). The fit reports what ran as `gradient_method_inner` / `gradient_method_outer`. A Rust or R caller that passes `FitOptions { gradient_method: Fd, .. }` to `fit()` directly gets the same fit as the model file’s `gradient = fd`. Before [\#1613](https://github.com/FeRx-NLME/ferx-core/issues/1613), `fit()` only honoured the setting when the file entry points had copied it onto the model, so a direct call ran on the analytic gradient and gave no warning. The fit records the route it took in `scoring_settings.gradient_method`, so a later `run_covariance` / `run_sir` on a fit that ran `fd` stays on finite differences with default options, also after a `.fitrx` round trip; passing `fd` to them still forces it on an analytic fit ([\#1835](https://github.com/FeRx-NLME/ferx-core/issues/1835)). |

#### Reporting

| Key | Values | Default | Description |
|----|----|----|----|
| `report_final_gradient` | `true`, `false` | `true` | Compute a gradient at the reported estimates when the optimizer supplied none of its own, and report it as `final_gradient` (#997): the exact one, with `final_gradient_source = "analytic"`, when every subject is in the analytic gradient’s scope, else a central difference with `final_gradient_source = "finite_difference"`. Only `bobyqa` — the derivative-free `auto` pick for out-of-scope ODE/PD, SDE and `gradient = fd` models — has no gradient of its own; every other outer optimizer reports the one it used, labelled `"optimizer"`. Without this a derivative-free run reports `converged = true` with nothing in the result to check the claim against, which is how a BOBYQA fit that stopped 1.54 OFV short of the L-BFGS optimum on the same model looked identical to one that had not. It is a **reporting** quantity: computed once, after the fit, never fed to the optimizer, so the estimates are bit-identical either way. Costs one gradient — the exact one, or `2 × n_free` objective evaluations for the difference — the same as a single step of the optimizers that get it for free. Set `false` when that is not worth paying (a large ODE model whose every evaluation is seconds). It does not govern the covariance step’s stationarity gradient, which always runs when the step builds an `R` — after a `saem` / `imp` / `impmap` / `vi` fit ([\#2541](https://github.com/FeRx-NLME/ferx-core/issues/2541), [details](../estimation/saem.llms.md#saem-stationarity)), and since [\#2785](https://github.com/FeRx-NLME/ferx-core/issues/2785) after every other method too, where it can demote `converged` ([details](../estimation/optimizers.llms.md#what-converged-guarantees)). |

#### Global pre-search

| Key | Values | Default | Description |
|----|----|----|----|
| `global_search` | `true`, `false` | `false` | Run NLopt CRS2-LM (Controlled Random Search with Local Mutation) as a gradient-free global pre-search before the local optimizer. CRS2-LM samples within the parameter bounds; the local optimizer (e.g. `bobyqa`, `slsqp`) starts from the best point found. Useful for poorly-identified models — when the local optimizer can land in a degenerate basin (collapsed ETA, V/Q swap, parameters at bounds) from a far-from-truth start, the global pre-search usually escapes it. Adds the pre-search budget on top of the local optimisation, but typically more efficient than running multiple full fits from scratch. Requires a full NLopt build (e.g. `brew install nlopt` or `apt install libnlopt-dev`); a clear warning is emitted if CRS2-LM is unavailable. |
| `global_maxeval` | integer | `0` (auto: `30 * (n_params + 1)`) | Maximum evaluations of the FOCE objective during the global pre-search. Each eval is a full inner-loop pass over all subjects, so this is the dominant cost of `global_search = true`. The default (`0` → auto) is empirically enough to escape bad basins on 10–20 parameter PK models without dominating the wall time of the subsequent local refine. |

### Inner loop (EBE)

The per-subject empirical-Bayes search that the outer objective is built from.

| Key | Values | Default | Description |
|----|----|----|----|
| `inner_maxiter` | integer | `200` | Max iterations for the inner optimizer |
| `inner_optimizer` | `auto`, `bfgs`, `lbfgs`, `nelder_mead` | `auto` | Optimisation algorithm. `auto` uses dense BFGS on [exact curvature](../estimation/foce.llms.md#inner-loop-metric); without it (finite-difference gradients, a kinked model), L-BFGS from 32 random effects. The explicit values pin a single algorithm with **no** automatic switching: `bfgs` (dense), `lbfgs` (limited-memory two-loop recursion — cheaper per step at high random-effect dimension), `nelder_mead` (derivative-free search, for diagnosing gradient issues; the gradient still certifies its end point, moving it to the mode when Nelder–Mead’s own stop is not one, counted in `total_ebe_nm_polished` and not as a fallback. So a subject converges only at its mode, and a broken gradient shows up as unconverged subjects (see `max_unconverged_frac`)). Applies to every method with an inner loop (`foce`/`focei`/`gn`/`gn_hybrid`/`saem`/`impmap`). |
| `inner_tol` | float | `1e-5` | Gradient-norm convergence tolerance for the inner optimizer; not a free speed knob in either direction — see [Choosing `inner_tol`](#choosing-inner-tol). |
| `inner_restarts` | integer | `1` | Guarded multi-start count for the inner optimizer, to escape a **multimodal individual objective**. A subject that a single warm-started BFGS would leave in the wrong basin re-solves from `N` Ω-scaled cold-start seeds and keeps the lowest-objective mode; unimodal subjects are bit-identical to `0` and pay only a flatness probe. Set `0` to disable — see [Escaping a multimodal individual objective](#escaping-a-multimodal-individual-objective). |
| `inner_kick` | `auto`, `true`, `false` | `auto` | Second-mode kicks in EBE solves: kink-flagged models, all, none ([details](../estimation/foce.llms.md#inner-loop-kinks)). |
| `inner_screen` | integer ≥ 0 | `100` | Size `N` of the Sobol screen the cold multi-start runs before its per-coordinate seeds, to find an individual mode that lies off every axis (the flip-flop `ka ↔︎ CL/V` twin). Up to `3` spread low points of the `N` drawn from `N(0, 4Ω)` are descended, and one replaces the EBE only when it reaches a different, lower mode; unimodal subjects are bit-identical to `0`. Runs only where `inner_restarts` does, so `inner_restarts = 0` disables it too. Set `0` to disable — see [The Sobol screen](#inner-screen). |
| `inner_twin_seed` | `true`, `false` | `true` | Seed the cold multi-start with the subject’s flip-flop twin before the screen: on a closed-form `one_cpt_oral` model whose `V` and `KA` are each log-normal on a random effect of their own, one descent from `η_V`, `η_KA` moved together by `ln(k/ka)`. Kept only when it reaches a different, lower mode; every other model takes no seed. Runs only where `inner_restarts` does. Set `false` to disable — see [The flip-flop twin seed](#inner-twin-seed). |
| `reconverge_gradient_interval` | integer ≥ 0 | `0` | How often to re-solve each subject’s inner EBE loop during the population gradient instead of holding the EBEs (η̂) and FOCE Hessian fixed. `0` (default) never reconverges — the cheap fixed-EBE gradient is used. `1` reconverges on every gradient evaluation, at roughly **5–6× the per-gradient cost**; `N` reconverges on evaluations `0, N, 2N, …` and uses the cheap gradient in between. A stop on the cheap gradient is [verified](../estimation/optimizers.llms.md#fixed-ebe-stop-verified). IOV models (`kappa`/`block_kappa`) always reconverge and ignore this setting. Models with an `[event_model]`, `[binary_model]` or `[markov_model]` endpoint and random effects take the exact marginal gradient, which carries the EBE response itself (see [TTE: the outer gradient](../estimation/tte.llms.md#outer-gradient-reconverged)). The reconverged gradient steps packed coordinate `i` by `1e-4·(s_i + |x_i|)`, with the floor `s_i` of `fd_hessian_step` below, so a small identity-packed θ is not stepped across 0; the mixture FD gradient (`1e-5·s_i`) and SAEM’s and VI’s θ differences (floor `|θ₀|` for any packing) do the same ([\#2187](https://github.com/FeRx-NLME/ferx-core/issues/2187)). See [Gradient accuracy vs cost](../estimation/foce.llms.md#gradient-accuracy-vs-cost-reconverged-ebes) and [when it grows](../estimation/foce.llms.md#small-theta-fd-step). |
| `mu_referencing` | `true`, `false` | `true` | Re-centre inner-loop ETA estimates on the current population mean (auto-detected from `[individual_parameters]`). See the [FAQ entry](../faq.llms.md#do-i-need-to-use-mu-referencing-in-my-model-definitions-like-in-nonmem-nlmixr2) for details. Set `false` to reproduce pre-automatic-mu behaviour. Under a `[mixture]` model this also switches off the class-aware mu-referencing θ shift for SAEM and estimating IMP/IMPMAP (see [Mixture models](../estimation/mixture.llms.md#mu-referencing-under-a-mixture)). |

#### Choosing `inner_tol`

Gradient-norm convergence tolerance for the inner (per-subject EBE) optimizer. A looser tolerance leaves residual noise in each subject’s EBE solution, which propagates into the marginal objective the outer optimizer sees; on models with a noisy or flat marginal surface (FD-inner FOCE such as log-transform-both-sides) that noise can make the derivative-free BOBYQA outer optimizer false-converge above the true minimum. `1e-5` removes enough of that noise to match NONMEM’s minimum, at roughly 1.5× the per-fit cost of the older `1e-4` default. (For reference, NONMEM runs its inner conditional optimization far tighter than its outer convergence: the inner precision `SIGL` defaults to ~10 significant digits, versus the outer `NSIG`/SIGDIGITS default of 3.) Tighter is not uniformly better: at `1e-6` some ill-conditioned fits over-converge the inner Hessian and the outer optimizer can land in a worse basin. Loosen it (e.g. `1e-4`) to speed up well-conditioned fits where it makes no difference; change it further only with validation against a reference fit.

#### Escaping a multimodal individual objective

Guarded multi-start count for the inner (per-subject EBE) optimizer, to escape a **multimodal individual objective**. Saturable protein binding is the classic case: a high-volume/low-concentration fit and a low-volume/high-concentration fit can both explain a subject’s total-concentration data, so a single warm-started inner BFGS can settle in the wrong (shallower) basin, inflating that subject’s objective and biasing its EBE. With `inner_restarts = N > 0` (default `1`), a subject re-solves the EBE **on a cold start** from `N` Ω-scaled alternate seeds (`±2·sd`, `±3·sd`, …) and keeps the lowest-objective mode; the outer loop’s warm start then carries the chosen basin through the rest of the fit, so the scan runs only on the cold solves: the pre-flight, the first evaluation of each optimizer leg (except an estimating fit’s first leg, which starts from the pre-flight’s EBEs when the pre-flight froze no parameter and no `global_search` moved the start, [\#2076](https://github.com/FeRx-NLME/ferx-core/issues/2076); including the second leg of a [restart from the cold solve](../estimation/foce.llms.md#cold-solve-better)) and the final re-solve (before [\#2014](https://github.com/FeRx-NLME/ferx-core/issues/2014) an estimating fit ran it on the last of these only). The probes of a `global_search` pre-search do not scan: the local optimizer’s first evaluation scans at the point the pre-search picks. The cost depends on the model: wall time is unchanged on `examples/warfarin.ferx` and rises from 0.88 s to 1.68 s on `examples/schnider.ferx` (macOS arm64). Two situations are scanned. Subjects with a system reset (`EVID=3/4`) after their first record, or with time-varying covariates (the saturable-binding case above), re-seed **every** random effect; a reset on the first record re-seeds the state the solve starts from, so it changes nothing and does not count ([\#2081](https://github.com/FeRx-NLME/ferx-core/issues/2081)). Every other subject is checked, per random effect, for a **weakly-identified coordinate** — one whose individual objective is flat, i.e. the data adds less curvature than the prior already carries (high per-subject shrinkage). This is exactly the condition under which a distant, lower posterior mode can hide from a single BFGS descent (issue [\#891](https://github.com/FeRx-NLME/ferx-core/issues/891); the poorly-identified `V1` in a saturable-clearance fluconazole model is the motivating case), and only those flagged coordinates are re-seeded. The flatness check is a two-point finite difference of the objective per coordinate, so a well-identified subject pays only that probe and its EBE is unchanged. An alternate seed that reconverges to the same mode is not accepted, so unimodal subjects are bit-identical to `inner_restarts = 0`; only a genuinely trapped subject changes (it moves to the deeper, correct basin). Applies to the gradient-based methods that share this inner EBE solve (`focei`, `foce`, `laplace`, `gn`, `gn_hybrid`, `trust_region`); the covariance step reconverges with the same setting so standard errors stay consistent with the fit. Set `inner_restarts = 0` to disable; raise it above `1` only if a wider seed ladder is needed.

The initial BFGS metric also decides which basin a cold start lands in. Under `focei`, `foce`, `gn`, `gn_hybrid` and `laplace` (any `n_agq`), warm-started inner solves seed BFGS from the subject’s conditional η-Hessian, which speeds up re-convergence near the previous mode. A **cold** start (the first outer evaluation and the final cold EBE re-solve) runs twice, once with that seed and once with the historical metric, and keeps the lower objective; the two share one [Sobol screen](#inner-screen), whose descents read neither metric (#2549). Neither metric picks the right basin on every subject ([\#1504](https://github.com/FeRx-NLME/ferx-core/pull/1504)). If both reach the same mode, the historical solve is kept, so unimodal subjects are unchanged. Models with a `[covariate_nn]` block never use the seed.

#### A check that found nothing is not repeated

A fit ends with several cold solves at the same estimates. When a subject’s multi-start (twin seed, screen and per-coordinate seeds) leaves its EBE where the plain descent put it, a later cold solve of the same fit skips that multi-start if every parameter is within a relative `1e-6` of where it ran, the plain descent converges to the same mode, `inner_tol` and `inner_maxiter` are the same or looser, and every other setting of the search and the ODE solver is the same. The plain cold descents run every time. A subject that a multi-start moved is searched again on every cold solve, and so is every subject with occasions in a `kappa` / `block_kappa` model. On nine simulated closed-form and ODE models with 2 to 4 random effects the reports are byte-identical and the fit takes 1 to 19% less time from this alone on one thread (macOS arm64).

#### Seeds under a correlated Ω

A per-coordinate seed is placed `±2·sd`, `±3·sd`, … along its random effect. Under a `block_omega`, the random effects correlated with it move too, by their conditional mean given that move: the seed follows Ω’s own column for that coordinate, so it sits the intended 2 or 3 prior SDs out. With a diagonal Ω nothing else moves and the seeds are as before. On a subject with occasions the same holds for the random effects’ block of the search vector; a `kappa` seed moves only its own `kappa`.

Until [\#2788](https://github.com/FeRx-NLME/ferx-core/issues/2788) the other random effects were held. On a strongly correlated Ω that crosses the prior’s ridge. On a melphalan 2-compartment ODE model at a FOCEI plateau, with ρ(η_CL, η_V) = 0.9995, a 2-SD η_CL seed with η_V held was at a prior distance `ηᵀΩ⁻¹η` of about 6×10⁵. The descents from those seeds ran on to `V2` of 10⁻⁶⁰ to 10¹¹⁰, where every ODE solve is stiff. On the same optimizer path, the cold solve of 68 subjects at that plateau went from 78 s to 1.3 s, and the fit from 191 s to 13 s, ending at the same OFV, 2686.670708 (Linux x86_64, one thread).

#### Inter-occasion variability

On a subject with occasions in a `kappa` / `block_kappa` model, the per-coordinate seeds run on the whole search vector: every random effect and each occasion’s `kappa` ([\#2730](https://github.com/FeRx-NLME/ferx-core/issues/2730)). Before \#2730 they did not run on these subjects at all, so `inner_restarts` had no effect there. Each `kappa` seed is placed by that `kappa`’s own variance, and under [nested levels](../model-file/individual-parameters.llms.md) there is one coordinate per group of each level.

The same rule picks the coordinates. A subject with system resets (here a reset on the first record counts too) or time-varying covariates scans every one. Any other subject scans a flat coordinate, and also one with a barrier on the way to its seed: the objective at the midpoint is at least as high as at the seed. An occasion with a few informative samples can have a second solution in `kappa` and be sharply curved at both, so flatness alone would miss it.

A seed’s descent replaces the EBE only when it ends lower and more than 0.5 from it in the prior’s metric, the test the Sobol screen uses, so a unimodal subject is bit-identical to `inner_restarts = 0`.

The cost is `2 * inner_restarts` descents per scanned coordinate, on cold solves only. It grows linearly with the occasions: a reset subject with 3 random effects and 3 `kappa`s on 3 occasions has 12 coordinates, so 24 descents per cold solve at the default. On `examples/warfarin_iov_ode_bloq.ferx` the fit’s CPU time is unchanged, and with an `EVID=4` reset added at each later occasion it rises from 0.56 s to 1.02 s (macOS arm64). Set `inner_restarts = 0` if that is too much for a large ODE model.

Later evaluations keep the `kappa` mode the scan chose. A subject the scan moved starts each warm solve from its last `η̂` and the `κ̂` of the cold solve, not the previous evaluation’s `κ̂`: on an ODE model that would make the objective depend on the optimizer’s path, through the solver’s noise ([\#2508](https://github.com/FeRx-NLME/ferx-core/issues/2508)). Every other subject starts from its last `η̂` with `kappa` at 0 ([\#3386](https://github.com/FeRx-NLME/ferx-core/issues/3386)): holding the cold solve’s `κ̂` for every subject kept a subject whose objective has several modes, such as a readout clipped at a threshold that carries IOV, in one mode for the whole fit, at 1.6–2.6 times the fit time. Until [\#3176](https://github.com/FeRx-NLME/ferx-core/issues/3176) an ODE model restarted `kappa` at 0 instead. A start with a non-zero `η̂` is warm, so it was never scanned again, and a subject with a second `kappa` mode was scored in the one a descent from 0 reaches. A `[mixture]` model kept only `η̂` in each class, so every IOV mixture, closed form included, restarted `kappa` at 0 the same way; each class now starts as the single population does. On `iov_kappa_two_mode` written in `[odes]`, or given two identical mixture classes, the fit never left its start (OFV −4.57); it now reaches the closed form’s −13.5002. On a busulfan ODE model with IOV (299 subjects), the fit takes 75 evaluations instead of 64 at the same OFV (macOS arm64).

The move is chosen on the inner objective, not on the subject’s FOCEI contribution, and the two can disagree: a lower individual mode can raise the OFV. NONMEM’s `MCETA` makes the same choice. On the two-mode dataset in `nonmem_anchor/iov_kappa_two_mode*`, evaluated at fixed parameters:

| Dataset | `inner_restarts = 0` | NONMEM, descent from zero | default | NONMEM, other starts |
|----|----|----|----|----|
| occasion 2 opens with `EVID=4` | 4.2797 | 4.2797 | -4.5724 | -4.5724 (started at the ferx EBEs) |
| no reset | 4.8006 | 4.8006 | -5.2912 | -5.2912 (`MCETA=200`) |

With the reset, `MCETA=200` reports -6.4973: it reaches the same mode for the two-mode subject, and misses a lower inner mode of another subject that the seeds find.

#### The Sobol screen

The per-coordinate seeds above move one random effect at a time, so they cannot reach a mode that only opens when two move together. The one-compartment oral flip-flop is the standard case: when absorption is slower than elimination, the data fit `(ka, k)` and the swapped pair almost equally well, and the twin sits where `η_ka` and `η_V` move together. On a synthetic subject with `ka = 0.02` and `k = CL/V = 0.1`, a cold descent from η = 0 and every axis seed stop at an individual objective of −42.34, while the twin is at −50.16 ([\#2013](https://github.com/FeRx-NLME/ferx-core/issues/2013)).

With `inner_screen = N > 0` (default `100`), each cold multi-start first scores `N` points of a scrambled Sobol sequence mapped to `N(0, 4Ω)`, twice the prior SD on every axis and correlated as Ω is, and runs full inner descents from the `32` lowest: lowest first, each start more than `0.5` in the Ω⁻¹ metric from the starts before it ([\#2863](https://github.com/FeRx-NLME/ferx-core/issues/2863)). It stops once `3` descents have ended more than `0.5` apart from one another, or after `8` descents. One mode’s basin can be much wider than the start spacing, so a large screen whose lowest points crowd that mode would otherwise spend every descent re-finding it. On the \#2863 fit (`inner_restarts = 20`), every `inner_screen` from 100 to 16000 now reaches the lower OFV, −913.67; before, 100, 4000 and 8000 ended at −901.37 ([\#3178](https://github.com/FeRx-NLME/ferx-core/issues/3178)). No finite screen is guaranteed to find every mode. A descent replaces the current EBE only when its objective is lower by more than `1e-9` **and** it lies more than `0.5` from the current EBE in the Ω⁻¹ metric. A descent that comes back to the current mode, even a hair lower, is turned away, so a subject with one mode keeps exactly the EBE it gets with `inner_screen = 0`. The per-coordinate seeds then run as before, from whatever EBE the screen leaves.

The screen runs on the same cold solves as `inner_restarts`, and `inner_restarts = 0` turns it off too. It applies to `focei`, `foce`, `laplace` (any `n_agq`), `gn`, `gn_hybrid` and `trust_region`, to the covariance step’s re-solves and a mixture’s per-class solves, and to SAEM’s final EBE pass. Subjects of a model with inter-occasion variability (`kappa`/`block_kappa`) are not screened, though the [per-coordinate seeds](#inner-restarts-iov) run on them, and neither are the EBEs of `imp`, `impmap` and `bayes`.

The Sobol scramble is seeded from a fixed hash of the subject’s ID, so the result does not depend on the number of threads or on where the subject sits in the data; renaming a subject changes its sequence. At `N = 100` the synthetic flip-flop subject reaches the twin on all 100 sequences tried, in both of the \#2013 configurations. The cost is `N` objective evaluations and up to `8` descents per cold solve; a subject with one mode always pays all `8`. Under the seeded BFGS metric a cold solve runs twice (see above), and so does its screen. On `examples/warfarin.ferx` and `examples/schnider.ferx` the default screen leaves the fit and the sdtab byte-identical to `inner_screen = 0`, and wall time goes from 0.08 s to 0.10 s and from 1.02 s to 1.21 s (macOS arm64, fastest of three runs), measured with the earlier cap of `3` descents. Raising it to `8` took `examples/schnider.ferx` from 0.78 s to 0.85 s on one thread, with the sdtab unchanged.

When the screen moves any subject’s EBE at the final re-solve, the fit reports `W_EBE_START_DEPENDENT` naming those subjects (the first ten, then a count). The warning comes from the final re-solve of every outer path — `focei`, `foce` and `laplace` under any `optimizer`, including `trust_region`, and `gn` and `gn_hybrid` — and from the `maxiter = 0` evaluation. `trust_region` compares its cold re-solve with the optimizer’s own EBEs as the NLopt optimizers do, each subject keeping its lowest candidate when the cold solve misses them. `gn` carries its EBEs warm from its first solve, so at the final estimates it re-solves them cold beside the ones it reports, as a check only: the reported EBEs and OFV stay its own. On both paths the cold solve also raises the other two `W_EBE_START_DEPENDENT` forms when it scores materially worse or better than the optimizer’s EBEs, the latter reporting the fit `converged: false` ([\#2097](https://github.com/FeRx-NLME/ferx-core/issues/2097)). Either their individual objective has more than one mode or a descent from η = 0 stopped short, and in both cases their IPRED, IWRES, CWRES and shrinkage depend on where the inner loop starts.

#### Descents to a known mode

Most of the screen’s descents, and most of the per-coordinate seeds’, lead back to a mode the search already has. Each stops once that is certain: with $r$ the distance to the known mode in the metric of the [search’s curvature](../estimation/foce.llms.md#inner-loop-metric), Newton’s method is bound to approach the mode from $r < \tfrac12$, and the step must point to it, $2 g^\top(\eta - \hat\eta) > g^\top B^{-1} g$. A mode behind a barrier fails the second test, since the gradient points away from it. The search then takes the known mode. A descent already lower than that mode goes on, and an end point where the gradient is still large does not count as a mode. On 130 fits this left every OFV unchanged to $10^{-6}$ and cost 7% less. A search on the plain metric runs each descent to its end.

#### The flip-flop twin seed

The flip-flop twin the screen looks for is known in closed form. On a one-compartment oral model, `(CL, V, ka)` and `(CL, V·k/ka, k)` with `k = CL/V` give exactly the same concentration curve. With `inner_twin_seed = true` (the default), each cold multi-start computes the subject’s `(CL, V, ka)` at the EBE it has, moves `η_V` and `η_KA` both by `ln(k/ka)` to land on that twin, and runs one descent from there, before the screen. The descent is kept under the screen’s rule: lower by more than `1e-9` and more than `0.5` away in the Ω⁻¹ metric. So a subject with one mode keeps exactly the EBE it gets with `inner_twin_seed = false`. On the \#2013 subject the seed alone, with `inner_screen = 0`, reaches the twin at −50.16 in both configurations ([\#2095](https://github.com/FeRx-NLME/ferx-core/issues/2095)). Unlike the screen it is deterministic, and it costs one descent per cold solve.

The seed applies only where the twin is an exact shift of the random effects:

- the model is `one_cpt_oral` on the closed form. ODE models and the two- and three-compartment oral models take no seed; their twin needs a mapping that has not been measured.
- `V` and `KA` are each `θ·exp(η)` on a random effect of their own (covariate factors allowed), and those random effects move no other PK parameter. `KA = TVKA * (1 + ETA_KA)`, `KA = TVKA * exp(0.5 * ETA_KA)`, a random effect shared with `CL`, or no random effect on `KA` all take no seed. There is no numeric inversion.
- every dose goes into the depot (`CMT` 1, bolus or infusion), and every `init(...)` amount sits in the depot and reads nothing the twin moves (`init(depot) = 5` is seeded, `init(depot) = C0 * V` is not). A bolus or infusion into the central compartment decays as `exp(-k·t)` alone and has no flip-flop twin, so a subject with one takes no seed.
- the model has no `[scaling]` expression, no `y = ...` readout (an amount such as `y = central` is `C·V`, which the twin changes), no `[mixture]`, no FREM (`frem_predictions`) and no `[event_model]`, `[binary_model]` or `[markov_model]` endpoint (each can read `V`, `KA` or their random effects outside the concentration curve), and the subject’s parameters do not change in time: no time-varying covariates on any record, including a change carried only on an `EVID=2` or `EVID=3`/`4` row, and no `TIME` in `[individual_parameters]`.

Everything else solves exactly as with `inner_twin_seed = false`, so the seed complements the screen and does not replace it. When the seed moves a subject’s EBE at the final re-solve, that subject is named in the same `W_EBE_START_DEPENDENT` warning as the screen’s.

#### Measuring what the multi-start buys

On a large dataset the cold multi-start can be most of a `maxiter = 0` evaluation. On a synthetic sparse two-compartment IV model with block Ω and 3,000 subjects, the evaluation takes 0.57 s at the defaults and 0.12 s with `inner_restarts = 0`, while the screen moved 2 subjects and the per-coordinate seeds moved none (macOS arm64, one thread, [\#2601](https://github.com/FeRx-NLME/ferx-core/issues/2601)). To see what it buys on your own data, set the environment variable `FERX_PROFILE=1`. At the end of the run, a line on stderr counts the multi-starts that ran and how many moved the EBE through the twin seed, the screen and the per-coordinate seeds:

    [profile] inner multi-start: 6000 run; moved the EBE by twin seed 0, screen 2, axis scan 0

Under the seeded BFGS metric each cold solve runs twice (see [above](#escaping-a-multimodal-individual-objective)), so that count is two per subject per cold pass, and a subject can count under more than one search. If almost nothing moves, `inner_screen = 0` or `inner_restarts = 0` buys the time back. A subject that does move gets a different EBE, and the OFV changes with it.

### Covariance and standard errors

The post-fit covariance step. See [Covariance Step](../estimation/foce.llms.md#covariance-step) for what each estimator means.

#### Which estimator to assemble

| Key | Values | Default | Description |
|----|----|----|----|
| `covariance` | `true`, `false` | `true` | Compute covariance matrix and standard errors |
| `covariance_method` | `r`, `s`, `rsr` | `r` | Which covariance estimator to assemble, mirroring NONMEM `$COVARIANCE MATRIX=`. `r` = inverse Hessian `R⁻¹` (model-based; the default). `s` = inverse score cross-product `S⁻¹` (empirical information). `rsr` = the Huber–White sandwich `R⁻¹SR⁻¹` (robust to model mis-specification; NONMEM’s default). **ferx defaults to `r`, but NONMEM’s `$COVARIANCE` default is `rsr`** — set `covariance_method = rsr` when reconciling SEs against a NONMEM run that used the default `$COV`. `s`/`rsr` are supported for FOCEI, FOCE, and IOV fits and for [mixture](../estimation/mixture.llms.md#standard-errors) fits, whose score is the per-subject mixture marginal (#1956). Each subject’s score is the total derivative of its objective, the EBEs re-estimated at every parameter value, which is what NONMEM’s `MATRIX=S` differentiates (#2974); at a common point ferx’s `s` reproduces NONMEM’s `MATRIX=S` SEs (see [the cross-check](../estimation/foce.llms.md#covariance-estimator-r-s-or-sandwich)). `r` and `rsr` read `R`, analytic or FD, and need it positive-definite. `s` builds no `R` at all (#1803): it needs only a full-rank `S`, and skips the `2n²` re-converged objective evaluations of `R`’s finite-difference stencil. Requires `covariance = true`. The estimator that actually *ran* — not always the one requested — is reported back: see [Which covariance estimator produced these numbers](../output.llms.md#covariance-estimator). |
| `covariance_fallback` | `none`, `sir` | `none` | What to do when the covariance Hessian is non-PD, whether `R` is analytic or finite-difference. `none` leaves the covariance step as failed. `sir` runs SIR with a fallback proposal covariance built from the `\|eigenvalue\|`-rectified Hessian, inflated 4×; the YAML reports SIR-based 95% CIs instead of Hessian SEs. Requires `covariance = true`. Ignored when the Hessian succeeds. Setting `sir = true` arms the same fallback on its own, so this key is only needed to get the fallback without requesting SIR generally. |

#### How the Hessian is computed

| Key | Values | Default | Description |
|----|----|----|----|
| `analytic_cov_hessian` | `true`, `false` | `true` | Use the **exact analytic R-matrix** for the covariance step when the model is in scope, instead of the finite-difference-of-OFV Hessian (#436). The analytic route is the adjoint gradient’s identity one order up (`Uᵀ∇²Ψ U`, \#486; see [FOCE / FOCEI](../estimation/foce.llms.md)), by forward over reverse through the same recorder and likelihood kernel, so it carries no `fd_hessian_step` to tune and no `ε/h²` differencing noise. It covers the subjects the exact outer gradient covers, for every objective — FOCE, FOCEI, `laplace` and AGQ under either anchor — on closed-form and `[odes]` models, IOV and M3 censoring included, at any number of random effects (stacked `[η, κ]` under IOV). The full scope lives on the estimation pages rather than here: [the R-matrix’s scope](../estimation/foce.llms.md#sensitivity-assembly) and, for quadrature fits, [When it applies](../estimation/agq.llms.md#when-it-applies), which also covers the anchor having to be positive-definite at the subject’s mode. TTE, categorical and Markov endpoints are in scope, and so is a FOCE/FOCEI mixture. A model-level exclusion (a mixture under `laplace`/AGQ, an SDE model, `gradient = fd`, …) keeps the whole fit on the finite-difference stencil, which is correct for all of them. A subject-level one does not: since [\#1514](https://github.com/FeRx-NLME/ferx-core/issues/1514) the covariance step assembles the exact term for every in-scope subject and finite-differences only the declining subjects’ own terms, adding them into the same information sum $\sum_i R_i$. Each term is then an estimate of *itself* — the observed information is a per-subject sum, so this is not a blend of two approximations of one matrix — and the fit reports a `W_COV_ANALYTIC_SALVAGE` note naming the salvaged subjects. When at least half the population declines, the whole-population stencil is taken instead: there is no analytic majority left to carry the cost, and rebuilding it subject by subject measured +4% wall for a matrix identical to 7 significant figures. Set `analytic_cov_hessian = false` to force finite differences for an in-scope model (e.g. to reproduce standard errors from a pre-#436 run). |
| `fd_hessian_step` | float | `1e-2` | Initial relative step size for the finite-difference Hessian used in the covariance step. Ignored when the analytic R-matrix (`analytic_cov_hessian`) serves the fit, which differences nothing at the population level. The actual perturbation for packed coordinate `i` is `fd_hessian_step * (s_i + |x_hat[i]|)`, with `s_i = 1` except on an identity-packed θ (one with a negative lower bound) whose declared initial value θ₀ satisfies `0 < |θ₀| < 1`, where `s_i = |θ₀|` ([\#2147](https://github.com/FeRx-NLME/ferx-core/issues/2147)), and on a `[covariate_nn]` weight, where `s_i = 1` always (the weight’s packed value *is* its natural scale; see [Finite-difference steps on the weights](../model-file/covariate-nn.llms.md#finite-difference-steps-on-the-weights)). Without the floor a θ of 0.0077 would be stepped by ~0.01, through zero. The same floor applies to the per-subject score’s finite differences behind `covariance_method = s` / `rsr`, and a mixture’s mixing-probability derivative — taken in θ’s own units, so for any packing — steps `1e-6·max(|θ|, |θ₀|)` when `0 < |θ₀| < 1`. A θ whose estimate lands far below its θ₀ in magnitude is still stepped relative to θ₀; declare θ₀ at the parameter’s scale. [A tighter re-solve can grow it](../estimation/foce.llms.md#small-theta-fd-step). ferx automatically halves this value up to 8 times if any diagonal stencil evaluates to a non-finite value, so in most cases the default requires no tuning. Choosing it by hand is [a trade between two errors](#fd-hessian-step-choice). A `profile`d fit’s `A_p` stencil defaults to `3e-3` ([why](../model-file/parameters.llms.md#profiled-level-blocks)); an explicit value is used as written. Must be positive and finite. |

#### Reconverging the EBEs for the covariance step

| Key | Values | Default | Description |
|----|----|----|----|
| `cov_inner_tol` | float | `inner_tol` (LTBS: `min(inner_tol, 1e-8)`) | Inner EBE-reconvergence tolerance used **only by the covariance step**, decoupled from `inner_tol`. The covariance R-matrix is a second-difference of the reconverged OFV and is more sensitive to EBE precision than the fit itself, so on a flat or weakly-identified surface an EBE converged only to the fit’s `inner_tol` can leave enough residual noise to perturb the standard errors (e.g. the heavily-censored M3 + IOV case in \#654 — set `cov_inner_tol = 1e-11`). This lets the covariance step reconverge tighter without slowing every outer iteration. Unset (default) uses `inner_tol` for ordinary models (SEs unchanged) and `min(inner_tol, 1e-8)` for **closed-form LTBS** models, whose `g = ln(f)` covariance Hessian needs the tighter reconvergence — including LTBS combined with `[iov]` since \#486, when that combination’s inner loop moved onto the same analytic `ln(f)` gradient. The default is deliberately *not* tightened for every model — over-converging some ill-conditioned inner Hessians drives the covariance indefinite — so opt in per model with this key. Must be positive and finite. |

#### Choosing `fd_hessian_step`

On the finite-difference route the step trades two errors against each other: the stencil’s truncation error, which shrinks with the square of the step and biases the curvature, and the noise of reconverging the EBEs at each perturbed point, which grows as the step shrinks. On a smooth, tightly reconverged objective the first dominates, and a smaller step (try `1e-3`) is more accurate. Measured on the `car1` residual-correlation anchor at NONMEM’s optimum with `analytic_cov_hessian = false`, SE(ρ̂) runs 0.30% low at the default, 0.07% low at `5e-3` and 0.003% low at `1e-3`, each halving dividing the gap by four ([\#1975](https://github.com/FeRx-NLME/ferx-core/issues/1975)); the analytic R-matrix, which serves that model by default, matches NONMEM’s `$COV MATRIX=R` to 4e-6. On a noisy objective (ODE models, a loose `cov_inner_tol`) keep the default or go larger — `0.1` is also the remedy when the automatic halving is not enough. An ODE model is not automatically on the noisy side: on a two-dose lagged depot ODE (four subjects, `analytic_cov_hessian = false`) the FD standard errors of `log TVV` and both σ sit 5% from the exact analytic ones at the default, 1.2% at `5e-3`, 0.43% at `3e-3` and 0.25% at `2e-3`, before reconvergence noise takes over at `1e-3` (0.49%) ([\#1526](https://github.com/FeRx-NLME/ferx-core/issues/1526)). The same model with one dose sits at 0.8% at the default. To tell which error you are in, run the step twice, at the default and at half of it: a gap that quarters is truncation, so use the smaller step; one that does not is noise.

### ODE solver tolerances

Accuracy and step budget for `[odes]` models, and for the auto-generated ODE twin that closed-form transit / inverse-Gaussian absorption models carry. See [ODE Models](../model-file/ode-models.llms.md#solver-details).

After a fit, ferx re-scores the OFV once with `ode_reltol` / `ode_abstol` one decade tighter and warns with `W_ODE_OFV_NOT_SETTLED` when it moves by more than 0.1 units: the default is not tight enough for every model ([details](../model-file/ode-models.llms.md#ofv-tolerance-check), \#2994).

#### Where the value comes from

These six keys (and the two stepper keys below) can also arrive from a caller, and precedence is **per key** either way: a key the caller sets wins over the model file for that fit, a key the caller does not set keeps the file’s value. What counts as “set” differs between the two front ends, so check which one you are on.

From **R**, `ferx_fit(settings = list(ode_reltol = 1e-9))` merges your settings onto the model file’s own `[fit_options]` and stamps the result on the model. Every key you name wins — *including* one you name with its default value, so `settings = list(ode_reltol = 1e-4)` does pull a file that pinned `1e-10` back to `1e-4`. Keys you leave out keep whatever the file said.

From **Rust**, `fit(&model, &pop, &params, &options)` — and equally `run_covariance()`, `run_sir()` and `run_sir_core()`, which integrate the same way — compares your `FitOptions` field by field against `FitOptions::default()` and carries only the moved fields for the duration of that call, so a hand-built settings struct cannot silently loosen a model that pinned `ode_reltol = 1e-10`. `ode_abstol` is also carried when `FitOptions::user_set_keys` names it, so a call through `apply_fit_option` can ask for exactly `1e-6`. The consequence is the mirror image of the R rule: asking explicitly for a default value (`ode_reltol = 1e-4`) reads the same as not asking, and the model file still wins. That override also lasts exactly one `fit()` — a later `predict()` on the same `&CompiledModel` integrates at the model file’s values, so a fit’s IPREDs and a subsequent `predict()` can come from different tolerances. Call `model.sync_ode_solver_opts(&options)` on an owned model when both paths must match (that is what the R front end does).

From the **CLI**, a flag follows the R rule, not the Rust one: `ferx` is a caller, so a flag that appears on the command line wins over the model file even when its value is the default. `--data` has always worked that way (it beats the `[data]` block, with a warning when they differ), and since \#1416 `--threads` does too — including `--threads 0` / `--threads auto`, which name the engine’s own worker count rather than going unmentioned. A flag you do not type leaves the file in charge.

Put the key in `[fit_options]` when a model needs a specific accuracy regardless of who runs it.

Set one of these on a model that never integrates — an analytical PK model with no `[odes]` block and no closed-form absorption twin — and the fit warns that the key has no effect (#518), instead of dropping it silently. A model that *does* integrate, including a closed-form transit / inverse-Gaussian model reaching its twin, never draws that warning.

#### `ode_abstol` and the units of the data

`ode_abstol` is in the units of the ODE states, so a fixed default would be too loose for data that are small in the units you chose. When `ode_abstol` is not set, a fit therefore runs at `1e-6 × min(1, s)`, or `1e-8 × min(1, s)` when `laplace` is one of its methods ([why](#ode-abstol-laplace)), and never tighter than `1e-14`. `s` is the smallest of ([\#2960](https://github.com/FeRx-NLME/ferx-core/issues/2960)):

- the largest `|DV|` of each continuous endpoint, on the natural scale (`DV ~ log_additive(...)` data are exponentiated). Censored rows, FREM covariate rows, and an endpoint whose DVs are all zero are left out; binary, categorical, count, Markov and time-to-event rows never count;
- the smallest positive dose. A continuous infusion written as `AMT = 0`, `RATE > 0` has no dose amount, so it adds no scale.

Data and doses at or above 1 keep `1e-6` (`1e-8` under `laplace`). Concentrations up to `4e-4` give `4e-10`. A dose below 1 beside data at or above 1 also tightens the fit, because states below `abstol / reltol` are then abstol-dominated. On three bundled `[odes]` examples with doses ×1e-3 (`mm_iv`, `mm_oral`, `kpd_nonlinear_a50`), the scaled default changed the fit’s wall time by −18 %, −24 % and +51 % against `ode_abstol = 1e-6`, and the OFV by less than 0.01 (macOS arm64, release build; [\#3565](https://github.com/FeRx-NLME/ferx-core/issues/3565)).

To opt out, set the key: a value you write is used as written, `ode_abstol = 1e-6` included. The value a fit used is `ode_abstol` in the fit YAML and `FitResult::scoring_settings` in Rust, beside the fit’s other ODE settings. The Rust functions that start from the fit integrate at all of them: `simulate_with_uncertainty()`, adaptive runs from the fit, and `simulate_at_etas_diag()` / `predict_survival_at_etas_diag()` with `SuppliedEtas::from_fit` ([\#3565](https://github.com/FeRx-NLME/ferx-core/issues/3565)). `run_covariance()` and `run_sir()` re-solve at the recorded settings wherever your options leave a field at its default (a recorded `ode_abstol` also over the model file’s own). A fit with no record (a bundle written by a newer ferx-core whose record could not be read, or a `FitResult` built or edited in Rust) gets the `ode_abstol` a fit would scale to the data (from `1e-6` for a run from the fit, and by the fit’s last method for `run_covariance()` and `run_sir()`): `run_covariance()` and `run_sir()` scale it to the fit’s data, and the runs from the fit to the population they run on. That matches the fit’s only when the same quantity sets both scales: a design without DV is scaled by its smallest dose, which can be looser than the fit’s DV-based scale ([\#3579](https://github.com/FeRx-NLME/ferx-core/issues/3579)). Bootstrap replicates refit at the original data’s `ode_abstol` and the options you give them. Functions that take parameters, not the fit (e.g. `predict()`, `simulate()`, `vpc_tte()`, `vpc_kmmc()`, `vpc_cif()`, `vpc_rtte()`), integrate at the model’s own values. Before calling them, apply the fit’s settings to the model, starting from the model file’s own `[fit_options]` so a pinned value is kept where the fit left it:

``` rust
if let Some(scoring) = &fit.scoring_settings {
    parsed.model.sync_ode_solver_opts(&scoring.ode_options(&parsed.fit_options));
}
```

A simulation with no fit behind it runs at `1e-6`.

#### Why `laplace` starts from 1e-8

`ode_abstol` bounds the error of a state, not of its derivatives. Take an absorption depot that has emptied to below `ode_abstol`. It no longer limits the step of the explicit solver, which grows to its stability limit and keeps the depot hovering at the size of `ode_abstol` instead of letting it vanish. Each step there multiplies the depot by a factor that depends on `KA`, so after `N` steps its `k`-th derivative in `log KA` is of size `ode_abstol × A^k`, with `A` between 4 and 6 times `N`: some hundreds for an oral dose followed over a few days. The exact derivative is zero.

FOCE and FOCEI score first derivatives of the predictions. `laplace` scores second ones, its gradient takes third and its standard errors fourth, so it needs a tighter `ode_abstol` for the same accuracy. On a 24-subject PK/PD model with an indirect response, fitted from 40 starts moved by 1 % ([\#3757](https://github.com/FeRx-NLME/ferx-core/pull/3757)):

| `ode_abstol` | converged | OFV above the optimum, worst start | covariance step regularized |
|----|----|----|----|
| `1e-6` | 30 of 40 | 0.152 | 36 of 40 |
| `1e-8` | 39 of 40 | 0.001 | 0 of 40 |

The optimum is that of an independent implementation with a closed-form PK. The extra steps are the few taken while the depot crosses two more decades. In a method chain every stage runs at `1e-8`, so that the stages integrate the same trajectory. A model whose `ode_reltol` or number of events sets the steps can take more: `warfarin_ode_time.ferx` costs about a third more, for the same result.

`ode_reltol` is not tightened, because every step pays for it. Where it is the limit, the fit says so with `W_ODE_OFV_NOT_SETTLED` or by not converging: set `ode_reltol = 1e-6` and `ode_abstol = 1e-8`. The transit model of `examples/transit_ode_template.ferx` needs that under `laplace` on a 20-subject dataset: it stops far from the optimum at `ode_reltol = 1e-4` and converges at `1e-5` and below.

#### The keys

| Key | Values | Default | Description |
|----|----|----|----|
| `ode_reltol` | float | `1e-4` | RK45 ODE solver **relative** tolerance. Applies to ODE models, and to the auto-generated ODE **twin** that closed-form transit / inverse-Gaussian absorption models (`one_cpt_transit`, `two_cpt_transit`, `one_cpt_ig`, `two_cpt_ig`) use to serve IOV, time-varying-covariate, and `TIME`-switch subjects (#719/#814) — so a call-time override reaches those rerouted fits too; otherwise ignored for analytical PK. The default reproduces analytical closed forms in PRED to ~`1e-4`, but the FOCE objective amplifies solver error, so the OFV of an ODE-form model can differ from its analytical equivalent by several units. Set a tighter value (e.g. `1e-10`) when the ODE-form **OFV** must match an analytical reference; expect slower fits. FD `H` [runs tighter](../estimation/foce.llms.md#fd-jacobian-tolerance). **Standard errors have their own sensitivity**: when the covariance step falls back to the finite-difference Hessian (see [`covariance_regularized`](../warnings.llms.md#codes-covariance)) it divides by `h²` and so amplifies integration noise, and SEs measured on the 3-cpt IV ODE fixture were 2-7x too large at the default, on the plateau from `ode_reltol = 1e-6` / `ode_abstol = 1e-8` (#520). So a covariance step running that stencil (or its per-subject salvage), or `covariance_method = s`, now runs whole — every matrix and its modes, also on an absorption ODE twin — at no looser than `1e-6` / `1e-8`; estimates and OFV are unchanged. A fully analytic R-matrix keeps the fit’s tolerance, and so does `rsr`’s `S` beside it. A tighter fit is left as is (a matrix-exponential solve reads no tolerance, but a segment it declines is integrated at the tighter one); if the tight run cannot be set up, a warning says so. The exact analytic covariance R-matrix, which most Gaussian `[odes]` fits now take, avoids **that** mechanism: it never second-differences the objective, so there is no `1/h²` for integration error to be amplified through, and the \#520 sweep measures it flat across eight orders of magnitude of `ode_reltol`. It is not step-free, though — `third_order_fd_step` finite-differences the `Dual2` sensitivity jet to assemble the third-order blocks, so the analytic route keeps a step sensitivity of its own, across a smooth sensitivity rather than across the objective. Where that step would cross an **event kink** — a lagged-dose arrival, an infusion end, a `zero_order` window edge — the sweep bounds it by the observation-to-event gap, so no sample changes sides of the event between the two points of a difference pair; a subject whose mode sits *on* a moving event (a corner minimum of the inner objective, which a lagged arrival at a dense early sample does produce) has no third derivative there and is declined to the per-subject salvage instead. Before that bound, `SE(TVLAG)` on a lagged-dose fixture moved 27 % with the step ([\#1505](https://github.com/FeRx-NLME/ferx-core/issues/1505)). |
| `ode_abstol` | float | `1e-6` (`laplace`: `1e-8`), [scaled](#ode-abstol-scale) | RK45 ODE solver **absolute** tolerance (companion to `ode_reltol`, on the same models). |
| `ode_max_steps` | integer | `10000` | Max solver steps per integration segment. ODE models and the absorption ODE twin. Raise (e.g. `1000000`) if a tight `ode_reltol` exhausts the step budget on stiff multi-compartment systems. A solve that runs out of steps [counts as failed](../model-file/ode-models.llms.md#unfinished-solves). |
| `ode_stiff_abort_after` | integer ≥ 0, or `off` | `off` | Abandon an integration segment once this many of its steps have **clamped at the minimum step size**, instead of grinding on to `ode_max_steps`. A clamp means the step failed its local-error test and was accepted anyway because `dt` could not shrink further — the segment is *stability*-limited, not accuracy-limited, and the remaining thousands of steps buy wall time rather than accuracy. Off by default: an aborted solve [counts as failed](../model-file/ode-models.llms.md#unfinished-solves), so this trades a slow-but-eventually-integrated segment for a rejected parameter point. On the time-to-event path (which returns an event time rather than a trajectory) an abort is reported as a failed segment. **It applies to every likelihood evaluation, not just the final one**, so a budget that actually bites makes the objective *discontinuous* in θ — a segment that clamps `N-1` times at θ and `N` times at θ+h is scored at the first and rejected at the second — which stalls the outer optimizer and corrupts the finite-difference Hessian the covariance step builds. Treat estimates and standard errors from a fit whose `ode_solver` warning reports a non-zero abort count as diagnostic output, not as results. Reach for it when a fit is grinding and you want it to say so quickly; fix the grinding with `ode_method = auto` (the default) or a named stiff method, then turn the budget off. `0` / `off` / `none` / `false` disable it. |

### ODE stepper selection

Which integrator runs, and whether `auto` may change it mid-segment. See [Stiff systems](../model-file/ode-models.llms.md#stiff-systems) and [Letting ferx pick the stepper](../model-file/ode-models.llms.md#letting-ferx-pick-the-stepper-ode_method--auto).

| Key | Values | Default | Description |
|----|----|----|----|
| `ode_method` | `auto`, `linear`, `rk45`, `vern7`, `rosenbrock23`, `rodas4`, `rodas5p` | `auto` | Which stepper integrates the `[odes]` block — or, for a block that is linear in the states, whether to skip integration: `auto` solves such a model **exactly** by the matrix exponential (NONMEM’s `ADVAN5`), `linear` asserts that it must (a parse error naming the reason on a model that cannot), and naming any integrator opts out. See [Linear models are solved exactly](../model-file/ode-models.llms.md#linear-exact). For every other model there are two axes: `vern7` (Verner 7(6)) buys **order**, for fits that are *accuracy*-limited at tight tolerances — not a blanket upgrade, since it is slower than `rk45` at default tolerances. The three **linearly implicit Rosenbrock** methods buy **stability**, for **stiff** systems — fast reversible binding / TMDD, Michaelis-Menten with `KM` far below observed concentrations, long transit chains, QSP cascades — where an explicit method is stability-limited and grinds down to the minimum step (visible as a fit that crawls, or as `ode_max_steps` being exhausted). `rk45` is the explicit Dormand-Prince method and the fastest choice on a non-stiff model. Pick by tolerance: `rosenbrock23` (aliases `ros23`/`ode23s`) for crude tolerances or rough right-hand sides, `rodas4` at typical `1e-6`–`1e-8`, `rodas5p` at `ode_reltol ≤ 1e-9`. A stiff step is not free — the exact Jacobian (one forward tangent of the `[odes]` program per state), plus one `n × n` factorization — so switch only when stiffness, not accuracy, caps the step (see [below](#stiff-step-cost) for what `n` is). The default `auto` decides per integration segment; see [Stiff systems](../model-file/ode-models.llms.md#stiff-systems) for the full method table and [Letting ferx pick the stepper](../model-file/ode-models.llms.md#letting-ferx-pick-the-stepper-ode_method--auto) for how it decides. |
| `ode_auto_switch` | `true`, `false` | `true` | Let `ode_method = auto` change stepper **inside** an integration segment, not only at its start. The start-of-segment probe is blind to a model that turns stiff only once drug and target have accumulated — a depot-absorption binding model reads `|Re λ|max = 10` when the dose lands and `7.6e3` an hour later. With this on, RK45 evaluates its dimensionless, stage-based stiffness estimate after every accepted step at no extra RHS cost; the verdict counters survive event boundaries. The Jacobian probe remains as a periodic backstop every 25 accepted steps. A switch keeps the accepted state and continues with the stiff stepper; it is one-way, so a segment already on a stiff stepper is never demoted back to RK45 when its fast mode relaxes (#2845). Being a threshold test, it makes the objective **discontinuous in θ**: if a covariance step returns implausible standard errors on a model whose `ode_solver` warning reports mid-segment switches, re-run with `ode_auto_switch = false` (or a named stiff method, which is pinned and takes no such decisions) to see whether the switching is what moved them. Ignored under a named `ode_method`. See [When a segment turns stiff halfway through](../model-file/ode-models.llms.md#mid-segment-switching). |
| `ode_ofv_check` | `true`, `false` | `true` | After the estimates, re-find every subject’s EBEs and re-score the OFV one decade tighter in `ode_reltol` / `ode_abstol`, and warn with `W_ODE_OFV_NOT_SETTLED` when it moves by more than 0.1 ([details](../model-file/ode-models.llms.md#ofv-tolerance-check), \#2994). The check is two inner-loop passes over all subjects, so a run that only scores a model at given estimates (`maxiter = 0`) can spend as much time in it as in the evaluation; its time is `ofv_settlement_wall_time_secs`. `false` skips it, and the fit then carries `W_ODE_OFV_SETTLEMENT_UNCHECKED` saying so (#3157). Ignored, with a notice, on a model that integrates nothing. |

#### Stiff-step cost follows the integrated system, not the state count

The `n × n` factorization a Rosenbrock step pays for is sized by *the system actually being integrated*, which is not always the `[odes]` state count. A **CTMM** endpoint integrates the occupancy system `dP/dt = P·Q(t)`, so an `s`-state chain is an `s²`-state integration and a Rosenbrock method there factors an `s² × s²` matrix per step attempt — a 5-state chain means a 25×25 LU. `ode_method` reaches that solve too, which is what you want when the chain has widely separated transition rates and is genuinely stiff, and is pure overhead otherwise.

### Data handling and diagnostics

How the dataset is interpreted, and what diagnostics are produced alongside the fit.

| Key | Values | Default | Description |
|----|----|----|----|
| `bloq_method` | `drop`, `m3` | `drop` | How to handle rows with `CENS=1` (below LLOQ) or `CENS=-1` (above ULOQ). `m3` enables Beal’s M3 likelihood (see [BLOQ example](../examples/bloq.llms.md)). **Avoid `m3` under `method = focei` when the residual variance depends on the prediction** (proportional or combined error): ω² is biased up and the OFV down, by +8.6 % and −15.3 against AGQ with 22 % of rows censored at a proportional CV of 0.3 ([\#2647](https://github.com/FeRx-NLME/ferx-core/issues/2647)). Use AGQ (`method = laplace` with `n_agq > 1`) for that combination; plain `laplace` fixes the OFV but underestimated ω² by 9.7 % on the same design. Additive error is not affected by this bias. `ferx check` and `fit()` report the combination as `W_FOCEI_M3_PREDICTION_DEPENDENT_VARIANCE`. See [FOCEI with M3](../estimation/foce.llms.md#focei-m3-prediction-dependent-variance). |
| `npde_nsim` | integer ≥ 0 | `0` | Number of Monte-Carlo replicates per subject used to compute the simulation-based [NPDE/NPD diagnostics](#simulation-based-diagnostics-npde-npd) after the fit. `0` (default) disables the computation — no `NPDE`/`NPD` columns are emitted. The same simulation also yields the [`EPRED` and `PWRES`/`EWRES`](#population-weighted-residuals-epred-pwres-ewres) columns. A typical value is `1000`. Cost scales linearly with the count. A single-event time-to-event record is scored too, with its own draws ([Time-to-event records](#npde-tte-records)); on a drug-driven hazard that is one event-time solve per subject per replicate. |
| `npde_seed` | integer | — | RNG seed for the NPDE/NPD simulation, for reproducible diagnostics. Unset falls back to a fixed default. Only used when `npde_nsim > 0`. |
| `npde_match` | `optimal`, `nearest`, `rank`, `none` | `none` | Propensity-score matching of the NPDE/NPD reference distribution’s η to each subject’s posthoc η, for adaptively dosed data (see [Matched reference](#npde-matched-reference)). Only used when `npde_nsim > 0`. |
| `iov_column` | string | — | Name of the occasion column in the dataset (e.g. `OCC`). Supplies occasions when the model uses `kappa` or `block_kappa` declarations. The column must contain integer occasion indices. Case-insensitive. Supported with `foce`, `focei`, `saem`, `imp` and `impmap`. See [IOV documentation](../model-file/iov.llms.md). |
| `iov_occasion` | `column`, `dose`, `time(t₁, …)` | `column` | Derive the IOV occasion partition from the model instead of a data column. `dose`: each administration starts a new occasion. `time(24, 48)`: time-window breakpoints. When set to `dose`/`time(...)`, this overrides `iov_column` (with a warning). See [Declaring occasions in the model](../model-file/iov.llms.md#declaring-occasions-in-the-model). |
| `inits_from_nca` | `true`, `false`, `nca`, `nca_sweep`, `nca_ebe` | `false` | Derive NCA-based starting values from the data before the optimizer loop. `true` (alias for `nca_sweep`) and `false`/`off` toggle the default strategy; the three named values pick a strategy explicitly (see [NCA-based starting values](#nca-based-starting-values)). Fixed thetas are never overwritten; covariate-effect thetas (no mu-referencing link) keep the model default. Most useful with `method = trust_region` or `method = gn` / `method = gn_hybrid`, where bad starting values can cause early stalling. The same estimation is available without running a fit via the CLI flag `--inits-from-nca[=METHOD]` and (in ferx-r) the `ferx_inits_from_nca()` function. |

## NCA-based starting values

`inits_from_nca` estimates starting values directly from the data using non-compartmental analysis (NCA), then optionally refines parameters NCA cannot estimate. All three strategies are NCA-based; they differ only in how much refinement runs on top:

| Value | Strategy | What it does | Typical cost |
|----|----|----|----|
| `nca` | NCA only | Per-subject NCA (AUC, terminal slope, Wagner–Nelson Ka, biexponential peeling for 2/3-cpt) pooled to population geometric means. Leaves parameters NCA can’t reach (peripheral Q/V2, all ODE/PD thetas) at the model default. | \< 5 ms |
| `nca_sweep` | NCA + sweep | Runs `nca`, then sweeps every remaining non-fixed theta over a log-space rRMSE grid using population predictions (etas = 0). Model-agnostic — also covers ODE/PD models. **This is what `true` selects.** | \< 500 ms (analytical) |
| `nca_ebe` | NCA + EBE sweep | Like `nca_sweep` but evaluates the grid with empirical Bayes estimates (etas ≠ 0); more accurate under large IIV (omega \> ~0.2). Falls back to `nca_sweep` for ODE models. | \< 500 ms (analytical) |

The CL eta’s omega is also updated from inter-subject CV² when ≥ 3 subjects have a valid NCA estimate, unless it is `FIX`.

Each pooled estimate is routed to a θ in two steps: find the individual parameter the `[structural_model]` line binds to that PK role, then find that parameter’s θ — through its mu-reference when the parameter’s own line is mu-referenced (`CL = TVCL * exp(ETA_CL)`), otherwise by searching `[parameters]` for a θ whose name is the parameter’s name as a whole word (`TVCL`, `THCL`, `THETA_CL`, `CL_POP` for `CL`; never `CLWT_EXP`, and never `TVCL` for `V`).

The first step is exact **when a declared individual parameter binds the role**. An intermediate the block declares on the way — `CLWT = exp(CLWT_EXP * log(WT/70))` above `CL = TVCL * CLWT * exp(ETA_CL)`, say — is never mistaken for the role it feeds, whatever order the block declares it in. Through ferx 0.4.0 such an intermediate could capture the role when it was declared *before* the bound parameter: the clearance estimate landed on `CLWT_EXP`, the allometric exponent (pinned at its upper bound, since a clearance is not an exponent), `TVCL` never moved, and `ETA_CL`’s variance was left at the model default (#1899).

A role bound to a **literal** (`cl=1.0`) or to `TIME` has no owning parameter and nothing for NCA to estimate, so no θ is written for it and the warnings say so. Earlier versions fell back to searching every θ for the canonical slot name, so a readout coefficient called `THCL_A` received the pooled clearance (#1930).

The second step reads the mu-reference **on the parameter’s own line**, whatever the η is called: `V = TVV * exp(ETA_VOL)` resolves `V` to `TVV`. Only when the parameter’s line carries no mu-reference — it reads an η-carrying intermediate, say — is the η matched **by name**: it must be called exactly the parameter’s name or end in `_<PARAM>` (`ETA_V`, `IIV_V`), and if its mu-reference sits on another parameter’s line, the parameter must actually read that one. An `ETA_CL` on an unrelated `S = THS * exp(ETA_CL)` is `S`’s, not `CL`’s, and so is it when that cannot be checked — a `CL` assigned inside an `if` block. If two η names qualify that way and point at different θ, the lookup is ambiguous, so nothing is written for that role and a warning names both candidates. Through ferx 0.4.0 one of them was picked by hash iteration order, so the start values could differ between runs of the same model on the same data (#1930).

A parameter with no mu-reference at all is matched to a θ by name **as a whole word**, so `V = TVV` resolves to `TVV` even next to a `theta TVCL`. Through ferx 0.4.0 it resolved to `TVCL` — the first θ whose name merely *contained* `V` — which then received the volume estimate instead of the clearance one, while `TVV` was never written (#1922). When two θ match the name equally well, the role is left at its model default with a warning rather than guessed, and no weaker fallback is consulted.

If two roles still resolve to one θ — `CL` and `V` mu-referenced to the same `TVX`, say — neither estimate is written, that θ keeps its model default, and a warning names the roles. Every role the model reads counts, including the ones NCA never estimates: a `CL` sharing one θ with `F`, or with a transit model’s `n`, leaves it untouched rather than letting the clearance move the other role. The θ also stays out of the `nca_sweep` and `nca_ebe` sweeps that follow, so it really does start at its model default.

When `nca_sweep` is enabled but the fit fails to converge or the OFV looks suspiciously high, try `nca_ebe`.

## Simulation-based diagnostics (NPDE / NPD)

Setting `npde_nsim > 0` adds two simulation-based goodness-of-fit columns to the `sdtab` output: **NPD** (Normalized Prediction Discrepancies) and **NPDE** (Normalized Prediction Distribution Errors). Unlike CWRES — which linearises the model around the conditional mode and so inherits the bias of a first-order approximation — NPDE/NPD are built entirely from Monte-Carlo simulation under the fitted model, so they are robust to model nonlinearity and to non-Gaussian random effects (Brendel et al. 2006; Comets et al. 2008, the `npde` R package).

``` ini
[fit_options]
method = focei
npde_nsim = 1000     # replicates per subject (off when 0, the default)
npde_seed = 12345    # optional, for reproducibility
```

The **effective** seed actually used — the explicit `npde_seed` when given, otherwise the built-in default — is recorded as `model: npde_seed:` in the `{model}-fit.yaml` output (and round-trips through `.fitrx`), so the `NPDE`/`NPD` columns can always be regenerated from the saved fit, even when no seed was set in the model file. The line is omitted when NPDE did not run (`npde_nsim = 0`).

For each observation `y_ij`, ferx simulates `K = npde_nsim` replicates under the fitted `θ/Ω/Σ` (sampling `η ~ N(0, Ω)` and the residual error), evaluated at the subject’s own observation design:

- **NPD** (no decorrelation): `pd_ij` is the empirical CDF of the simulated values at observation `ij`, and `npd_ij = Φ⁻¹(pd_ij)`.
- **NPDE** (decorrelated): within each subject the observed and simulated vectors are decorrelated with the empirical mean and Cholesky factor of the simulated covariance (the Brendel/Comets procedure) *before* the empirical CDF and inverse- normal transform. This removes the within-subject correlation that NPD ignores.

Empirical-CDF probabilities at 0 or 1 are clamped to `[1/(2K), 1 − 1/(2K)]` before `Φ⁻¹`, matching the `npde`-package convention, so the scores stay finite.

For a `kappa` (IOV) model the reference draws one κ ~ N(0, Ω_(IOV)) per occasion group, so it needs the subjects’ occasion labels. The post-fit step sees the labels the fit used, whether read from `iov_column` or derived by `iov_occasion = dose | time(...)`. A caller computing NPDE **after** the fit with `stats::npde::compute_npde_npd` on a re-read population passes the fit’s rule as its `iov_occasion` argument (`FitResult::iov_occasion`); without it a rule-derived model’s population has no labels and its reference is built at κ = 0 (#1980). `compute_npde_npd_diag` reports a subject left without a label as `W_IOV_NO_OCCASIONS`.

On an inverse-Gaussian absorption closed form with no ODE twin, a reference replicate whose sampled η puts it in the flip-flop regime (disposition rate ≥ the tilting abscissa) has its whole dose-driven concentration clamped to zero, so it enters the reference as an undosed profile and shifts every NPDE / NPD scored against it. The point estimate being in-domain does not rule this out. Both the post-fit step (on `FitResult::warnings`) and `compute_npde_npd_diag` report how many replicates crossed as `W_SIMULATED_FLIP_FLOP` (#1928); rewriting the model as an explicit ODE removes the clamp.

**Under a correctly specified model, NPDE follows a standard normal distribution.** On the warfarin example (`examples/warfarin.ferx`, `data/warfarin.csv`), a converged FOCEI fit with `npde_nsim = 1000` gives the expected mean-zero, unit-variance distribution:

| Diagnostic | mean | variance | reference |
|----|----|----|----|
| NPDE | 0.006 | 1.02 | ≈ N(0, 1) |
| NPD | −0.002 | 0.88 | mean ≈ 0; variance \< 1 because NPD retains within-subject correlation |

This matches the `npde` R package’s `autonpde()` (same Cholesky decorrelation and edge-clamping) to Monte-Carlo noise. See `tests/npde_validation.rs` for the engine-side check and an R reproduction recipe.

### NONMEM cross-validation

Two reference pipelines are used. The warfarin check below post-processes a NONMEM `$SIMULATION` with the `npde` R package; the IOV anchor further down uses NONMEM’s own `$TABLE ... NPDE NPD ESAMPLE=` output directly. The same warfarin data was fit with NONMEM 7.5.1 (`ADVAN2 TRANS2`, `METHOD=1 INTER`, proportional error) and the two fits agree, so any difference in the diagnostics is attributable to the NPDE computation rather than the fit:

| Quantity | ferx (FOCEI) | NONMEM 7.5.1 |
|----------|--------------|--------------|
| TVCL     | 0.1328       | 0.1327       |
| TVV      | 7.738        | 7.738        |
| TVKA     | 0.817        | 0.811        |
| OFV      | −286.0015    | −286.0042    |

Feeding a 1000-replicate NONMEM `$SIMULATION` (under the NONMEM estimates) and the observed data to `npde::autonpde()` (Cholesky decorrelation, edge-clamping) reproduces ferx’s NPDE/NPD on the same 110 observations:

| Diagnostic | ferx mean | ferx var | npde-pkg mean | npde-pkg var |
|------------|-----------|----------|---------------|--------------|
| NPDE       | 0.005     | 1.09     | 0.036         | 1.04         |
| NPD        | −0.009    | 0.91     | −0.004        | 0.91         |

The NPD variance (the quantity that should sit below 1 because NPD retains the within-subject correlation) matches to three figures (0.91 vs 0.91); the small NPDE-variance gap is Monte-Carlo noise between two independent simulation draws. Both engines give NPDE ≈ N(0, 1) and a mean-zero NPD, as expected under this well-specified model.

### Matched reference for adaptive dosing

When doses were adapted to each patient’s own PK (TDM, for example a larger dose for a high-clearance patient), the design carries information about η. The standard reference pairs each subject’s design with an independently drawn η, so the scores trend against the design: high-dose subjects score low and low-dose subjects high, on a correctly specified model. `npde_match` restores the design↔︎η association the way [`SimulateOptions::match_method`](../api/simulation.llms.md) does for a VPC (#396, \#3388): for each replicate, ferx draws one η per subject from N(0, Ω) and assigns the draws to subjects by Mahalanobis distance under Ω to their posthoc η.

``` ini
[fit_options]
npde_nsim  = 1000
npde_match = optimal   # or nearest, rank
```

- `optimal` minimises the total matched distance (recommended), `nearest` matches greedily in subject order, and `rank` pairs by the rank of the Mahalanobis norm. Because `rank` uses only the norm, it cannot see the sign of a single η.
- The posthoc η come from a single MAP pass at the fitted parameters, the same pass the matched simulation runs. Only η is matched. An occasion κ is still drawn independently per occasion, as are the residual errors. A FREM model is matched on its whole η vector, covariate η included, as in the matched simulation.
- Refused with `E_PROPENSITY_INPUT` on a `[mixture]` model, an empty population, a subject with no observations or a non-finite `DV`.
- Matching applies to the Gaussian NPDE/NPD/EPRED/PWRES columns. Time-to-event records are scored against the unmatched reference.
- `optimal` matching costs O(n³) per replicate for n subjects, so on large populations it can take longer than the simulation. `nearest` and `rank` cost O(n²).

On a one-compartment fixture with a dose of `100 · CL_i / TVCL` (60 subjects, 200 replicates, six seeds), the correlation of NPD with log dose is −0.87 to −0.91 unmatched, −0.38 to +0.26 with `optimal` and −0.36 to −0.08 with `nearest`. The matched pooled NPDE keeps a variance near 1 (0.81 to 1.13 with `optimal`), but its mean moves with how far the sample’s posthoc η sit from the N(0, Ω) quantiles (−0.33 to +0.59). Read a matched NPDE for its trends against the design, TIME and PRED, not its overall mean. NONMEM has no matched NPDE. The test oracles are the unmatched reference (one subject, where the assignment is the identity) and the matched simulation: `simulate_with_options` with `match_method` and `seed` equal to `npde_seed` (42 when unset) gives every subject the same η in every replicate as the matched NPDE reference (`src/stats/npde_match_tests.rs`). `stats::npde::compute_npde_npd` takes the same choice as its `match_method` argument. A matched fit records the method as `model: npde_match:` in `{model}-fit.yaml` (and in `.fitrx`), beside `npde_seed`, so the matched scores can be regenerated from the saved fit. The line is absent when the reference was unmatched.

### Limitations

M3/BLQ censored observations need the predictive-CDF variant and are out of scope: rows the fit scores as censored — `CENS != 0` **under `bloq_method = m3`** — are emitted as empty/`NaN` (matching the CWRES/IWRES convention), and a subject’s NPDE is `NaN` as a whole when it has any such row, since the within-subject decorrelation would otherwise mix the LLOQ into the uncensored rows. Under the default `bloq_method = drop` a `CENS != 0` row is fitted as an ordinary observation at its `DV`, so it is also scored as one here and does not void its subject’s NPDE (#1499). NPDE also requires more replicates than a subject has observations (`npde_nsim > n_obs`) for a full-rank simulated covariance; otherwise that subject’s NPDE is `NaN` (NPD is still computed).

The fit reports each case. `W_NPDE_CENSORED_SUBJECTS` counts the subjects left without an NPDE by an M3-censored row, and the share of the observations they hold. Imputing the censored rows, so that these subjects are scored, is planned for 0.6.0 (#3575). `W_NPDE_RANK_DEFICIENT` counts the other subjects with `npde_nsim ≤ n_obs` and names the count `npde_nsim` must exceed to score them all. Both also come from `compute_npde_npd_diag()` (#3573).

### Time-to-event records

With `npde_nsim > 0` a **single-event** time-to-event record gets a score in the `NPDE` and `NPD` columns of its sdtab row ([\#1889](https://github.com/FeRx-NLME/ferx-core/issues/1889)). The two columns hold the same number there: one event per subject leaves nothing to decorrelate. `EPRED`, `EWRES` and `PWRES` stay blank on a TTE row, since a single event has no replicate mean to subtract. The five columns come together, so a fit with only TTE records has `EPRED`, `EWRES` and `PWRES` columns too, blank on every row.

The record is scored against the model’s population predictive distribution of the event time. With `F̂(y)` the fraction of the `K = npde_nsim` simulated replicates of the subject that have an event before `y`:

- an observed event at `t` has `pd = F̂(t)`;
- a time right-censored at `c` has `pd` drawn uniformly between `F̂(c)` and 1. The data say only that the event lies past `c`, so the score is imputed from the part of the predictive distribution past `c`.

`NPDE = Φ⁻¹(pd)` after the same `[1/(2K), 1 − 1/(2K)]` clamp. An event earlier than the model predicts has a negative score, the direction a low concentration has. Under a correct model the scores are N(0, 1) when censoring is independent of the event time given the model, the assumption the likelihood itself makes.

On a joint PK-TTE subject the concentration rows keep their scores unchanged: the TTE record is scored from separate draws and never enters the within-subject decorrelation. The seed is the same `npde_seed`.

Repeated events, competing risks, left truncation and interval-censored records have no score yet. The fit still succeeds: the TTE cells stay blank and the fit carries one `W_NPDE_TTE_SKIPPED` warning that says which of these it met. The other rows are scored as usual.

`stats::npde::compute_tte_npde` computes the same scores after the fit. Given the fitted parameters (`fitted_params_from_result`) and the recorded `npde_seed` it reproduces the stored cells: a score is a count of replicates, so it does not move with the last bits of a recomputed Ω factor unless a simulated time lies within rounding of the record’s own time. Called directly it returns `E_NPDE_TTE_INPUT` for an input it cannot score. The rule, the validation and what the R `npde` package can and cannot check are in [Simulation-based npde](../estimation/tte.llms.md#tte-npde).

### Inter-occasion variability (IOV)

For an IOV (`kappa`) model the reference distribution draws one independent $\kappa_{i,o} \sim N(0, \Omega_{\text{IOV}})$ per occasion, exactly as [`simulate()`](../model-file/simulation.llms.md#simulation-process) does, so the predictive variance NPDE/NPD are scored against carries its inter-occasion component. Earlier versions held every kappa at zero here, which left the reference too narrow and the scores correspondingly over-dispersed — a well-specified IOV model looked mis-specified. Non-IOV models are unaffected and their scores are unchanged.

The cross-tool check is `tests/npde_iov_nonmem_anchor.rs`: 60 subjects, three `EVID=4` occasions each, all parameters fixed at the simulating values on both sides, `ESAMPLE = nsim = 2000`. Row by row, ferx and NONMEM agree to a worst `|ΔNPD|` of 0.226 and `|ΔNPDE|` of 0.280 — Monte-Carlo noise between two independent 2000-draw empirical CDFs. Forcing $\Omega_{\text{IOV}}$ to zero (the old behaviour) breaks that agreement to 0.895 and 4.389.

### Correlated residuals (`block_sigma`)

For a model with a `block_sigma`, the reference distribution draws its residuals at the correlation of the parameter set being scored. After a fit, that is the fitted ρ, not the value declared in the model file. Rows that `simulate()` pairs (the same time and occasion, or the same `L2` id) are drawn jointly from the dense residual covariance, as `simulate()` draws them. The pairing shows in NPDE, the decorrelated score. A paired row’s NPD is its own marginal and does not depend on the pairing. A `FIX`ed `block_sigma` on unpaired rows is drawn exactly as before, so its scores are unchanged. A `ModelParameters` built without correlations falls back to the model’s declaration. Earlier versions drew every row independently at the declared ρ (#1733).

The cross-tool check is `tests/npde_block_sigma_nonmem_anchor.rs`, with NONMEM’s `$SIGMA BLOCK(2)` fixed at the fitted ρ. A `combined` error at ρ = −0.9 agrees to a worst `|ΔNPDE|` of 0.286, and a total/unbound pair sharing an `L2` id at ρ = −0.8 agrees to 0.288. Drawing at the declared ρ instead breaks these to 1.75 and 2.55. On the second row of an `L2` record NONMEM’s NPD is not that row’s marginal: it follows the partner row’s score, about 2 apart from ferx’s. Compare NPDE there, not NPD.

### NPDE decorrelation: ferx follows the `npde` package, not NONMEM’s default

NONMEM *does* emit NPDE and NPD natively — `$TABLE ID TIME DV NPDE NPD ESAMPLE=2000 SEED=…` — but its default decorrelation is **not** the one the `npde` R package (and ferx) use. Decorrelating a within-subject vector is not unique:

|  | factor of the simulated covariance | used by |
|----|----|----|
| symmetric square root | eigen-based, the CWRES convention | NONMEM, by default |
| Cholesky factor | Brendel/Comets, `npde::autonpde()` | ferx, and NONMEM with `WRESCHOL` |

On the anchor above, the same NONMEM run writes a **bit-identical** NPD column either way (NPD carries no decorrelation) while its NPDE correlates 0.868 with ferx’s by default and 0.997 with `WRESCHOL` on. So compare NPDE against a `WRESCHOL` table; comparing against the default one is comparing two different statistics.

## Population-weighted residuals (EPRED / PWRES / EWRES)

The NPDE simulation also yields two columns at no extra cost, written whenever `npde_nsim > 0` (#2871):

- **`EPRED`**: the per-observation mean of the `K` simulated replicates, `E_sim[y]`. This is NONMEM’s `$TABLE EPRED`. It is not `PRED`: `PRED` is the prediction at η = 0, while `EPRED` averages over η ~ Ω and ε, and the two differ whenever the model is nonlinear in η. Under `CL = TVCL·exp(η)` the expected concentration is not the typical-value one.
- **`PWRES`**, also written as **`EWRES`** (the same values under Monolix’s and NONMEM’s names): the population-weighted residual `PWRES_i = Σ_sim^(-1/2) (y_i − EPRED_i)`, with `Σ_sim` the empirical within-subject covariance of the replicates. This is the simulation-based analogue of CWRES, with no FOCE linearization.

### PWRES, CWRES or NPDE?

|  | built from | linear in `y` | valid after |
|----|----|----|----|
| CWRES | FOCE linearization around η̂ | yes | FOCE / FOCEI fits; poor for models strongly nonlinear in η |
| PWRES / EWRES | first two moments of the simulation | yes | any estimator (SAEM, IMP, Bayes) |
| NPDE | full simulated distribution (rank) | no | any estimator |

PWRES keeps the magnitude of an outlier, which NPDE does not. NPDE is a rank, so it saturates near `Φ⁻¹(1/(2K))` and a 6-SD outlier scores the same as a 3.5-SD one. PWRES is linear in `y`, so the 6-SD outlier stays at about 6.

**PWRES uses only the first two moments.** It is N(0, 1) under the true model only when the marginal distribution of `y` is Gaussian. A skewed marginal, such as log-normal IIV or a proportional error, can show a non-zero mean or a skewed spread even when the model is correct. NPDE has no such caveat, so it stays the primary simulation-based diagnostic. This is also why Monolix hides PWRES by default. Use PWRES to see how large a misfit is, and NPDE to decide whether there is one.

Rows follow NPDE’s rules. `PWRES` is `NaN` wherever `NPDE` is: for a subject with an M3-censored row, or one with `npde_nsim ≤ n_obs`. `EPRED` needs no decorrelation, so it is written on every row, censored ones included, like `PRED`.

### Decorrelation: PWRES follows NONMEM’s default, NPDE does not

The two columns decorrelate with different factors of the same simulated covariance. The choices are independent and fixed:

| column | factor | matches |
|----|----|----|
| `PWRES` / `EWRES` | symmetric inverse square root `V Λ^(-1/2) Vᵀ` | NONMEM’s default `EWRES` and ferx’s `CWRES` |
| `NPDE` | Cholesky factor | `npde::autonpde()`, NONMEM’s `NPDE` under `WRESCHOL` |

Both factors give the same per-subject norm, `√(rᵀ Σ⁻¹ r)`, but different per-observation values whenever the observations are correlated. Compare ferx’s `PWRES` against a NONMEM `EWRES` table written **without** `WRESCHOL`, and ferx’s `NPDE` against one written **with** it.

### NONMEM cross-validation of PWRES

`tests/pwres_iov_nonmem_anchor.rs` reuses the IOV anchor above: 60 subjects with 9 correlated observations each, all parameters fixed, and `$TABLE EPRED EWRES ESAMPLE=2000` against `npde_nsim = 2000` (`nonmem_anchor/pwres_iov_anchor.ctl`). The random streams differ, so agreement is up to Monte-Carlo error:

| NONMEM table          | worst relative \|ΔEPRED\| | worst \|ΔEWRES\| | rms ΔEWRES |
|-----------------------|---------------------------|------------------|------------|
| default (symmetric)   | 0.027                     | 0.207            | 0.053      |
| `WRESCHOL` (Cholesky) | 0.027                     | 1.809            | 0.504      |

`EPRED` is identical in the two NONMEM runs. Only the decorrelation changes, and ferx’s `PWRES` matches the default table, not the `WRESCHOL` one.

The engine-side check is a closed form. For a model whose first two moments are exact, `y_j = B·exp(η_B) + η_S·t_j + ε_j`, ferx’s `EPRED` and `PWRES` converge to `E[y] = B·e^{ω_B/2}` and to `Σ^(-1/2)(y − E[y])` from the exact covariance. See `src/stats/npde_pwres_tests.rs`.

## Estimation Methods

### FOCEI (default)

    method = focei

FOCE with Interaction. Includes the dependence of the residual error on random effects. More accurate than FOCE when the error model depends on individual predictions, but slightly slower.

### FOCE

    method = foce

First-Order Conditional Estimation. Linearizes the model around the empirical Bayes estimates. Fast and reliable for most models.

### Laplace

    method = laplace

The **Laplace approximation with the exact Hessian** — NONMEM `$EST METHOD=1 LAPLACIAN` (alias `laplacian`).

This is *not* the same estimator as `focei`. Both approximate the marginal likelihood with a single Gaussian at the empirical-Bayes mode, but FOCEI builds that Gaussian from the **Gauss-Newton** Hessian `CᵀC + Ω⁻¹` (which drops `∂²f/∂η²`), while `laplace` differentiates the true conditional likelihood. It therefore carries the curvature of the η-dependent residual variance that the Gauss-Newton form discards — which is why it reproduces NONMEM’s LAPLACIAN to six significant figures where FOCEI lands on a different value.

At the default `n_agq = 1` it is a single Gaussian at the mode; the `n_agq` argument generalizes it to adaptive Gauss-Hermite quadrature (below). Same objective, same analytic gradient, same covariance step. It is the cheapest configuration (one node, no grid) and on warfarin it is *faster* than FOCEI.

Use `n_agq = 1` when you want a NONMEM-`LAPLACIAN`-comparable fit, or a Laplace baseline to raise `n_agq` from. See the [AGQ page](../estimation/agq.llms.md).

### `n_agq` — adaptive Gauss-Hermite quadrature

    method = laplace
    n_agq  = 3

`n_agq` is an **argument**, not a separate method (there is no `method = agq`). It sets the Gauss-Hermite nodes per random effect. `n_agq = 1` (default) is the classical single-point method; `n_agq > 1` evaluates the **exact** conditional likelihood on a grid around the empirical-Bayes mode, refining the marginal toward the exact integral. It makes no Gaussian-residual assumption, so it is the deterministic option for non-Gaussian endpoints (TTE, categorical). Cost is `n_agq ^ n_eta` per subject per iteration, so it suits models with few random effects (`n_eta ≤ 4`).

The **method name selects the Hessian anchor**: `method = laplace` places the grid with the exact Hessian, `method = focei` with the Gauss-Newton `H̃`. So `method = focei` with `n_agq > 1` is the Gauss-Newton-anchored quadrature — FOCEI refined toward the exact marginal. See the [AGQ page](../estimation/agq.llms.md).

#### `agq_eval_only` — AGQ as a likelihood evaluator

    method        = vi, laplace
    n_agq         = 21
    agq_eval_only = true

With `agq_eval_only = true` a `laplace` stage stops being an estimator and becomes a pure **evaluator**: it reconverges the EBEs at the parameters it was handed, evaluates the adaptive-quadrature marginal there, and reports it as `ofv`. The preceding stage’s `θ`, `Ω` and `σ` are left exactly as they were. It must be the final stage — an evaluator mid-chain would report a likelihood at parameters the next stage overwrites.

This is the deterministic counterpart to `method = [..., imp]` with `imp_eval_only = true`. Both turn a fitted point into a `−2 log L`; the AGQ route carries **no Monte-Carlo error**, so two runs agree bit for bit, at the cost of `n_agq ^ n_eta` likelihood evaluations per subject.

Two uses:

- **Finishing a VI fit.** The ELBO is a lower bound, not a likelihood, so `ofv` is `NaN` by default. This gives a real marginal likelihood at the VI estimate — and being deterministic, it is directly comparable across VI fits. `vi_final_ofv = laplace` is the same idea pinned at one node.
- **Checking a bound or an approximation.** Because `−2·ELBO ≥ −2 log p(y)` must hold, evaluating the marginal at a VI point tells you how tight the variational approximation actually is. The same comparison against a FOCE/FOCEI OFV measures what the first-order approximation costs on your model.

The EBEs are recomputed rather than inherited, because adaptive quadrature centres its grid on the conditional mode and scales it by the posterior Hessian — and a VI stage reports variational *means*, which are not modes.

### SAEM

    method = saem

Stochastic Approximation EM. Uses Metropolis-Hastings sampling instead of MAP optimization for random effects. More robust to local minima; recommended for complex models with many random effects.

### VI

    method = vi

**Variational inference.** Instead of profiling the random effects out at their mode (FOCE) or sampling them (SAEM), VI fits a tractable posterior `q(η)` per subject and optimizes its parameters jointly with θ/Ω/Σ by maximizing the evidence lower bound. There is no inner loop.

Suits deep compartment models (`[covariate_nn]`), models where the FOCE inner loop is unstable, and cases where you want a per-subject posterior *covariance* without paying for a Hessian — VI produces one as a by-product.

**Its objective is a lower bound, not a likelihood.** `ofv` is `NaN` after a VI fit by default rather than being filled with a number that is not comparable to a FOCE or SAEM OFV. Set `vi_final_ofv = laplace`, or chain `method = vi, laplace` with `agq_eval_only = true` (deterministic) or `method = vi, imp` with `imp_eval_only = true` (importance sampling), to evaluate a genuine marginal likelihood at the VI estimate. Inter-occasion variability (`[iov]`) is supported — `q` spans the stacked `[η, κ₁ … κ_K]` vector and the per-occasion posterior means are reported under `vi$kappa_means`. Non-Gaussian endpoints (TTE / categorical) are not: VI’s data term would omit their likelihood contribution, so the model is rejected rather than silently mis-fitted. See the [VI page](../estimation/vi.llms.md).

## AGQ-Specific Options

| Key | Default | Description |
|----|----|----|
| `n_agq` | `1` | Gauss-Hermite nodes **per random effect**. `1` reproduces the Laplace approximation exactly; odd values are conventional (they keep a node at the mode). Max `21`. The tensor grid costs `n_agq ^ n_eta` likelihood evaluations per subject per outer iteration, and a fit whose grid exceeds 100 000 nodes is rejected at check time — lower `n_agq`, use fewer random effects, or switch to `saem` / `imp`. |

## SAEM-Specific Options

### Schedule and E-step

| Key | Default | Description |
|----|----|----|
| `n_exploration` | `150` | Phase 1 iterations (step size = 1) |
| `n_convergence` | `250` | Phase 2 iterations (step size $(k-K_1)^{-\alpha}$, see `saem_step_exponent`) |
| `saem_step_exponent` | `0.6` | Exponent α of the Phase 2 step size $(k-K_1)^{-\alpha}$, in (0.5, 1\]. `1` is the classical 1/k step used before \#3433; below 1 the convergence phase forgets the exploration phase’s end state faster. See [Step exponent](../estimation/saem.llms.md#step-exponent). |
| `n_mh_steps` | `auto` | Block Metropolis-Hastings steps per subject per iteration, or `auto` — the default — to size it from the dataset as `2.5 × observations per subject per η`, clamped to `[6, 20]`. Also sizes the componentwise decorrelating kernel that prevents block-Ω collapse (`max(2, n_mh_steps / n_eta)` sweeps; multi-η models only — skipped when `n_eta < 2`). When `n_leapfrog > 0`, this applies to subjects that fall back to MH (see below); HMC subjects use one proposal per iteration regardless. `method = bayes` reads this option but **not** the `auto` rule: its η block keeps the historical fixed count of 20 unless you set one (the rule is calibrated on SAEM, whose componentwise kernel that sampler does not run). See [Choosing `n_mh_steps`](../estimation/saem.llms.md#choosing-n_mh_steps). |
| `n_leapfrog` | `0` | Leapfrog steps per HMC proposal (0 = use MH; see below). When \> 0, subjects for which HMC is unavailable (ODE model, missing analytical PK path, non-finite Ω, unsupported TV-cov path) fall back to MH using `n_mh_steps` proposals. |
| `adapt_interval` | `50` | Iterations between step-size adaptation, under `scale_adaptation = interval`. Also governs the κ (IOV) scales under either rule. |
| `scale_adaptation` | `robbins_monro` | How the MH step scales are adapted. `interval` is the historical rule (×1.1 / ×0.9 every `adapt_interval`); `robbins_monro` steps `log δ` every iteration by `c·k^-0.6·(accept − target)`. The interval rule can only move `δ` by `1.1^n` / `0.9^n` over the `n` times it fires, which on a 400-iteration run is 8 — not enough reach for a model whose optimal step is an order of magnitude from the start — `examples/warfarin_saem.ferx` spends an entire run at 2–4 % acceptance against a 40 % target under it. `robbins_monro` became the default in \#1449, together with `scale_deadband`; set `scale_adaptation = interval` for the historical rule. See the [SAEM page](../estimation/saem.llms.md#adaptive-step-sizes). |
| `scale_deadband` | `0.15,0.60` | Acceptance window `lo,hi` in which the `robbins_monro` step is **skipped**, leaving the scale untouched; outside it the ordinary step applies. `none` steps on every iteration, which is the unbanded rule of \#1444. Ignored under `scale_adaptation = interval`. A band wider than the spread of the per-iteration rate freezes the scales rather than disabling the band, so `0,1` is rejected — see the [SAEM page](../estimation/saem.llms.md#scale_deadband-only-correct-a-chain-that-is-off-target). |
| `omega_burnin` | `20` | Initial exploration iterations during which Ω (and Ω_(IOV)) are held at their starting values while the MH chain warms up. Clamped to `n_exploration`; set `0` to disable. Prevents the Ω collapse described in the SAEM page. |
| `saem_px` | `false` | Parameter-expanded SAEM (PX-SAEM): after each Ω update, rescale every mu-referenced diagonal η by the factor the data choose at the current draws, so Ω converges at the data’s rate instead of EM’s. Speeds Ω under high missing information (strong shrinkage). **Experimental**, off by default; see [Parameter expansion](../estimation/saem.llms.md#saem-px). |
| `seed` | `12345` | RNG seed for reproducibility |

### Reported objective

| Key | Default | Description |
|----|----|----|
| `saem_ofv` | `saem` | Which objective a SAEM fit reports as `ofv`. `saem`: NONMEM’s `SAEMOBJ`, the objective it prints for the SAEM step (`−2 Σ log` of the mean joint density of data and random effects over the convergence draws, no 2π constants); **not a likelihood**, not comparable across models, and there is no AIC/BIC under it (`null`; a model search stops with an error naming `saem_ofv = imp`); a mixture reports the `imp` value with a warning; IOV models average the joint density of the data, η and κ draws (not NONMEM-anchored); with no random effects it is the data `−2 log L`. `imp`: the importance-sampled `−2 log L` at the final estimates, NONMEM `IMP EONLY=1`, with its Monte-Carlo SE (AIC/BIC built from it, as from `agq` and `focei`). `agq`: adaptive Gauss–Hermite quadrature at the final estimates (deterministic; up to three random effects and a grid within the quadrature limit with IOV’s stacked κ, else falls back to `imp` with a warning). `focei`: the FOCE/Laplace objective, the behaviour before \#2973. The FOCE/Laplace value is kept as `saem_objective.foce_ofv` under `saem`, `imp` and `agq`. Not read when the chain has its own evaluator stage after SAEM (an `imp_eval_only` / `agq_eval_only` flag naming a method the chain does not run does not count). See [The reported OFV](../estimation/saem.llms.md#saem-reported-ofv). |
| `saem_ofv_samples` | `3000` | Importance samples per subject for `saem_ofv = imp` (NONMEM `ISAMPLE=3000`). Seeded by `imp_seed`; `imp_proposal_df`, `imp_low_ess_threshold` and `imp_adapt_passes` also apply to this readout (`imp_samples` does not). Must be ≥ 2. |
| `saem_ofv_nodes` | `11` | Gauss–Hermite nodes per random effect for `saem_ofv = agq`, `2`–`21`. Chosen by measured convergence (see [The reported OFV](../estimation/saem.llms.md#saem-reported-ofv)). |
| `saem_ofv_pilot_samples` | `300` | Draws per pilot pass of the `saem_ofv = imp` readout’s proposal adaptation (`imp_adapt_passes` passes, default 5); the final readout always draws `saem_ofv_samples`. 300 cuts the readout to under half the cost of full-size pilots for a 4% larger Monte-Carlo SE (see [The reported OFV](../estimation/saem.llms.md#saem-ofv-cost)); `0` runs the pilots at the full `saem_ofv_samples`. |

### f-SAEM E-step kernel

| Key | Default | Description |
|----|----|----|
| `saem_kernel` | `rw` | The E-step’s kernels: `rw`, `ferx`, `nonmem`, `imh`, or your own list such as `[population 2, hmc 1]` ([details](../estimation/saem.llms.md#saem-kernels)). `rw` is the block random walk. `imh` is the f-SAEM independent Metropolis-Hastings kernel (#1449): `saem_imh_proposals` draws per subject per iteration from a Laplace approximation to the subject’s conditional, centred on its mode, in place of the `n_mh_steps` block proposals; the componentwise sweep still runs. It is a **quality** option on data-rich models, not a speed one — measured within ±10 % of the random walk’s CPU on busulfan, and tie-or-better on the importance-sampled −2 log L only when paired with `mstep_solver = score_sa` if a θ carries no η. Analytical PK and ODE models whose η-gradient and η-Jacobian are analytic (ODE since \#2639; no IOV, `iiv_on_ruv`, mixture, FREM, SDE, `block_sigma`, M3, non-Gaussian endpoint or LTBS), and only when the population carries at least `saem_imh_min_obs_per_eta` observations per subject per η; outside either gate the fit runs `rw` with a warning. Ignored when `n_leapfrog > 0`. `ferx` is two proposals from the population, a [jump](../estimation/saem.llms.md#saem-jump) between a subject’s modes and one Hamiltonian Monte Carlo transition per subject and iteration, scaled by the curvature at the subject’s posterior mode; it needs no settings and serves every model with an analytic η-gradient (closed form, ODE, IOV, mixtures, FREM, events). `nonmem` runs NONMEM’s four SAEM kernels. Sets take precedence over `n_leapfrog`, and `n_mh_steps` counts only the random walk that takes `hmc`’s place where it cannot serve. See the [SAEM page](../estimation/saem.llms.md#saem-imh). |
| `saem_imh_proposals` | `2` | Independent-MH proposals per subject per iteration under `saem_kernel = imh`. Each costs one individual-NLL evaluation. Must be ≥ 1. |
| `saem_imh_refresh` | `5` | Iterations between rebuilds of a subject’s IMH proposal (its conditional mode and curvature, by warm-started Gauss-Newton: one η-gradient and one η-Jacobian once the mode is tracked). A stale proposal costs efficiency, never correctness. Must be ≥ 1. |
| `saem_imh_defensive` | `0.05` | Weight of the prior `N(0, Ω)` component mixed into the IMH proposal, in `[0, 0.5]`. Without it a Laplace proposal can be stuck for a whole run on a conditional much flatter than its curvature at the mode; `0` disables it. |
| `saem_imh_min_obs_per_eta` | `2.0` | Information gate for `saem_kernel = imh`: the fewest mean observations per subject per random effect at which the kernel runs. Below it the conditional is barely narrower than the prior and the kernel does not help; the fit runs `rw` and says so. `0` disables the gate. |

### The numerical θ/σ M-step

The channel that estimates a theta the closed-form mu-reference update cannot reach — a covariate effect, or a structural parameter left without IIV. See [Averaging a maximiser is not maximising the average](../estimation/saem.llms.md#saem-mstep-jensen).

#### Solver and damping

| Key | Default | Description |
|----|----|----|
| `mstep_damping` | `1.0` (off); `0.03` with `iiv_on_ruv` | Optional exploration-phase cap on the stochastic-approximation step for the numerical θ/σ M-step (the channel that moves a theta with no ETA). Below `1.0` the M-step result is blended in as `θ ← θ + γ_θ·(θ* − θ)` during exploration and averaged at the convergence-phase step `γ = (k−k1)^-α` (`saem_step_exponent`) after that. Sigma comes out of the same joint NLopt solve but takes its own step, `min(γ_k, 0.2, γ_θ)` on the variance scale, which is on whether or not you set this option (#1445). σ is therefore never given a larger step than θ, and setting this option at or below `0.2` makes the two equal throughout exploration, since σ never steps faster than θ. **Off by default since \#1415**: a cap divides the number of EM steps the exploration phase amounts to and was measured to hold every no-ETA theta near its initial estimate (a covariate exponent at 0.32 from a 0.3 start against NONMEM’s 0.92 at the old default of `0.03`). The one exception is a model with `iiv_on_ruv`, which keeps the \#1011 default of `0.03`: on that shape the undamped channel drifts (the same model without `iiv_on_ruv` does not), and the cap holds the no-ETA thetas near their start. A value you set wins either way. With the kernel `hmc` the option reaches σ only, and the fit says so if you set it: a θ without an ETA moves together with the ETAs there, in a step of its own. Must be in `(0, 1]`. Ignored (with a warning naming the reason) when every estimated theta is mu-referenced or `FIX`, when `mu_referencing = false`, and for mixture models. See the [SAEM page](../estimation/saem.llms.md). |
| `mstep_solver` | `bobyqa` | Which solver moves the numerical θ/σ M-step — the channel that estimates a theta with no ETA (#1458). `bobyqa` is the historical rule: a short derivative-free re-maximisation of the frozen-η objective at this iteration’s **single** η draw, whose maximiser is then adopted. Because a maximiser is a nonlinear function of the draw, that recursion converges to `E[θ*(η)]` rather than to the θ that maximises `E[Q(θ, η)]` — a Jensen-type bias that grows when the E-step mixes *better*. `score_sa` solves the score equation `E[∇Q] = 0` by stochastic approximation instead — one Robbins-Monro step per M-step, preconditioned by the SA-averaged expected information — which has no Jensen term and costs one gradient sweep in place of the population passes of a derivative-free solve run to its tolerance (tens to hundreds of value evaluations per M-step), so it runs every iteration rather than every third during exploration. Restricted to the plain Gaussian residual scope the expected information has a closed form on (no IOV, mixture, M3, TTE endpoint, `block_sigma`, `[covariate_nn]` θ or residual magnitude that reads a θ — a θ-free `weight = SE` magnitude is in scope since \#3064; FREM is in scope since \#1421); a model outside it keeps `bobyqa` and says so by name in the fit’s warnings. σ takes the same Newton direction as every other coordinate but on the [\#1445](https://github.com/FeRx-NLME/ferx-core/issues/1445) σ schedule and variance-scale blend, not at the shared γ (#1480 — before that fix it re-opened \#1445’s additive-σ collapse on \#1445’s own fixture). It stays opt-in: \#1449 measured it tie-or-better than `bobyqa` on the importance-sampled −2 log L of all eight SAEM benchmarks at 25–54 % less CPU, but it converges more slowly than `bobyqa` on a no-ETA θ that starts far from its optimum — on the \#619 `covmuref_power` anchor it reaches 0.746 against NONMEM’s 0.921 at the default 150/250 schedule and 0.9845 at 300/700 — see the [SAEM page](../estimation/saem.llms.md#why-score_sa-is-not-the-default). See the [SAEM page](../estimation/saem.llms.md#saem-mstep-jensen). |
| `mstep_draws` | `1` | Number of E-step draws the **`bobyqa`** M-step objective is averaged over (#1458). `K > 1` evaluates the frozen-η objective as the mean over this iteration’s η draw and the previous `K − 1` iterations’ draws, so what NLopt returns is the maximiser of an average rather than one draw’s maximiser; the Jensen bias then falls roughly as `1/K` — it shrinks, it does not go away. Costs `K` times the M-step’s objective evaluations, and pays only to the extent that consecutive draws decorrelate, which under the default sticky random-walk E-step they largely do not. Ignored under `mstep_solver = score_sa`, whose Robbins-Monro average already spans every past draw, and restricted to the same scope. |

#### Optimizer

| Key | Default | Description |
|----|----|----|
| `mstep_optimizer` | `auto` | Optimizer of the **numerical** θ/σ M-step, shared by `saem` (under `mstep_solver = bobyqa`), `imp` and `impmap`. `auto` (default) is `newton` where the model is in its scope and `bobyqa` elsewhere, decided once per fit, silently; the fit’s `mstep_optimizer` YAML line (`FitResult::mstep_optimizer_used`) says which ran (the line is absent where no numerical solve runs: under `mstep_solver = score_sa`, and for a SAEM fit whose σ is updated in closed form, a single additive or proportional σ with every free θ mu-referenced). `newton` takes Fisher-scoring steps on the exact fixed-η score and the expected information from the same adjoint recording (warns when requested outside its scope); `bobyqa` is the derivative-free solve, run to its tolerance; `lbfgs` runs NLopt L-BFGS on the score. Same objective, bounds and tolerance throughout; ignored under `mstep_solver = score_sa`. Measured on the [SAEM page](../estimation/saem.llms.md#saem-mstep-optimizer). |

### Conditional distribution

| Key | Default | Description |
|----|----|----|
| `conddist` | `false` | Run a post-fit conditional-distribution pass estimating each subject’s `p(η_i \| y_i)` by MCMC. Reports per-subject conditional mean/SD and distribution-based η-shrinkage (the shrinkage-unbiased basis for η diagnostics). See the [SAEM page](../estimation/saem.llms.md#conditional-distribution-conditional-mode-vs.-distribution). |
| `conddist_nsamp` | `200` | Retained MCMC draws per subject in the conditional-distribution pass. Larger tightens the mean/SD estimates at linear cost. Production diagnostics want values in the thousands. Only used when `conddist = true`. |
| `conddist_burnin` | `20` | Burn-in draws discarded before accumulation, to forget the EBE-mode warm start. Only used when `conddist = true`. |
| `conddist_keep_samples` | `false` | Retain the raw per-subject draws (written to `{model}-conddist-samples.csv`), not just the mean/SD. Only used when `conddist = true`. |

## VI-Specific Options

Only used when `method = vi`. See the [VI page](../estimation/vi.llms.md).

| Key | Default | Description |
|----|----|----|
| `vi_iters` | `25000` | Adam **ceiling**, not a fixed budget — the run stops early once the objective and the estimates have both settled. `vi$n_iterations` reports what actually ran and `vi$converged` whether it settled; inspect `vi$elbo_trace` when it did not (or `vi$objective_trace`, the penalized objective convergence is actually judged on, when covariate-NN regularization is active). See [Why there is no convergence tolerance](../estimation/vi.llms.md#why-there-is-no-convergence-tolerance). |
| `vi_mc_samples` | `32` | Monte-Carlo draws per subject per iteration. This sets the noise floor the settling test measures against, so it decides when the run stops as well as how noisy each step is; too few draws can settle early at the wrong answer. Cost is sublinear — a lower noise floor also settles sooner, so 4× the draws cost ~2.3× the wall time. See [Why there is no convergence tolerance](../estimation/vi.llms.md#why-there-is-no-convergence-tolerance) for the measured σ / OFV gap at 8 draws. |
| `vi_lr` | `0.02` | Adam learning rate. Lower it if the trace oscillates, or if σ settles above a FOCEI/AGQ fit of the same data. |
| `vi_grad_clip` | `1e4` | Global-L2 gradient clip applied to every Adam step; `0` disables it. See [Gradient clipping, and the freeze it prevents](../estimation/vi.llms.md#grad-clip). |
| `vi_family` | `full_rank` | `full_rank` fits a full posterior covariance per subject; `mean_field` fits a diagonal one — `O(d)` rather than `O(d²)`. See [Choosing a family](../estimation/vi.llms.md#choosing-a-family). |
| `vi_omega_update` | `closed_form` | `closed_form` sets Ω to its exact ELBO maximizer each iteration, keeping it out of the stochastic optimization; `adam` learns it with everything else. See [Ω structure](../estimation/vi.llms.md#ω-structure). |
| `vi_sigma_update` | `closed_form` | As `vi_omega_update`, for the residual error σ. See [How σ is updated](../estimation/vi.llms.md#how-σ-is-updated). |
| `vi_avg_last` | final 25% | Polyak averaging window, in iterations — the reported estimate is the mean over the final window rather than the last iterate. See [Why the estimate is averaged](../estimation/vi.llms.md#why-the-estimate-is-averaged). |
| `vi_eta_grad` | `auto` | `auto` uses the analytic `Dual2` η-gradient where available and central finite differences where not; `analytic` and `fd` pin one route. |
| `vi_kl` | `analytic` | How the `KL(q ‖ N(0, Ω))` half is evaluated — `analytic` in closed form (only the data term is sampled) or `mc`. `vi$kl` reports the route actually taken. See [The KL half](../estimation/vi.llms.md#the-kl-half-vi_kl). |
| `vi_final_ofv` | `none` | `none` leaves `ofv` as `NaN`, because the ELBO is a lower bound and is not comparable with a FOCEI OFV; `laplace` computes a comparable one. See [The ELBO is not an OFV](../estimation/vi.llms.md#the-elbo-is-not-an-ofv). |
| `vi_seed` | `20240704` | Seed for the common random numbers. See [Reproducibility](../estimation/vi.llms.md#reproducibility). |

## SIR (Sampling Importance Resampling)

SIR provides non-parametric parameter uncertainty estimates as an optional post-estimation step. Requires `covariance = true`.

| Key | Default | Description |
|----|----|----|
| `sir` | `false` | Enable SIR uncertainty estimation |
| `sir_samples` | `1000` | Number of proposal samples (M) |
| `sir_resamples` | `250` | Number of resampled vectors (m) |
| `sir_seed` | `12345` | RNG seed for reproducibility |
| `sir_keep_samples` | `false` | Retain resampled parameter vectors for `simulate_with_uncertainty()` |
| `sir_keep_diagnostics` | `true` | Retain the per-draw SIR record (draws, ΔOFV, weights, outcomes, resampling order) on `FitResult.sir_diagnostics`. See [SIR](../estimation/sir.llms.md#per-draw-diagnostics) |
| `sir_df` | `5.0` | Degrees of freedom for the Student-t proposal (`>= 1`); higher values approach a normal proposal, and `normal` / `mvn` selects the multivariate-normal proposal itself (ν = ∞) |
| `sir_scale` | `packed` | Scale the SIR target is flat on: `packed` (log-sd for variances) or `natural` (variances; the PsN convention). See [SIR](../estimation/sir.llms.md#choosing-the-target-scale) |

### When the covariance step fails

The standard SIR path draws from the inverted covariance Hessian, so it needs a successful covariance step. When that step fails because the Hessian is not positive definite, `sir = true` **automatically falls back** to the same `|eigenvalue|`-rectified proposal that `covariance_fallback = sir` uses, and the fit reports SIR-based 95% CIs (`covariance_status: sir_fallback`) instead of Hessian SEs. Setting `covariance_fallback = sir` explicitly is therefore only needed when you want the fallback *without* asking for SIR on a successful covariance step.

SIR is skipped entirely — with a warning saying so — when the covariance step produces neither a covariance matrix nor a fallback proposal. That happens when the step was never run (`covariance = false`, or a Bayesian fit, which reports posterior credible intervals instead), and when it ran but failed for a reason other than a non-PD Hessian: a divergent eigendecomposition (NaN/Inf entries), a flat or non-finite FD stencil, a non-finite objective at the estimates, or a singular score cross-product under `covariance_method = s`/`rsr`. The warning names the covariance-step message that carries the actual cause. A cancelled fit skips SIR without an additional warning.

See [SIR documentation](../estimation/sir.llms.md) for details.

## Importance Sampling (IMP)

By **default** `imp` is a Monte-Carlo EM **estimator** (NONMEM `METHOD=IMP`): it maximises the importance-sampled marginal likelihood, updating θ/Ω/σ each iteration. Set `imp_eval_only = true` (NONMEM `EONLY=1`) to instead *evaluate* the marginal `−2 log L` at the fixed input parameters — a lower-bias `−2 log L` than the FOCE/Laplace OFV when subject posteriors of η are non-Gaussian (e.g. sparsely-sampled PK).

> **Behaviour change:** `imp` previously only *evaluated* `−2 log L`. It now estimates by default. Add `imp_eval_only = true` to recover the old behaviour.

    [fit_options]
      method        = imp            # estimate (NONMEM METHOD=IMP)
      imp_iterations = 200
      imp_samples    = 1000
      imp_averaging  = 50
      imp_proposal_df = 5             # or `normal` for a multivariate-normal proposal
      imp_seed       = 12345

    [fit_options]
      method        = [focei, imp]   # evaluate FOCEI's fit (NONMEM EONLY=1)
      imp_eval_only  = true

> Plain `imp` runs from a cold start on rich data since \#1365. If the low-ESS count stays high, warm-start with `[focei, imp]` or switch to [`impmap`](#impmap-importance_sampling_map), which re-centres on the mode every iteration. See the [IMP documentation](../estimation/importance-sampling.llms.md#rich-data-and-cold-starts).

### IMP keys

#### Run and sampling keys

| Key | Default | Description |
|----|----|----|
| `imp_eval_only` | `false` | `true` ⇒ evaluate `−2 log L` at fixed parameters (NONMEM `EONLY=1`); must be the terminal chain stage. `false` ⇒ estimate (NONMEM `METHOD=IMP`). |
| `imp_adapt_samples` | `0` | Draws per pilot pass of an evaluation’s proposal adaptation (`imp_adapt_passes`). `0` runs every pilot at `imp_samples`, as NONMEM’s `EONLY=1` iterations do; a smaller value (at least 2) fits the proposal from fewer draws and keeps the final readout at `imp_samples`. Not read by the estimating `imp` iterations. |
| `imp_iterations` | `200` | MCEM iterations (estimator only). |
| `imp_averaging` | `50` | Terminal iterations averaged into the reported estimate (estimator only). |
| `imp_samples` | `1000` | Importance samples K per subject. 2000–5000 recommended for publication-quality MC SE. |

#### Proposal, adaptation and M-step keys

| Key | Default | Description |
|----|----|----|
| `imp_proposal_df` | `5.0` | Student-t proposal degrees of freedom (≥ 1), or `normal`/`mvn` for a multivariate-normal proposal. Lower = heavier tails. |
| `imp_auto` | `true` | Adaptive sample count (NONMEM `AUTO`). When `true`, `imp_samples` is the *starting* count and the floor, and K follows a **per-subject** objective MC SE target of 0.05, up to 10000. Recommended for high-dimensional / FREM models. Set `false` to pin K. Estimating path only: an `imp_eval_only` evaluation draws a fixed `imp_samples` and warns if this option is set. See [Adaptive sample count](../estimation/importance-sampling.llms.md#adaptive-sample-count). |
| `imp_max_time` | none | Wall-clock limit on the IMP iterations, in seconds. The fit stops with its current estimate and `converged: false`. See [Wall-clock limit](../estimation/importance-sampling.llms.md#wall-clock-limit). |
| `imp_seed` | `12345` (estimator); `42` (evaluation) | RNG seed. Unset, the `imp` MCEM iterations use `12345` and an `imp_eval_only` evaluation or a reported marginal uses `42`. Same seed → identical result; per-subject streams are hashed from the seed and the stream’s coordinates (subject, and the MCEM iteration for the estimator), so different seeds share no stream (#3021). |
| `imp_sobol` | `false` | Estimator only: Sobol quasi-random IS draws for the MCEM E-step, the `imp` counterpart of `impmap_sobol` (#1965). `imp_eval_only` stays pseudo-random. The same limits apply as for `impmap_sobol`, checked when the fit starts: a Student-t proposal (`imp_proposal_df`) of at most 1000 degrees of freedom (use `normal` beyond that), and at most 1000 quasi-random coordinates per draw (the ETAs, plus one each for a t proposal and the defensive mixture). |
| `imp_low_ess_threshold` | `0.1` | Subjects with normalized ESS below this fraction get flagged in the result. Set `0` to silence. |
| `imp_adapt_passes` | `5` | Pilot passes that adapt each subject’s proposal before a marginal `−2 log L` is reported, under `imp_eval_only` and after an estimating `imp` or `impmap` stage (NONMEM `EONLY=1 NITER=5`). The MCEM iterations are not affected. Each pass costs one more `imp_samples` draws per subject. `0` keeps the single Laplace proposal, which reads high on sparse subjects. While above `0`, a marginal’s proposal keeps at least `0.1` of the prior. See [Adaptive evaluation](../estimation/importance-sampling.llms.md#adaptive-evaluation). |
| `imp_defensive_alpha` | `0.0` | Defensive-mixture weight (issue \#528), **opt-in**. Each subject draws this fraction of its samples from the prior `N(0, Ω)` rather than the mode-centred proposal, and every sample is scored under the mixture density. This bounds the importance weights so a weakly-identified subject — e.g. an analytical `[initial_conditions]` baseline whose `V` cancels in the amplitude — can’t hijack the weighted M-step and walk θ to the bounds. Must be in `[0, 1)`; the default `0` is the legacy single-proposal sampler for the MCEM iterations (a reported marginal keeps at least `0.1` while `imp_adapt_passes` is above `0`), set a small positive value (e.g. `0.1`) to enable the rescue. A value below `0.1`, including `0`, is raised to `0.1` for a reported marginal unless `imp_adapt_passes = 0` is also set, so a plain single proposal needs both. Applies to `imp` and `impmap` (including the FREM Rao-Blackwell path); for an `impmap` stage you may also write `impmap_defensive_alpha`. It combines with Sobol QMC (`impmap_sobol` / `imp_sobol`), which then stratifies the broad fraction (#1965). It raises the per-subject ESS floor (so `imp_low_ess_threshold` flags fewer subjects). See [Importance Sampling → Defensive mixture](../estimation/importance-sampling.llms.md#defensive-mixture). |
| `mstep_optimizer` | `auto` | `auto`, `bobyqa`, `lbfgs` or `newton`: weighted θ/σ M-step optimizer (`auto` is `newton` in its scope, `bobyqa` elsewhere); see the [SAEM table](#saem-specific-options) and the [SAEM page](../estimation/saem.llms.md#saem-mstep-optimizer). |

See [Importance Sampling documentation](../estimation/importance-sampling.llms.md) for the algorithm, the NONMEM mapping, IOV caveats, and tuning guidance.

## IMPMAP (`importance_sampling_map`)

Like the estimating `imp`, `impmap` is a Monte-Carlo EM **estimator** — equivalent to NONMEM `METHOD=IMPMAP`. The difference is the proposal: `impmap` re-centers at the freshly-computed conditional mode (MAP) **every** iteration (robust on rich data), whereas `imp` re-centers from the previous iteration’s sample moments (cheaper; see the note above on sharp posteriors). Both update θ/Ω/σ from the importance-weighted posterior moments. It runs standalone or as a chain stage:

    [fit_options]
      method             = importance_sampling_map   # alias: impmap
      impmap_iterations  = 200
      impmap_samples     = 300
      impmap_proposal_df = 4          # Student-t (default); `normal` for MVN
      impmap_seed        = 12345

### IMPMAP keys

| Key | Default | Description |
|----|----|----|
| `impmap_iterations` | `200` | Number of MCEM iterations (parameter updates). |
| `impmap_samples` | `300` | Importance samples K per subject per iteration. Larger K reduces Monte-Carlo noise at linear cost. |
| `impmap_proposal_df` | `4` | Proposal degrees of freedom. A finite value ≥ 1 gives a heavier-tailed Student-t (default `4`); `normal` (or `mvn`) gives a multivariate-normal proposal (NONMEM’s default). The Gaussian’s lighter tails under-cover the posterior of weakly-identified parameters and bias the M-step moments, so ferx defaults to a Student-t. |
| `impmap_auto` | `true` | Adaptive sample count (NONMEM `AUTO`). When `true`, `impmap_samples` is the *starting* count and the floor. The rule is [the same as `imp_auto`](../estimation/importance-sampling.llms.md#adaptive-sample-count). Strongly recommended for FREM / high-dimensional models — a fixed count leaves a sample-count-dependent bias in the typical-value and Ω estimates. |
| `impmap_max_time` | none | Wall-clock limit on the IMPMAP iterations, in seconds, as [`imp_max_time`](../estimation/importance-sampling.llms.md#wall-clock-limit). |
| `impmap_averaging` | `50` | Final iterations whose parameters are averaged into the reported estimate (Monte-Carlo variance reduction). |
| `impmap_seed` | `12345` | RNG seed. Same seed → identical estimates. |
| `impmap_low_ess_threshold` | `0.1` | Subjects with normalized ESS below this fraction are flagged as poorly sampled. |
| `impmap_trace` | `false` | When `true`, collect per-iteration parameter values into `FitResult.impmap_trace` — analogous to NONMEM `.ext` output for traceplots. |
| `impmap_mceta` | `0` | Number of additional random starting points for per-subject MAP optimization (analogous to NONMEM `MCETA`). Each start draws η from N(0, Ω). The start with the lowest individual NLL wins. `0` = single warm-start (default). `3` is a good choice for high-dimensional models (e.g. FREM with ≥ 5 ETAs). |
| `impmap_sobol` | `false` | Build each IS draw from an Owen-scrambled Sobol quasi-random point instead of pseudo-random numbers — the normals, the Student-t scale and the defensive-mixture component alike, so it applies to every proposal form (#1965). Pays off on models with few ETAs: in the \#1965 benchmark it cut the spread across seeds 2–44× at K = 100 on the normal proposal, and 1.2–60× at K = 100–300 on the default t₄ proposal. Under Sobol, a Student-t proposal is limited to 1000 degrees of freedom (use `normal` beyond that) and a draw to 1000 quasi-random coordinates (the ETAs, plus one each for a t proposal and the defensive mixture). See [IMPMAP → Quasi-random draws](../estimation/impmap.llms.md#quasi-random-draws-impmap_sobol). |

### IMPMAP proposal scaling and FREM keys

| Key | Default | Description |
|----|----|----|
| `iscale_min` | `0.1` | Minimum proposal scaling factor for adaptive IS (NONMEM `ISCALE_MIN`). The IS proposal covariance is multiplied by `s²` where `s` is chosen from `[iscale_min, iscale_max]` to maximise per-subject ESS. Set both to `1.0` to disable. Read by the estimating `imp` and `impmap` iterations only. A reported marginal draws at scale 1, and an `imp_eval_only` stage warns if this option is set, unless an `impmap` stage in the chain reads it; use `imp_adapt_passes` to adapt an evaluation’s proposal. |
| `iscale_max` | `10.0` | Maximum proposal scaling factor (NONMEM `ISCALE_MAX`). Same scope as `iscale_min`. |
| `frem_rao_blackwell` | `true` | FREM only: Rao-Blackwellise the covariate ETAs (integrate them analytically, importance-sample only the PK ETAs). Strongly recommended — brute-force sampling of the near-singular covariate dimensions has very poor ESS. Set `false` only to diagnose the RB path against the full-dimensional sampler. |
| `mstep_optimizer` | `auto` | `auto`, `bobyqa`, `lbfgs` or `newton`: weighted θ/σ M-step optimizer (`auto` is `newton` in its scope, `bobyqa` elsewhere); see the [SAEM table](#saem-specific-options) and the [SAEM page](../estimation/saem.llms.md#saem-mstep-optimizer). |

`impmap` reuses `inner_maxiter` / `inner_tol` for the per-iteration MAP step. Inter-occasion variability (`[iov]` / `kappa`) and SDE (`[diffusion]`) models are not yet supported and are refused up front. See the [IMPMAP documentation](../estimation/impmap.llms.md) for the algorithm and the NONMEM comparison.

## Optimizer Choices

| Optimizer | Description | Recommended For |
|----|----|----|
| `auto` | Picks `nlopt_lbfgs` (analytic gradient available) or `bobyqa` (FD only) per model | **Default**; the recommended choice for most fits |
| `bobyqa` | NLopt BOBYQA — derivative-free quadratic interpolation | Robust on noisy / non-smooth FOCE surfaces (ODE/PD, sparse data, Hill-ridge models); what `auto` selects there |
| `slsqp` | Sequential Least Squares Programming (NLopt) | Smooth, well-conditioned analytical PK models where you want gradient-based convergence; pair with `reconverge_gradient_interval` if it stalls |
| `nlopt_lbfgs` | NLopt L-BFGS | Analytic-gradient FOCE/FOCEI models (fastest-to-optimum in \#490 benchmarking); large parameter spaces; what `auto` selects there |
| `lbfgs` | **Deprecated alias** → `nlopt_lbfgs` | — (was the built-in L-BFGS; see [\#483](https://github.com/FeRx-NLME/ferx-core/issues/483)) |
| `bfgs` | **Deprecated alias** → `nlopt_lbfgs` | — (was the built-in BFGS) |
| `mma` | Method of Moving Asymptotes (NLopt) | Constrained problems |
| `trust_region` | Newton trust-region with Steihaug CG subproblem (argmin) | Well-conditioned problems where second-order curvature helps convergence |

Notes: - `auto` (the default) chooses between `nlopt_lbfgs` and `bobyqa` from the model: when the exact analytic FOCE/FOCEI gradient is available (the model is in the adjoint’s scope and `gradient` is not forced to `fd`) it uses the gradient-based `nlopt_lbfgs`; otherwise — a model outside the analytic scope, or `gradient = fd`, where the outer loop runs on finite differences — it falls back to the derivative-free `bobyqa`. Models with more than 64 free parameters, and models with a residual `correlation` line together with `kappa` (#2122), take `nlopt_lbfgs` regardless, and mixture models follow the same rule (see [the `auto` default](../estimation/optimizers.llms.md#the-auto-default)). Benchmarking across ~10 real FOCEI datasets (#490) found `nlopt_lbfgs` fastest-to-optimum on every analytic-gradient problem and `bobyqa` both fastest and most reliable on the FD-only problems. The fit output records the resolved optimizer as `auto (<resolved>)`. Set `optimizer` explicitly to override the choice. - Because of that, setting `gradient = fd` and leaving `optimizer` at `auto` moves **two** factors, not one — on the model behind \#1381 the optimizer swap was 4.6 of the 4.98 OFV difference and the gradient only 0.38. ferx emits `W_AUTO_OPTIMIZER_FOLLOWS_GRADIENT` when that happens; pin `optimizer = bobyqa` in both arms to measure the gradient alone. See [`gradient = fd` moves the optimizer too](../estimation/optimizers.llms.md#gradient-fd-moves-the-optimizer). - `bobyqa` does not use gradients, so it is robust to small discontinuities in the FOCE surface caused by EBE re-estimation, but it converges more slowly than gradient-based methods on smooth problems. - `trust_region` uses the analytic outer gradient (same `subject_nll_pop_grad` as the outer FOCE optimizer) and a BHHH approximate Hessian (`H ≈ 4 Σ gᵢgᵢᵀ`). The BHHH matrix is always positive semi-definite, so the Steihaug subproblem is well-conditioned even near constraints. The Steihaug CG budget defaults to `ceil(sqrt(n_params))` — typically 5 for standard NLME models, which is far cheaper than the previous FD-Hessian path (O(n²) OFV evaluations per Hessian).

## Parameter Scaling and EBE Convergence

| Key | Default | Description |
|----|----|----|
| `parameter_scaling` | `auto`, `none`, `abs`, `rescale2` | `auto` |
| `scale_params` | `false` | Legacy boolean alias for `parameter_scaling = abs`. Divide each packed (log/Cholesky) coordinate by its initial magnitude before passing it to the optimizer. **Off by default since issue \#99:** on the log/Cholesky coordinates it scales (an identity-packed θ switches it off on the NLopt optimizers), dividing by `\|log value\|` is counterproductive — e.g. `ln(V)=ln(20)≈3` gets scale 3, turning the optimizer’s unit step into a ≈20× multiplicative jump in V, which overshoots and (via the uniform SLSQP gradient cap) starves the step in other dimensions such as OMEGA, halting short of the minimum. Prefer `parameter_scaling = rescale2` for gradient-based optimizers. The OFV value is unchanged at any fixed point, but the optimizer *trajectory* and stop point are not. |
| `max_unconverged_frac` | `0.1` | Fraction of subjects (with at least `min_obs_for_convergence_check` scored rows) allowed to have unconverged EBEs before the outer optimizer rejects the step. An EBE is unconverged when it is not stationary, including one the Nelder–Mead fallback returned — see [When an inner solve counts as converged](../estimation/foce.llms.md#inner-loop-convergence) (#1527). Set to `1.0` to disable the guard, at the risk of wrong estimates. A rejected step is scored by a rejection penalty rather than by the likelihood, so if the guard rejects *every* step the fit has minimised nothing: that run reports `converged: false` with a `W_NO_FEASIBLE_EVAL` warning naming the remedy — see [When no evaluation is feasible](../estimation/foce.llms.md#no-feasible-evaluation). A rejected *starting* point is never a candidate for the reported estimates, so a run that ends above it is not converged either (`W_ABOVE_START`, [When the fit ends above its start](../estimation/foce.llms.md#above-start)). |
| `min_obs_for_convergence_check` | `2` | Subjects with fewer than this many rows are excluded from the `max_unconverged_frac` check (they still run normally). Rows: Gaussian observations plus time-to-event, binary and Markov records (#2111). In a fit with a `profile`d θ level block, such a subject whose inner solve stopped short (an uncertified Nelder–Mead fallback included) is also left out of the finite-difference level-gradient warnings, though it still takes that gradient (#2408). |
| `ebe_warm_start` | `false` | When an inner per-subject EBE solve fails its BFGS step and falls back to Nelder–Mead, warm-start the simplex from the BFGS partial η̂ rather than cold-starting from the prior mode η=0. A weakly-identified η (e.g. an unidentifiable peripheral volume) drives BFGS far out onto the steep prior slope, and NM slides down it to the mode in far fewer iterations than refining from 0 in the flat basin — substantially fewer prediction walks on fallback-heavy fits (≈1.7× on a 2-cpt unidentifiable-V2 benchmark). **Opt-in:** warm-starting moves the fallback subjects’ EBEs, which perturbs the outer optimiser’s trajectory — harmless for derivative-free BOBYQA, but it can derail a gradient-based outer optimiser (e.g. `mma`) into a worse basin on some models. Enable only after validating OFV/estimates on your model + `optimizer`; leave `false` for the historical cold-restart behaviour. |

### Stagnation guard

| Key | Default | Description |
|----|----|----|
| `stagnation_guard` | `true` | Stop the NLopt-based outer optimizers early once the OFV stops improving; see below. Set to `false` to let the optimizer run to its natural termination criterion — useful when debugging or for problems with very slow but real OFV improvements below the threshold. |

The guard short-circuits the NLopt-based outer optimizers once recent evals show no OFV improvement above 1e-3 over a window of evals: `max(3·(n+1), 50)` in general, shortened to `max(n+1, 10)` for a FOCE/FOCEI gradient-based optimizer (L-BFGS, SLSQP, MMA; not Laplace/AGQ, which have reachable `outer_xtol`/`outer_ftol` stops) once the fit has improved on its first evaluation (#1530). `n` counts the parameters the optimizer can move: a `FIX` parameter, or an Ω entry that is a structural zero beside a `block_omega`, is not a search direction and does not lengthen the window (#2597). A gradient fit can otherwise spin on a flat objective whose outer gradient does not vanish. This lets SLSQP / L-BFGS terminate quickly on numerically-flat plateaus (e.g. γ-bearing FOCEI problems) instead of grinding through the remaining `outer_maxiter` budget at full inner-loop cost.

A window flat to 1e-3 is not always a plateau, so two checks keep the guard off a fit that is still going somewhere:

- **Growing steps.** The short window does not apply while each of the last two steps is at least 1.5× the one before — a fit creeping off a saddle, where the OFV is flat but the steps are expanding (#1530).
- **Predicted remaining gain.** Before it stops, the guard computes the BHHH Newton decrement at the best point: the OFV a Newton step is predicted to gain there, from the per-subject gradients, with any parameter prior or covariate-NN penalty included. While that exceeds 0.1 OFV units the window is re-armed instead (#1934). A slow creep down a long valley gains less than 1e-3 per window and still has a lot left: one SLSQP fit was stopped 228 OFV units short of its optimum, and reported converged, before this check. The veto is not repeatable at a point that does not move: if a re-armed window ends with the best point unchanged, the guard stops anyway and adds a warning with the predicted gain that was not realised. It runs on FOCE/FOCEI models in the analytic-gradient scope, without a mixture; Laplace/AGQ, mixture and `gradient = fd` fits stop on the OFV window alone. ODE models are included (#2001). One that `auto` solves exactly by matrix exponential gets the closed form’s decrement directly. One that is integrated — or a closed-form model whose absorption ODE twin integrates some subjects — has an analytic gradient that carries the integrator’s error, and at the default `ode_reltol` that error alone can read as more than the threshold at an optimum (1.85 on `two_cpt_iv_ode`, whose exact value there is 0.008). So for those the guard re-solves the EBEs and the per-subject gradients at the best point at a tight tolerance first: `ode_reltol` capped at 1e-9, `ode_abstol` moved by the same factor, and a larger step budget. The threshold is the closed form’s 0.1. This costs one extra inner solve and gradient pass each time a window expires, and only on integrated models.

## Options That Don’t Apply to the Selected Method

If you set an option that the chosen estimation method doesn’t consume (e.g. `n_convergence` with `method = focei`, or `optimizer` with `method = saem`), `fit()` emits a warning listing the option, the selected method, and the keys that *are* available for that method. The option is ignored — the fit still proceeds.

For a chained fit (`method = [saem, focei]`), an option is kept if it applies to *any* stage in the chain, so SAEM and FOCEI keys can be mixed without warnings.

## Multi-Start Optimization

| Key | Default | Description |
|----|----|----|
| `n_starts` | `1` | Number of independent optimization runs. `1` disables multi-start (no behaviour change). When `> 1`, all starts run in parallel via rayon; the converged run with the lowest OFV is returned. Selection reads `converged`, not the [fit status](../output.llms.md#fit-status): a start that is `CONVERGED WITH ISSUES` still ranks as converged. Start 0 always uses the exact initial values from the model file, or the NCA values under [`inits_from_nca`](#nca-based-starting-values); the other starts are perturbed around the same values. |
| `start_sigma` | `0.3` | Log-space perturbation applied to initial theta values for starts 1..n. Log-packed thetas are multiplied by `exp(N(0, start_sigma))`; thetas with negative lower bounds are shifted additively. A `FIX` theta keeps the value from the model file in every start. |
| `multi_start_seed` | `42` | RNG seed for the multi-start theta perturbations. Independent of `seed` (SAEM) so that changing the SAEM seed does not silently alter which perturbed starting points are used in FOCE multi-start runs. |

Multi-start is most useful for models prone to local minima: nonlinear elimination (Michaelis-Menten), full-block omega, or many covariate parameters. It is not free in wall time. The starts share the fit’s thread pool with the per-subject loops, which a single fit already spreads over every worker, so the wall time grows with the number of starts. Measured 2026-12-15 on an Apple M5 Pro, whole `ferx` run, median of 5, covariance step off:

| Model | Threads | `n_starts = 1` | `n_starts = 8` | Ratio |
|----|----|----|----|----|
| `examples/warfarin.ferx` (closed form, 10 subjects) | 8 | 0.02 s | 0.04 s | 2× |
| `examples/mm_multistart.ferx` (`[odes]`, 40 subjects, `--simulate`) | 8 | 0.20 s | 0.98 s | 4.9× |
| `examples/warfarin.ferx` | 1 | 0.03 s | 0.18 s | 6× |
| `examples/mm_multistart.ferx` | 1 | 1.04 s | 7.05 s | 6.8× |

Eight starts cost less than eight fits only to the extent that a single fit leaves workers idle: a small population on many threads gains the most.

### What the starts did

Every multi-start fit reports how its starts compare, whichever start wins. The [`multi_start`](../warnings.llms.md#codes-run) info line reads, for `examples/mm_multistart.ferx` as shipped:

    Multi-start: 8 starts, 8 converged; best OFV -221.8770 (start 2); all 8 converged starts within 1.0 of best (range 0.0000)

and for the same model with `start_sigma = 1.5`:

    Multi-start: 8 starts, 8 converged; best OFV -221.8770 (start 2); 6 of 8 converged starts within 1.0 of best; 2 converged above it: start 4 (+4.99), start 5 (+5.80)

The first says the optimum is stable: start 2 is lower than start 0 by 1e-7 OFV, no better optimum. The second says two starts stopped elsewhere and reported `converged`. The returned estimates are the same in both.

| Part of the line | Meaning |
|----|----|
| `8 starts, 5 converged, 2 not converged, 1 failed` | Each start is counted once. A failed start returned no result; its error is in the `k of n starts failed` line and in the table below. |
| `best OFV … (start k)` | The returned start. `(start k, not converged)` when no start converged. Under [`nn_l2` / `nn_smooth`](#covariate-nn-regularization-nn_l2-nn_smooth) it reads `best penalized objective`, because that is the value the starts are ranked on. |
| `6 of 8 converged starts within 1.0 of best` | The converged starts are compared with the returned one. `range` is the largest distance among them. When no start converged, every start with an OFV is compared instead. |
| `2 converged above it: start 4 (+4.99), …` | The converged starts more than 1.0 above the returned one, with their distance. The first three are named. |
| `1 not converged at a lower OFV: start 3 (-3.21)` | A converged start is always preferred, so a start that did not converge can have stopped lower than the returned one. |
| `2 without a usable OFV` | Starts whose OFV is `NaN` or a divergence sentinel. They are left out of the count and the range. |
| `no OFV to compare (start 0 returned)` | The returned start has no OFV, as for `method = vi` under `vi_final_ofv = none`. Under a penalty it reads `no penalized objective to compare` when the returned start has no finite penalized objective; the starts are then not compared on their OFV, which did not rank them. |

The cutoff is fixed at 1.0 OFV. It is not tied to a convergence tolerance: in 30 multi-start fits of the example models (macOS arm64), starts that stopped on the same optimum or the same ridge were at most 2.3e-6 apart in OFV under the gradient optimizers and at most 0.33 under `bobyqa`, and the nearest other stop was about 5 away ([\#2867](https://github.com/FeRx-NLME/ferx-core/issues/2867)). For any other cutoff, read the table.

The line compares objective values, not estimates. On a flat objective, starts within 1.0 OFV of each other can still differ in θ: the `bobyqa` start 0.33 above the best had `TVVMAX` 5.76 and `TVKM` 17.0 against 7.47 and 22.2, further along the same Vmax/Km ridge. The `theta` column of the table shows whether the estimates agree.

A converged start far above the best is reported at `Info` severity and does not change the [fit status](../output.llms.md#fit-status). It describes the objective surface and the width of the perturbation, not the returned fit. It occurred in 12 of those 30 fits (macOS arm64), none of them at `start_sigma` ≤ 0.5 on a model without a covariate network.

The per-start table is `FitResult.starts`, one row per start in start order (empty when `n_starts = 1`):

| Field | Meaning |
|----|----|
| `start` | Start index. `0` is the model file’s initial values. |
| `ofv` | The start’s reported OFV. Absent for a failed start and for a non-finite OFV. |
| `penalized` | `true` when the start was ranked on a penalized objective and not on `ofv`: a start that ran under an active `nn_l2` / `nn_smooth` penalty. |
| `objective` | The penalized objective a `penalized` start was ranked on. Absent when the start is not `penalized`, and when that value is not finite. |
| `converged` | The start’s own `converged`. |
| `status`, `status_reasons` | The start’s own [fit status](../output.llms.md#fit-status), as its token (`converged`, `converged_with_issues`, `not_converged`) and the labels of its reasons. It is what the fit’s status would be had this start been returned, before the fit-level multi-start notes are added. Absent for a failed start. |
| `n_iterations`, `wall_time_secs` | Of this start alone. The starts run in parallel, so the times do not add up to the fit’s. |
| `theta` | The start’s final θ, so two optima can be told apart without a refit. A non-finite value is written as `null`. |
| `selected` | `true` on the returned start. |
| `error`, `error_code` | A failed start’s message, and its [error code](../warnings.llms.md#fit-error-codes) when it has one. |

The same rows are written to the fit YAML’s [`multi_start:` block](../output.llms.md#multi-start-block), the fit JSON and the `.fitrx` bundle. Only these rows are kept; the other starts’ full results are dropped.

## Global Search

Setting `global_search = true` runs a gradient-free pre-search (NLopt CRS2-LM) before the local optimizer. This helps escape local minima on challenging datasets.

The number of global evaluations is auto-scaled based on the number of parameters and observations, or can be set explicitly with `global_maxeval`.

## Covariate-NN regularization (`nn_l2`, `nn_smooth`)

Two optional penalties regularize the small MLP behind a [`[covariate_nn]`](../model-file/covariate-nn.llms.md) (DCM) block. Both are **NN-only**, take a non-negative strength, and **default to `0.0` (off)** — a strict no-op that leaves non-NN and unregularized-NN fits byte-identical. They are added to the population objective the optimizer minimizes, each with a matching analytic gradient term (and the penalty’s curvature where the optimizer builds a Hessian), and apply across the **FOCE-family** methods: `foce` / `focei` / `laplace` under every outer optimizer (`bobyqa`, `slsqp`, `nlopt_lbfgs`, `mma`, `trust_region`, and the built-in BFGS) and `gn` / `gn_hybrid` — and under **`vi`**, which folds the same penalty gradient into its Adam step (on the same scale, so a given `nn_l2` means the same thing under `vi` as under `focei`). `saem`, `imp`, `impmap` and `bayes` do not apply them: setting either key with one of those as the final stage warns and fits unregularized. For a `vi` DCM the penalty does double duty — it breaks the network’s permutation/scale weight symmetry, which lets the fit settle and early-stop instead of running the full `vi_iters` ceiling.

| Key | Range | Default | Description |
|----|----|----|----|
| `nn_l2` | float ≥ 0 | `0.0` | L2 (weight-decay) strength. Adds `nn_l2 · Σ wᵢ²` over the network’s **weight** matrices only (bias terms are left free). Shrinks all weights toward 0, damping spurious covariate-driven variation whose magnitude otherwise grows with network capacity. |
| `nn_smooth` | float ≥ 0 | `0.0` | Smoothness (curvature) strength. Penalizes the finite-difference 2nd derivative `C = f(x+h) − 2·f(x) + f(x−h)` of each output along every input’s marginal partial-dependence curve, i.e. `nn_smooth · Σ C²`. The curve is swept in the **network’s input space** (`(x − center) / scale`, the values the MLP actually sees) in steps of a quarter of the input’s observed sd, other inputs held at their median; wide-range inputs get a coarser step over the full range rather than a truncated one. Punishes high-frequency *wiggles* in the learned covariate→modulator curves while leaving monotone slopes free — it targets curvature, not slope. The grid mirrors the partial-dependence curves used in downstream diagnostics, so it smooths exactly what those plots show. |

Motivation: on a null covariate structure (no true effect) an unregularized DCM invents spurious covariate-driven variation that scales with net capacity, with sharp wiggles at higher capacity. `nn_l2` shrinks all weights; `nn_smooth` targets the wiggles directly. The two are independently toggleable.

**Reported OFV is unpenalized.** The optimizer minimizes the penalized objective, but `fit$ofv` — and therefore AIC/BIC — report the **unpenalized −2·log-likelihood**, so a regularized DCM’s information criteria stay directly comparable to an analytic-covariate model’s. The `optimizer_trace` `ofv` column, the checkpoint and the verbose `Eval`/`Iter` lines carry that same unpenalized value. What *is* penalized: `final_gradient` (the gradient of the objective the fit converged on), the ranking of multi-start candidates and of the `gn_hybrid` phases (so a heavier λ cannot lose to a start that merely fits the data better), and the convergence gates. Standard errors are the curvature of the penalized objective (penalized-ML SEs; `covariance_method = s` cannot represent the penalty) — see the [covariate-NN page](../model-file/covariate-nn.llms.md#regularization-nn_l2-nn_smooth) for how to read NN-weight SEs under a strong λ. (Set via the model file `[fit_options]` block or, in ferx-r, `ferx_fit(settings = list(nn_l2 = ..., nn_smooth = ...))` — the same code path.)

    [fit_options]
      method    = focei
      nn_l2     = 1e-2
      nn_smooth = 1e-1

## Examples

Standard FOCEI with defaults:

    [fit_options]
      method     = focei
      maxiter    = 300
      covariance = true

FOCEI with global search:

    [fit_options]
      method        = focei
      maxiter       = 500
      covariance    = true
      global_search = true

SAEM with custom settings:

    [fit_options]
      method        = saem
      n_exploration = 200
      n_convergence = 300
      n_mh_steps    = 5
      seed          = 42
      covariance    = true

FOCEI with SIR uncertainty:

    [fit_options]
      method        = focei
      covariance    = true
      sir           = true
      sir_samples   = 1000
      sir_resamples = 250
      sir_seed      = 42

Derivative-free BOBYQA fit:

    [fit_options]
      method        = foce
      optimizer     = bobyqa
      maxiter       = 300
      inner_maxiter = 100
      inner_tol     = 1e-6

Trust-region with tuned CG subproblem:

    [fit_options]
      method             = foce
      optimizer          = trust_region
      maxiter            = 200
      steihaug_max_iters = 30

FOCE with Inter-Occasion Variability:

    [fit_options]
      method     = foce
      iov_column = OCC
      covariance = true

Enable optimizer trace and EBE guard:

    [fit_options]
      method                        = foce
      optimizer_trace               = true
      max_unconverged_frac          = 0.5
      min_obs_for_convergence_check = 3

## Optimizer Trace

When `optimizer_trace = true`, a CSV is written to `/tmp/ferx_trace_<pid>_<ts>.csv` and the path is stored in `FitResult::trace_path`, with the text in `FitResult::trace_csv`. Each row is one outer iteration.

| Column | Populated by | Description |
|----|----|----|
| `iter` | all | Iteration number |
| `method` | all | `foce`, `focei`, `laplace`, `gn`, `gn_hybrid`, `saem` |
| `phase` | gn_hybrid, saem | `focei` (polish) or `explore`/`converge` |
| `ofv` | all | Objective function value |
| `wall_ms` | all | Wall time for this iteration (ms) |
| `grad_norm` | BFGS, NLopt gradient-mode, GN | Gradient norm |
| `step_norm` | BFGS | Step size |
| `inner_iter_count` | (reserved) | Reserved for future per-iteration inner-loop count; currently `NA` |
| `optimizer` | FOCE/FOCEI | Active NLopt algorithm |
| `lm_lambda` | GN | Trust radius in scaled parameter space ([details](../estimation/gauss-newton.llms.md#convergence)). The name is kept from the Levenberg-Marquardt loop GN replaced in 0.1.0 |
| `ofv_delta` | GN | Change in OFV from previous iteration |
| `step_accepted` | GN | Whether the GN step was accepted |
| `cond_nll` | SAEM | Conditional observation NLL |
| `gamma` | SAEM | SAEM step-size (1 in exploration, $(k-K_1)^{-\alpha}$ in convergence) |
| `mh_accept_rate` | SAEM | Mean acceptance rate across all subjects (MH or HMC). In mixed HMC/MH runs (`n_leapfrog > 0` with some MH-fallback subjects) this is an aggregate across both samplers. |
| `n_ebe_unconverged` | FOCE/FOCEI | Subjects whose inner optimizer did not converge |
| `n_ebe_fallback` | FOCE/FOCEI | Subjects whose returned EBE is a fallback’s point: the Nelder–Mead recovery after the primary inner search failed, or the runaway-EBE guard’s. A fallback point that a multi-start candidate replaced is not counted (#2589) |
| `val:<name>` | all | Per-parameter estimate, one column per optimized coordinate, in **natural / reporting scale** (θ as values, Ω as variances/covariances, Σ as variances) |
| `grad:<name>` | FOCE/FOCEI/GN | Per-parameter gradient, in the optimizer’s **transformed/scaled** space (`NA` for SAEM); `sqrt(sum(grad:<name>^2)) == grad_norm` |

After the fixed columns above, the trace appends two blocks of per-parameter columns — all `val:<name>` columns, then all `grad:<name>` columns — one pair per optimized coordinate (thetas, Ω diagonals **and** off-diagonal covariances, Σ, plus any IOV Ω). Headers use the declared parameter names where available (`val:TVCL`, `val:ETA_CL`, an Ω off-diagonal as `val:ETA_V~ETA_CL`, `val:PROP_ERR`), with `THETA1` / `OMEGA(2,1)` / `SIGMA(1)` fallbacks (a name containing a comma is CSV-quoted). The column set is fixed across a method chain (e.g. `saem -> focei`), so one header serves the whole run. `grad:*` columns are `NA` on any iteration without an OFV gradient (SAEM, and derivative-free BOBYQA evals). The `val:*`/`grad:*` cells are written in scientific notation (`{:.6e}`) — unlike the fixed-decimal scalar columns — so small variances and near-converged gradient coordinates keep their precision instead of rounding to `0`. This powers the per-parameter convergence view in ferx-r’s trace UI (#640).

Unused columns contain `NA`. The trace is buffered and flushed when the fit ends; if a run is killed mid-iteration the buffered tail may be lost.
