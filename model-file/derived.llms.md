# Derived Columns (`[derived]`)

> **Maturity: beta** — see [Feature Maturity](../maturity.llms.md) for what this means.

The optional `[derived]` block defines extra columns that are computed after the fit and appended to the sdtab output. Each line has the form:

    name = expression

where `name` becomes a new sdtab column and `expression` is evaluated for every observation row.

## Quick example

    [derived]
      CLi  = CL                          # individual CL echoed directly
      AUC  = integral(IPRED, from=0, to=24)   # AUC 0-24 from predicted curve
      Cmax = max(IPRED)                   # subject-level maximum prediction
      Tmax = tmax(IPRED)                  # time of maximum
      Ctr  = at(IPRED, tad=12)            # trough 12 h after each row's dose

## Available variables

| Name | Meaning |
|----|----|
| Individual-parameter names (`CL`, `V`, …) | EBE-derived value for the subject — **every** name in `[individual_parameters]`, including an intermediate the `[structural_model]` line does not bind (`TVCL = THCL * 3`) and a modeled-dose `D{n}` / `R{n}`. Each is re-evaluated per row with that row’s η, covariates and `TIME` |
| Theta names (`TVCL`, `TVV`, …) | Final population estimate |
| Eta names (`ETA_CL`, …) | Subject EBE |
| Covariate names (`WT`, `AGE`, …) | The row’s value. A time-varying column is read per row, also when only `[derived]` or `[output]` reads it; at a grid point, the governing record’s value (#3456) |
| `IPRED` | Individual prediction at the row’s time point |
| `PRED` | Population prediction (eta = 0) at the row’s time point |
| `DV` | Observed value |
| `TAFD` | Time after first dose |
| `TAD` | Time after most recent dose (SS-aware), as in the [sdtab `TAD` column](../output.llms.md): a dose at the row’s `TIME` counts only when its record comes first |
| `TIME` | Nominal time |
| `CMT` | The row’s compartment, as in the sdtab `CMT` column (#3445). At a [model-grid](#on-the-model-grid-step-window) point, which has no row: the column’s [`cmt = N`](#several-observed-compartments-cmt-n) (#3457), else `NaN` |
| `compartments[i]` | Amount/concentration in ODE compartment `i` (0-based) or equivalent analytical state |
| *state name* (ODE) | Named ODE state variable directly, e.g. `Ce`, `depot`, `A_central` |

A name matches a key spelt as written, or a key it is the all-upper- or all-lower-case spelling of (`WT` reads a `WT`, `wt`, `Wt` or `wT` column; `Wt` reads only `Wt`). When two names of one source both match, the one spelt exactly as written wins: with data columns `WT` and `wt`, `WT` reads `WT` and `wt` reads `wt`. Two such matches and none spelt as written (columns `Wt` and `wT`, read as `WT`) are refused before the run with `E_DERIVED_AMBIGUOUS_NAME`, and two individual parameters or earlier `[derived]` columns of that kind at parse (#3474). One exception: `__cmt_<i>` is always compartment `i` (it is what `compartments[i]` is read as), even when a data column has that name; such a column is read only under its other spellings, e.g. `__CMT_1`. An ODE state, individual parameter, theta or eta in the `__cmt_` prefix (any case) is refused when the model is parsed (#3465). A name that resolves to none of the above is refused before the run, by `fit()`, `simulate()` and `ferx check`, with `E_DERIVED_UNKNOWN_NAME` naming the column and the name (#3445): an unknown or misspelt name, a wrong-case one, a record column of the data (`AMT`, `EVID`, …), a header the [`[data]`](../model-file/data.llms.md) block renames (read only as its new name, so write that; \#3452), or another data column that is not read as a covariate, the `iov_column` included (declare it in `[covariates]`). So is a hand-written `__cmt_<i>`, the internal name `compartments[i]` is read under, unless it is exactly what `compartments[i]` produces (`__cmt_3`, never `__cmt_03` or `__cmt_300`): write `compartments[i]` (#3462). Before, such a name read as 0.

## Operators and functions

Standard arithmetic (`+`, `-`, `*`, `/`), comparison (`<`, `>`, `<=`, `>=`, `==`, `!=`), and logical (`&&`, `||`, `!`) operators are supported. Use the `mod` keyword for modulo (`a mod b`); the result is never negative, and a divisor of zero (`|b| < 1e-30`) gives `0`, as `/` does and as `mod` does in `[individual_parameters]`. As well as:

| Function | Description |
|----|----|
| `exp(x)` | Exponential |
| `log(x)` | Natural logarithm |
| `sqrt(x)` | Square root |
| `abs(x)` | Absolute value |
| `floor(x)` / `ceil(x)` / `round(x)` | Rounding |
| `x ^ y` | Power (use `^`, not a function call) |
| `max(expr)` | Subject-level maximum of `expr` over all observations |
| `min(expr)` | Subject-level minimum |
| `tmax(expr)` | Time at which `expr` is maximised |
| `max(expr, step=dt)` / `min` / `tmax` | As above, over a model grid of step `dt` hours joined with the observation times |
| `max(expr, window=P)` / `from=t0, to=t1` | One value per window `[t0, t1)` (with `step=`: plus the level just before `t1`) |
| `integral(expr, from=t0, to=t1)` | AUC from `t0` to `t1`; obs times for DV, the model on a 501-point grid for IPRED |
| `integral(expr, from=t0, to=t1, step=dt)` | As above with grid step `dt` hours (IPRED only; `step=` is ignored for DV, as on `max`/`min`/`tmax`) |
| `integral(expr, from=t0, to=t1, obs = true)` | Trapezoid over the observation times only (cannot be combined with `step=`) |
| `integral(expr, cond, from=t0, to=t1)` | As above, only time points where `cond` is true contribute |
| `integral(expr, window=P)` | Periodic AUC: one value per dosing window of length `P` hours |
| `integral(expr, window=P, anchor=A)` | Periodic AUC with windows starting at `A` (default 0) |
| `integral(expr, cond, window=P, step=dt)` | Periodic AUC, filtered by `cond`, with grid step `dt` |
| `max(expr, step=dt, cmt=N)` / `min` / `tmax` / `integral` | Only the rows observed on CMT `N`; the grid reads compartment `N` ([several observed compartments](#several-observed-compartments-cmt-n)) |
| `at(expr, time=T)` | `expr` at `TIME = T`, just before any dose there: one value per session ([value at a time](#value-at-a-time-at)) |
| `at(expr, tad=X)` | `expr` `X` hours after the dose the row’s `TAD` is measured from, just before any dose there |

An aggregate (`max`/`min`/`tmax` in their one-argument or keyword form, `integral`) or `at()` must be the whole right-hand side of its line. To combine it, compute it in its own column and reference that column (`CMAX = max(IPRED, step=0.1)`, then `X = 2 * CMAX`). The numeric `max(a, b)` / `min(a, b)` may appear anywhere.

The constant `MACHEPS` (machine epsilon, ≈ 2.22 × 10⁻¹⁶) is also available.

## Computation kinds

### Per-row (`PerRow`)

The default: the expression is evaluated independently at each observation time point and written to the corresponding sdtab row.

    CLi = CL        # same value every row for a subject; still PerRow

### Aggregate (`Aggregate`)

Using `max(expr)`, `min(expr)`, or `tmax(expr)` produces a single value per subject that is broadcast to all of that subject’s rows.

    Cmax = max(IPRED)
    Tmax = tmax(IPRED)

A filter can be applied as the second argument inside the parentheses:

    CmaxAfter12 = max(IPRED, TIME > 12)
    CtroughQ12   = min(IPRED, TAD > 11.5)
    CmaxD14      = max(IPRED, TAFD >= 312 && TAFD < 336)

The filter uses the same expression language. If no observation passes the filter the result is `NaN`.

`TAD < 1e-10` finds a sample at a dose’s time only when the dose record comes before the sample’s and the dose has no lag time (with one, `TAD` runs from the arrival): that row reads `TAD = 0` and, after an IV bolus, holds the peak, not the trough. A trough listed before its dose (the usual NONMEM layout) reads the time since the previous dose, so no row passes and the result is `NaN`; so does a sample just ahead of an `ADDL` dose whose computed time rounds above it. For a trough per dosing interval use the grid form `min(IPRED, window=II, step=dt)` [below](#on-the-model-grid-step-window), which reads the level just before each next dose whatever the record order, or a row filter such as `TAD > II - 0.5`.

#### On the model grid (`step=`, `window=`)

By default `max`, `min` and `tmax` read the observation rows, so on a sparse design they report the highest *sampled* prediction, not the model’s peak (5–12 % low on a two-samples-per-interval q12h design, \#3423). With `step=dt` they read the model’s individual prediction on a grid of spacing `dt` hours, joined with the observation times, from the first dose or observation to the last observation of each `EVID=3`/`4` session: one value per session, where the row form is one value per subject:

    Cmax = max(IPRED, step=0.01)    # the model's peak, to half a step in time
    Tmax = tmax(IPRED, step=0.01)

`window=P` (with an optional `anchor=A`) gives each row the value over its own period, and `from=t0, to=t1` one explicit window. A window is `[t0, t1)`: an observation at `t1` belongs to the next window. On the grid a window also reads the level *just before* `t1`, so at a dose on the window’s edge the trough before it is this window’s and the dose’s peak the next window’s:

    Cmax_tau = max(IPRED, window=12, step=0.1)
    Cmin_tau = min(IPRED, window=12, step=0.1)   # the trough before each next dose

A grid point is evaluated without becoming a data record: the prediction there is propagated from the previous record under the parameters of the record that ends its interval, as NONMEM does between records. `IPRED` at an observation time is that observation’s `IPRED`, and adding grid columns changes no sdtab `IPRED`, `PRED`, `CWRES` or OFV. Covariates, individual parameters and `ETA`/`KAPPA` at a grid point are those of the same governing record. Compartment states are not read on an aggregate’s grid (they are `NaN` there). An aggregate whose value or filter reads `DV` stays on the observation rows, since a grid point has no `DV`: `step=` is ignored with `W_DERIVED_STEP_IGNORED`.

Across an `EVID=3`/`4` reset each session is read on its own. A window clamped at a reset reads the level just before it, and the stretch from a session’s last record to the reset runs under that record, not the next session’s first.

### Integral (`Integral`)

`integral(expr, from=t0, to=t1)` computes the trapezoidal area under `expr` over `[t0, t1]`.

- When `expr` references `DV`, the observed values at the matching observation times are used; `step=` is ignored there (warning `W_DERIVED_STEP_IGNORED`).
- Otherwise the integrand is evaluated on a uniform grid: 501 points across the window, or spacing `dt` with `step=dt`. The last point is the level just before `t1`, so a dose or reset at `t1` is not in the area. `IPRED` and `PRED` at a grid point are the model’s, read as described under [On the model grid](#on-the-model-grid-step-window). On a sparse q12h design the 501-point default is within 1e-5 of the closed-form AUC.
- `obs = true` integrates over the observation times in the window instead: the trapezoid of the sdtab values, which is what a non-compartmental AUC from the samples would give.

&nbsp;

    AUC24 = integral(IPRED, from=0, to=24)
    AUC24_dv = integral(DV, from=0, to=24)
    AUC24_grid = integral(IPRED, from=0, to=24, step=0.5)
    AUC24_obs = integral(IPRED, from=0, to=24, obs = true)
    TAM_TAU = integral(1.0, IPRED > MEC, window=24, anchor=0, step=0.1)  # time above MEC

> **Changed (#3423):** a grid `IPRED` integral used the *nearest observation’s* `IPRED` at each grid point, which put a sparse design’s AUC up to 17 % off the model’s whatever `step=` was. Values of such columns change; use `obs = true` for an observation-based integral.

> **Engines without grid readouts.** These rules hold for `at()` too. A compartment-free (algebraic) model and `[frem]` cannot be read between records, nor can a subject observed on more than one compartment by a column that names none with `cmt = N`. A grid `IPRED`/`PRED` read is `NaN` for those subjects, with one `W_DERIVED_DENSE_UNSUPPORTED` warning naming the columns, the engine and the subject count.
>
> Closed-form transit / inverse-Gaussian absorption is read exactly by its own walk; a subject that walk does not cover (an `SS=1` dose, an infusion, a reset, a `TIME`-reading parameter, an IG flip-flop pair) is read by the model’s ODE twin, as its `IPRED` is.
>
> On a closed form, `[initial_conditions]` amounts are added to each grid point as to an observation there: laid down at the first record and again at each `EVID=3/4` reset, and decayed under the occasion of the record governing the point. A point at a reset time read from the left (the right edge of a `window=`) still sees the amount laid down before the reset.
>
> A closed-form `y = <expr>` output ([Form C](../model-file/scaling.llms.md#form-c-explicit-output-expression), \#3442) is read at a grid point with the depot amount and `TIME` at that point, and the individual parameters, covariates, occasion and `CMT` of the record governing it (the parameters the prediction there was propagated under). At a dose time the left limit (an `integral` window’s last point) leaves that dose out of the depot.

### Value at a time (`at`)

`at(expr, time=T)` and `at(expr, tad=X)` evaluate `expr` at one time point read from the model, as a grid point is (#3423):

    C24   = at(IPRED, time=24)       # the level at TIME = 24, before a dose there
    Ctr   = at(IPRED, tad=12)        # 12 h after each row's dose: the q12h trough
    Ttr   = at(IPRED / MIC, tad=12)  # any expression of the grid variables

- **`time = T`** reads `TIME = T` on the data’s clock. Across an `EVID=3`/`4` reset each session is read at its own `TIME = T` (a session whose `TIME` restarts at 0 is read at its own 0 + T), and every row of the session gets that value. It is `NaN` where `T` lies past the session’s reset.
- **`tad = X`** gives each row its own value, read `X` hours after the dose the row’s sdtab `TAD` is measured from (lag- and SS-aware; for a sample listed before a dose at its own `TIME`, the previous dose). It is `NaN` before the first dose (where `TAD` is `NaN`) and where the target passes the session’s reset. `X` larger than the dosing interval reads past the next dose.

`at()` always reads the **left limit**: at a dose time, the level just before that dose. So `at(IPRED, tad=12)` on a q12h regimen is the trough, `at(IPRED, time=24)` with a dose at 24 is the trough before it, and `tad=0` is the level just before the row’s dose, not the post-dose peak (use `max(IPRED, window=…, step=…)` for that). An observation row at a dose time reads *after* the dose, so `at(IPRED, time=t)` there differs from that row’s `IPRED` by the dose; away from a dose they agree.

A target that lands within 10⁻¹² h of a dose arrival or a reset is read at that time. Floating-point sums such as `24.37 + 12` or an `ADDL` dose’s `t0 + k·II` otherwise miss the next arrival by one rounding step, and would read that dose’s peak.

After a lone `SS=1` dose with no `ADDL`, the sdtab `TAD` keeps cycling through the interval while the prediction decays, so `at(…, tad=X)` reads `X` after a virtual dose that was not given. A session’s first instant after a reset (`time=0` on a restarted clock, or `tad=0` on its first dose) is `NaN`: its left limit is the previous session’s. `at()` takes no `step=` or `window=`, and its expression cannot read `DV`, which exists only at the observations. `cmt = N` names the compartment it reads, as for the aggregates.

### Several observed compartments (`cmt = N`)

A subject observed on more than one compartment (a parent and its metabolite, a PK and a PD endpoint) gives a grid point no compartment to read: a grid point has no data row, so no `CMT` of its own. Name it with `cmt = N` on `max`, `min`, `tmax`, `integral` or `at` (#3443):

    [scaling]
      y[CMT=1] = parent / V
      y[CMT=2] = metab / VM

    [derived]
      CMAX_P = max(IPRED, step=0.05, cmt=1)    # parent peak, on the model grid
      CMAX_M = max(IPRED, step=0.05, cmt=2)    # metabolite peak
      AUC_M  = integral(IPRED, from=0, to=24, cmt=2)
      CMAX_M_OBS = max(IPRED, cmt=2)           # highest sampled metabolite IPRED

`cmt = N` does two things:

- grid points read what an observation on CMT `N` reads: its `y[CMT=N]` output and its `[scaling]` entry, and `CMT` reads `N` in the column’s filter and value (#3457). An earlier `[derived]` column read there takes its value at the last row on CMT `N` (the first such row before it);
- only observation rows on CMT `N` contribute, with or without `step=`. Without `cmt=`, `max(IPRED)` mixes parent and metabolite rows. On a `DV` aggregate it only selects rows.

`N` is a positive integer naming a compartment the model reads: a `y[CMT=N]` key under a per-compartment output, otherwise an `obs_scale[CMT=N]` key under per-compartment `[scaling]` (which may exceed the compartment count, since a single output reads every CMT alike), otherwise one of its compartments. Under per-compartment `[scaling]` it must have a scale. Anything else is a parse error. A column that reads the grid with no `cmt=` is `NaN` for a subject observed on several compartments, with `W_DERIVED_DENSE_UNSUPPORTED` saying how to name one. A subject observed on one compartment needs no `cmt=`; naming another compartment reads that one.

A row filter on `CMT` is no substitute: without `cmt = N`, a grid point’s `CMT` is `NaN`, so `CMT == 2` drops every grid point. A grid column that reads `CMT` without `cmt = N` warns `W_DERIVED_GRID_CMT_NAN`.

## Naming rules

A `[derived]` name must **not** clash with:

- Built-in sdtab columns: `ID`, `TIME`, `DV`, `PRED`, `IPRED`, `CWRES`, `IWRES`, `EBE_OFV`, `N_OBS`, `TAFD`, `TAD`, `CENS`, `OCC`, `CMT`, `ROW` (#3591), and the mixture columns `MIXNUM`, `MIXEST` (#2784)
- Any theta, eta, or individual-parameter name in the model
- The `__cmt_` prefix, in any case (`__cmt_1`, `__CMT_x`): it is reserved for compartment reads, since `compartments[i]` is read as `__cmt_<i>`, so a column of that name could never be read back (#3465)

Shadowing a **covariate** name is permitted (the covariate column is replaced) but will emit a `W_DERIVED_COVARIATE_SHADOW` warning.

## Referencing earlier derived columns

A derived expression may reference the name of any **preceding** derived column defined in the same `[derived]` block (sequential scoping). Forward references are not allowed.

    [derived]
      CLi  = CL
      VDSS = CLi / 0.693    # ok — CLi defined on the line above

## Compartment states (ODE and analytical models)

After the fit, the state of every model compartment is available in `[derived]` expressions. There are two equivalent syntaxes:

- **Subscript**: `compartments[i]` — 0-based index into the state vector.
- **Named** (ODE models only): the ODE state variable name directly, e.g. `Ce`, `depot`, `A_central`.

`compartments[i]` always reads compartment `i`’s state, even when a data column is spelt `__cmt_<i>` in any case; before, such a column, or a state or parameter of that name, replaced the state (#3465).

### ODE example — effect compartment

    [odes]
      dA_central/dt = -CL/V * A_central
      dCe/dt        = Ke0 * (A_central/V - Ce)

    [derived]
      Ce_idx   = compartments[1]   # effect compartment by index
      Ce_named = Ce                # same value, by ODE state name
      AUC_Ce   = integral(Ce, from=0, to=24)

`Ce_idx` and `Ce_named` will be identical. Both refer to the raw ODE state `u[1]` — whatever units the ODE produces.

### Analytical model compartment layout

Analytical PK models expose a fixed compartment layout:

| Model | `compartments[0]` | `compartments[1]` | `compartments[2]` | `compartments[3]` |
|----|----|----|----|----|
| `one_cpt_iv` | `central` (conc) | — | — | — |
| `one_cpt_oral` | `depot` (amount) | `central` (conc) | — | — |
| `two_cpt_iv` | `central` (conc) | `peripheral` (conc) | — | — |
| `two_cpt_oral` | `depot` (amount) | `central` (conc) | `peripheral` (conc) | — |
| `three_cpt_iv` | `central` (conc) | `peripheral1` (conc) | `peripheral2` (conc) | — |
| `three_cpt_oral` | `depot` (amount) | `central` (conc) | `peripheral1` (conc) | `peripheral2` (conc) |

Named access works for analytical models too:

    [structural_model]
      pk two_cpt_iv(cl=CL, v1=V1, q=Q, v2=V2)

    [derived]
      C_periph = peripheral           # named access
      C_periph_idx = compartments[1] # same value, by index

> **Validation.** The analytical peripheral/depot states are cross-checked against NONMEM 7.5.1. For 2-cpt IV/oral and 3-cpt IV/oral models, evaluating at fixed θ with η = 0 reproduces NONMEM’s tabled compartment amounts `A(i)` (rescaled by the matching volume, since ferx reports central/peripheral compartments as concentrations) to within `1e-4` relative. See `tests/compartment_states_nonmem.rs` and the control files in `tests/nonmem/` (`iv2`, `iv3`, `oral2`, `oral3`).

### Scaling

`compartments[i]` is **never scaled**. It is the raw solver state or analytical formula output:

- For analytical models: depot compartments are in **amounts** (dose units); central and peripheral compartments are in **concentrations** matching `IPRED`.
- For ODE models: the value is whatever the ODE produces. If your ODE tracks amounts (`dA/dt = ...`) then `compartments[i]` is an amount; if it tracks concentrations (`dC/dt = ...`) it is a concentration.

If a `[scaling]` block is active, `IPRED` is the scaled output but `compartments[i]` for the observed compartment remains unscaled. Compute the scaled value explicitly if needed:

    [derived]
      C_periph_scaled = compartments[1] / V2

### `integral` over compartment states

When an `integral(...)` integrand references `compartments[i]` or a named ODE state variable, ferx **re-runs the ODE solver** (or analytical formula) at the grid points rather than interpolating from stored per-observation states. This gives an exact result at the cost of a second solver pass per subject — typically negligible for post-fit diagnostics.

    [derived]
      AUC_Ce = integral(compartments[1], from=0, to=24, step=0.5)

> **Named state variables in `integral` (ODE models):** ferx detects whether the integrand references a compartment by name at parse time. For this detection to work, the model must have an `[odes]` block (named access is not available for integrals in analytical models — use the `compartments[i]` subscript form instead).

### Name priority

When a named ODE state variable shares a name with a covariate, individual parameter, or other derived column:

1.  Built-in columns (`IPRED`, `TIME`, `DV`, `TAFD`, `TAD`, etc.) — highest priority
2.  Individual parameter names (`CL`, `V`, `KA`, …)
3.  Theta / eta names
4.  Covariate names
5.  ODE state variable names — lowest priority

If a state name shadows a covariate you will receive `W_DERIVED_COVARIATE_SHADOW`. If a state name coincides with an individual parameter, the **parameter value** wins and the compartment state is inaccessible by name — use `compartments[i]` instead.

### Limitations (Phase 1)

- `compartments[i]` requires a **literal integer index**. Dynamic indexing (`compartments[N]` where `N` is a parameter) is not supported and will produce a parse error.
- Named access is not available for integrals in **analytical models**. Use `compartments[i]` in `integral(...)` for analytical models.
- **SDE models** (`[diffusion]` block): `compartments[i]` returns the **deterministic ODE state** at each observation time, not the filtered state the fit’s `IPRED` reads (see [Limitations](../model-file/diffusion.llms.md#limitations)).
- **IOV subjects**: `compartments[i]` evaluates to `NaN` — compartment states are not yet available on the IOV prediction path (`W_DERIVED_CMT_IOV_UNSUPPORTED` warning is emitted). Scalar references — individual parameters (`CL`, `V`, …), `ETA`/`KAPPA`, `IPRED`, `TAD`, etc. — *do* honour each observation’s occasion kappa, so `[derived]` expressions and `[output]` columns built from them are occasion-correct; only compartment-state access is unavailable.
- **Analytical models with a time-varying covariate that an individual parameter reads, or individual parameters that read `TIME`** (a column read only by `[derived]` does not count): `compartments[i]` evaluates to `NaN` for affected subjects — states would require time-varying PK params that the superposition path does not support (`W_DERIVED_CMT_TV_ANALYTICAL` warning is emitted).
- **Closed-form transit and inverse-Gaussian models** (`one_cpt_transit`, `two_cpt_transit`, `one_cpt_ig`, `two_cpt_ig`): a subject the model’s ODE equivalent serves — one with a steady-state or infusion dose, inverse-Gaussian parameters in the flip-flop regime, a `TIME`-reading individual parameter, or a time-varying covariate the closed form cannot carry — gets that integration’s states in the closed form’s `[depot, central, …]` layout (#3179): `depot` is the bioavailable amount not yet absorbed, `central` and `peripheral` are concentrations over the closed form’s volumes at each record, as for a subject the closed form serves itself. Unlike an `[odes]` model under time-varying parameters (below), these states are exact: each interval integrates under its own record’s parameters.
- **ODE models with a time-varying covariate that an individual parameter reads, or individual parameters that read `TIME`** (e.g. `CL = TVCL * (1 + k * TIME)`, \#1855): `compartments[i]` is approximate — states integrate under the first observation’s disposition parameters (`CL`, `V`, …) while `IPRED` uses the correct per-event PK (`W_DERIVED_CMT_TV_ODE` warning is emitted). An `init(state) = expr` seed is *not* part of that approximation: it is evaluated at the subject’s first record of any kind (dose, `EVID=2` or observation) and re-evaluated at each `EVID=3`/`4` reset row, exactly as `IPRED` evaluates it, so a covariate that enters only `init()` gives exact states.
