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

## Available variables

| Name | Meaning |
|----|----|
| Individual-parameter names (`CL`, `V`, …) | EBE-derived value for the subject — **every** name in `[individual_parameters]`, including an intermediate the `[structural_model]` line does not bind (`TVCL = THCL * 3`) and a modeled-dose `D{n}` / `R{n}`. Each is re-evaluated per row with that row’s η, covariates and `TIME` |
| Theta names (`TVCL`, `TVV`, …) | Final population estimate |
| Eta names (`ETA_CL`, …) | Subject EBE |
| Covariate names (`WT`, `AGE`, …) | Subject covariate |
| `IPRED` | Individual prediction at the row’s time point |
| `PRED` | Population prediction (eta = 0) at the row’s time point |
| `DV` | Observed value |
| `TAFD` | Time after first dose |
| `TAD` | Time after most recent dose (SS-aware) |
| `TIME` | Nominal time |
| `CMT` | The row’s compartment, as in the sdtab `CMT` column (#3445). `NaN` at a [model-grid](#on-the-model-grid-step-window) point, which has no row |
| `compartments[i]` | Amount/concentration in ODE compartment `i` (0-based) or equivalent analytical state |
| *state name* (ODE) | Named ODE state variable directly, e.g. `Ce`, `depot`, `A_central` |

A name matches as written, in all upper case or in all lower case (`WT` reads a `WT` or `wt` column, `Wt` reads neither). A name that resolves to none of the above is refused before the run, by `fit()`, `simulate()` and `ferx check`, with `E_DERIVED_UNKNOWN_NAME` naming the column and the name (#3445): an unknown or misspelt name, a wrong-case one, a record column of the data (`AMT`, `EVID`, …), or a data column a `[covariates]` block leaves undeclared (declare it there). Before, such a name read as 0.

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
    Ctrough      = min(IPRED, TAD < 1e-10)
    CmaxD14      = max(IPRED, TAFD >= 312 && TAFD < 336)

The filter uses the same expression language. If no observation passes the filter the result is `NaN`.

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

> **Engines without grid readouts.** A compartment-free (algebraic) model, `[frem]`, and a subject observed on more than one compartment cannot be read between records. A grid `IPRED`/`PRED` read is `NaN` for those subjects, with one `W_DERIVED_DENSE_UNSUPPORTED` warning naming the columns, the engine and the subject count.
>
> Closed-form transit / inverse-Gaussian absorption is read exactly by its own walk; a subject that walk does not cover (an `SS=1` dose, an infusion, a reset, a `TIME`-reading parameter, an IG flip-flop pair) is read by the model’s ODE twin, as its `IPRED` is.
>
> On a closed form, `[initial_conditions]` amounts are added to each grid point as to an observation there: laid down at the first record and again at each `EVID=3/4` reset, and decayed under the occasion of the record governing the point. A point at a reset time read from the left (the right edge of a `window=`) still sees the amount laid down before the reset.
>
> A closed-form `y = <expr>` output ([Form C](../model-file/scaling.llms.md#form-c-explicit-output-expression), \#3442) is read at a grid point with the depot amount and `TIME` at that point, and the individual parameters, covariates, occasion and `CMT` of the record governing it (the parameters the prediction there was propagated under). At a dose time the left limit (an `integral` window’s last point) leaves that dose out of the depot.

## Naming rules

A `[derived]` name must **not** clash with:

- Built-in sdtab columns: `ID`, `TIME`, `DV`, `PRED`, `IPRED`, `CWRES`, `IWRES`, `EBE_OFV`, `N_OBS`, `TAFD`, `TAD`, `CENS`, `OCC`, `CMT`, and the mixture columns `MIXNUM`, `MIXEST` (#2784)
- Any theta, eta, or individual-parameter name in the model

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
- **SDE models** (`[diffusion]` block): `compartments[i]` returns the **deterministic ODE state** at each observation time. Today that is the only state there is — the EKF propagates the state covariance and never corrects the mean with the observed data, so there is no filtered trajectory for it to differ from (see [What the filter does not do](../model-file/diffusion.llms.md#what-the-filter-does-not-do)). The distinction becomes real when the mean update lands.
- **IOV subjects**: `compartments[i]` evaluates to `NaN` — compartment states are not yet available on the IOV prediction path (`W_DERIVED_CMT_IOV_UNSUPPORTED` warning is emitted). Scalar references — individual parameters (`CL`, `V`, …), `ETA`/`KAPPA`, `IPRED`, `TAD`, etc. — *do* honour each observation’s occasion kappa, so `[derived]` expressions and `[output]` columns built from them are occasion-correct; only compartment-state access is unavailable.
- **Analytical models with time-varying covariates, or individual parameters that read `TIME`**: `compartments[i]` evaluates to `NaN` for affected subjects — states would require time-varying PK params that the superposition path does not support (`W_DERIVED_CMT_TV_ANALYTICAL` warning is emitted).
- **Closed-form transit and inverse-Gaussian models** (`one_cpt_transit`, `two_cpt_transit`, `one_cpt_ig`, `two_cpt_ig`): `compartments[i]` evaluates to `NaN` for a subject the model’s ODE equivalent serves, for example one with a steady-state or infusion dose (#1580). That integration’s states are not in the closed form’s `[depot, central, …]` layout (`W_DERIVED_CMT_TWIN_ANALYTICAL` warning is emitted).
- **ODE models with time-varying covariates, or individual parameters that read `TIME`** (e.g. `CL = TVCL * (1 + k * TIME)`, \#1855): `compartments[i]` is approximate — states integrate under the first observation’s disposition parameters (`CL`, `V`, …) while `IPRED` uses the correct per-event PK (`W_DERIVED_CMT_TV_ODE` warning is emitted). An `init(state) = expr` seed is *not* part of that approximation: it is evaluated at the subject’s first record of any kind (dose, `EVID=2` or observation) and re-evaluated at each `EVID=3`/`4` reset row, exactly as `IPRED` evaluates it, so a covariate that enters only `init()` gives exact states.
