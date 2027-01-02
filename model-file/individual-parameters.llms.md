# Individual Parameters

> **Maturity: beta** — see [Feature Maturity](../maturity.llms.md) for what this means.

The `[individual_parameters]` block defines how population parameters (theta), random effects (eta), and covariates combine to produce individual PK parameters.

## Syntax

    PARAM = expression

Each line assigns a PK parameter using an arithmetic expression that can reference:

- **Theta parameters** – names defined in `[parameters]` (e.g., `TVCL`, `TVV`)
- **Eta random effects** – names defined as omega parameters (e.g., `ETA_CL`, `ETA_V`)
- **Covariates** – column names from the data file (e.g., `WT`, `CRCL`)
- **Event time** – the built-ins `TIME` and `time`
- **Constants** – numeric literals (e.g., `70`, `0.75`), including scientific notation with an optional exponent sign in either case (`1e-10`, `2.5e2`, `1.5E+3`). A malformed literal such as `1e` (no exponent digits) or `2.3.4` is a parse error (`Bad number: 1e`). `[structural_model]` expressions read literals the same way.

A parameter name may not start with `__cmt_` (any case): `[derived]` reads `__cmt_<i>` as `compartments[i]`, so the parse refuses it (#3465). The same holds for theta, eta and ODE state names.

## Evaluation Order

Statements are evaluated top to bottom, so a name must be **declared before it is used**. A line may reference any parameter assigned on an earlier line, but a reference to a name defined *later* in the block is a parse error (caught by `ferx check` too), not a silent `0.0`:

    [individual_parameters]
      CL   = TVCL * exp(IMAX) * exp(ETA_CL)   # ERROR: IMAX declared below
      IMAX = TVIMAX

Reorder so each name is defined before it is referenced (`IMAX` above `CL`). This matches NONMEM’s `$PK`-block convention and prevents a mistyped or out-of-order name from quietly reading as zero and collapsing the formula.

## Supported Operators and Functions

| Operator/Function | Example |
|----|----|
| `+`, `-`, `*`, `/` | `TVCL * WT / 70` |
| `^` (power) | `(WT/70)^0.75` |
| `mod` (remainder) | `TIME mod 24` |
| `exp()` | `exp(ETA_CL)` |
| `log()`, `ln()` | `log(TVCL)` |
| `sqrt()` | `sqrt(WT)` |
| `abs()` | `abs(ETA_CL)` |
| `floor()`, `ceil()`, `round()` | `floor(AGE / 10)` |
| `logit()` | `logit(THETA_F)` |
| `inv_logit()`, `expit()` | `inv_logit(logit(THETA_F) + ETA_F)` |
| `tanh()` | `tanh(0.4 * (WT - 70) / 12)` |
| `softplus()` | `softplus(Z_CL)` |
| `sin()`, `cos()` (radians) | `AMP * cos(2 * 3.141592653589793 * (TIME - PHS) / 24)` |
| `pnorm()` (normal CDF Φ) | `P = pnorm(TVL + ETA_P)` |
| `min(a, b)`, `max(a, b)` | `max(TVCL * WT / 70, 0.1)` |
| `clamp(x, lo, hi)` | `clamp(ACR20, 0.01, 0.99)` |
| `boxcox(η, λ)`, `tdist(η, ν)`, `johndraper(η, λ)` | `TVCL * exp(boxcox(ETA_CL, LAMBDA))` — see [Random-effect shapes](../model-file/eta-shape.llms.md) |
| `present(x)` (condition only) | `if (present(WT)) (WT/70)^0.75 else 1.0` |
| Parentheses | `TVCL * (WT/70)^0.75` |
| Comparisons (in `if` conditions) | `WT > 70`, `SEX == 1`, `AGE != 0` |
| Logical (in `if` conditions) | `&&` (and), `\|\|` (or), `!` (not) |
| Inline conditional | `if (SEX == 1) TVCL * 1.5 else TVCL` |

### Arguments of `min`, `max` and `clamp`

`min` / `max` take **exactly two** arguments and desugar to the inline conditional (`max(a, b)` → `if (a >= b) a else b`), so they differentiate and compile identically to the hand-written form. A one-argument `max(x)` is a parse error rather than the silent identity it used to be ([\#1030](https://github.com/FeRx-NLME/ferx-core/issues/1030)).

`clamp(x, lo, hi)` takes **exactly three** arguments and is the two-sided bound: `clamp(ACR20, 0.01, 0.99)` says what `min(max(ACR20, 0.01), 0.99)` says, without the argument order flipping between the inner and outer call. It desugars to the same nested conditional — `if (x <= lo) lo else if (x >= hi) hi else x` — so on each bound the *bound* is returned and the derivative there is zero. Any other arity is a parse error, and literal bounds the wrong way round (`clamp(x, 0.9, 0.1)`) are rejected rather than silently returning `0.9` for every `x`; bounds that are not both literals are not checked ([\#1092](https://github.com/FeRx-NLME/ferx-core/issues/1092)).

### Unknown functions

The table above is the **complete** list. Calling anything else is a parse error naming the call and listing what is available:

    unknown function `sinh`. Supported: exp, log, ln, sqrt, abs, floor, ceil, round,
    logit, inv_logit, expit, tanh, softplus, sin, cos, pnorm, min(a, b), max(a, b),
    clamp(x, lo, hi),
    boxcox(eta, lambda), tdist(eta, nu), johndraper(eta, lambda),
    present(x) (conditions only)

Before ferx 0.5 an unrecognised name was silently the **identity**, so `CL = TVCL * tanh(ETA_CL)` parsed, passed `ferx check`, fitted and converged while computing `TVCL * ETA_CL` — a consistently wrong model with no warning anywhere ([\#1332](https://github.com/FeRx-NLME/ferx-core/issues/1332)). The realistic triggers were ordinary: a function that exists in NONMEM, nlmixr2 or mrgsolve but not here (`sinh`, `sign`, `log10`; `tanh` too, until it became a builtin), and plain typos (`sqr(x)`, `exp1(x)`). Names are matched case-insensitively, so the NONMEM `$PK` spellings `EXP(...)` / `LOG(...)` keep working; `SINH(...)` is rejected exactly like `sinh(...)`.

`tanh(x)` and `softplus(x)` are the two `[covariate_nn]` activations that have no exact spelling in the other functions, added so a fitted network can be written out as plain equations ([Exporting a fitted DCM](../model-file/covariate-nn.llms.md#exporting-a-fitted-dcm)). They run the network’s own code. `softplus(x)` is `ln(1 + exp(x))` between `-20` and `20`, `x` above `20` and `exp(x)` below `-20`; a hand-written `log(1 + exp(x))` is a different function at both ends: it overflows to `inf` for `x` above about `709`, and for `x` below about `-37` the `exp(x)` is lost when it is added to `1`, so the result is exactly `0` where softplus is the small positive `exp(x)`.

### Trigonometric functions: `sin` and `cos`

`sin(x)` and `cos(x)` take their argument in **radians**, as NONMEM’s `SIN`/`COS` and rxode2’s do ([\#2720](https://github.com/FeRx-NLME/ferx-core/issues/2720)). They work wherever the other functions do: `[individual_parameters]`, `[structural_model]`, `[scaling]`, `[odes]` and the residual-error expressions. The usual use is a circadian rhythm: a baseline with one or more cosine terms, with random effects on the amplitude and on the phase:

    [individual_parameters]
      BASE  = TVBASE * exp(ETA_BASE)
      AMP1  = TVAMP1 * exp(ETA_AMP1)
      SHIFT = ETA_SHIFT                      # phase shift, hours

    [structural_model]
      CIRC = AMP1 * cos(2 * 3.141592653589793 * (TIME + SHIFT) / 24 - PHS1)
           + TVAMP2 * sin(4 * 3.141592653589793 * (TIME + SHIFT) / 24 - PHS2)
      y = BASE * (1 + CIRC)

There is no `PI` constant, so spell π as a literal. A random effect inside the argument is differentiated exactly on both loops and in the covariance step, like any other. This model is anchored against the same model in NONMEM’s `$PRED` (`nonmem_anchor/circadian_cos*.ctl`): at fixed parameters the FOCE-I objective agrees to 6e-8 and every η̂ to NONMEM’s printed precision; fitted to convergence from the same start, estimates agree to within 6e-4 and the R-matrix SEs to within 3 % of a NONMEM `$COV` run at tight precision (its default-precision `$COV` was up to 30 % off on the phase SEs, against ferx’s exact and finite-difference Hessians alike).

A phase random effect makes the per-subject (inner) problem periodic in that η, so it can have **more than one mode**: with a phase variance of several h², a subject can fit about as well shifted by a different amount. Keep the phase ω at a size the data supports, and when an η̂ for the phase lands far out in the tail, check that subject’s fit before trusting it. In `[odes]`, `sin` and `cos` run on the right-hand-side interpreter rather than native code, and the fit says so ([which engine ran it](../model-file/ode-models.llms.md#rhs-route-note)); the results are the same.

### The normal CDF: `pnorm`

`pnorm(x)` is the standard-normal CDF `Φ(x)`, NONMEM’s `PHI(x)` and R’s `pnorm(x)` ([\#2603](https://github.com/FeRx-NLME/ferx-core/issues/2603)). It is a probit link written out: a bounded endpoint read as `y = pnorm(LP)` is the probit form of `y = inv_logit(LP)`, and a profiled θ level block may be read through it the same way ([Through a link](../model-file/parameters.llms.md#through-a-link)). For a binary outcome use `[binary_model] probit = LP` instead ([The probit link](../model-file/categorical.llms.md#the-probit-link)), which scores the Bernoulli term without forming `Φ`.

It is accurate to `f64` rounding in both tails: down to `x = −37` it is the incomplete-gamma form of `Φ`, and below that `φ(x)` divided by the inverse Mills ratio from its continued fraction, so it keeps its digits into the subnormals and is `0` only once `Φ(x)` is too (about `x = −38.5`). Above about `x = 8.3`, `Φ(x)` is `1` in `f64`, and `pnorm` returns `1`. `log(pnorm(x))` therefore is `−inf` below about `−38.5`; a likelihood that needs `log Φ` far in the tail belongs in `[binary_model]`, which works in log space. Its derivatives are exact on both loops and in the covariance step. In `[odes]` it runs on the right-hand-side interpreter, as `sin` and `cos` do.

### Piecewise-constant functions and `mod`

`floor`, `ceil` and `round` are piecewise constant, so their analytic derivative is **0** away from a step (the integer boundaries are undefined and ignored). A parameter that rounds is therefore flat with respect to the value it rounds, which is usually what a dose-band or occasion-index lookup wants — but it does mean an `η` that only enters through a rounded quantity gets a zero gradient.

`a mod b` is **not** flat: it is `a − b·q` with the integer quotient `q` piecewise constant, so between its jumps the derivative is `1` in `a` and `−q` in `b`, and an `η` or `θ` inside a `mod` is estimated like any other. Before [\#2150](https://github.com/FeRx-NLME/ferx-core/issues/2150) its derivative was taken as `0`, so `CL = TVCL * exp((ETA_CL + 5) mod 10 - 5)` — equal to `TVCL * exp(ETA_CL)` for `ETA_CL` in `[-5, 5)` — fitted with 100 % shrinkage on `ETA_CL` and its ω left at the initial estimate, while reporting convergence.

A minus sign applies to the whole power after it: `-X^2` is `-(X^2)`, as in NONMEM and R. Write `(-X)^2` to square the negative value. A power is not chained: `X^2^3` is refused, so write the parentheses.

`a mod b` is the remainder after division and is never negative: `(0 - 0.5) mod 24` is `23.5`, and `0.5 mod (0 - 24)` is `0.5`. Fortran’s `MOD`, which NONMEM’s abbreviated code uses, takes the sign of `a` instead, so `MOD(-0.5, 24)` is `-0.5`. The two agree when `a` and `b` are both positive, as in `TIME mod 24`.

### Values outside an operation’s domain

Five operations return a finite value outside their domain instead of an error or a `NaN`. They do it silently: nothing is warned or reported.

| Operation | Outside the domain | Returns |
|----|----|----|
| `a / b` | `abs(b) < 1e-30` | `0` |
| `a mod b` | `abs(b) < 1e-30` | `0` |
| `log(x)`, `ln(x)` | `x < 1e-30`, or `x` is `NaN` | `log(1e-30)`, about `-69.08` |
| `sqrt(x)` | `x < 0`, or `x` is `NaN` | `0` |
| `logit(x)` | `x` below `1e-15` or above `1 - 1e-15` | the value at that bound, about `-34.54` or `34.54` |

`exp` and `^` are not guarded. `exp(x)` is `inf` once `x` is above about `709.78`. `x ^ y` is `NaN` when `x` is negative and `y` is not a whole number, as in `(WT / 70)^0.75` for a negative `WT`, and `inf` when `x` is `0` and `y` is negative, as in `(CRCL / 100)^THETA` for `CRCL = 0` and a negative `THETA`. A non-finite individual parameter makes the subject’s predictions `NaN`, and the fit reports the non-finite objective that results ([A non-finite objective](../warnings.llms.md#non-finite-objective)).

A missing covariate is `NaN` (see [`present(...)`](#present...-guarding-a-covariate-that-may-be-missing) below). `NaN` passes through arithmetic, `^`, `exp` and `logit`, so a missing covariate in any of them gives a `NaN` parameter. The two exceptions are `x ^ 0` and `1 ^ y`, which are `1` even when the other operand is `NaN`. The constructs below give a finite value instead, so a missing covariate under any of them gives a finite, wrong parameter and no error:

- `log` and `sqrt` floor it, to `-69.08` and `0`;
- `min(a, b)` and `max(a, b)` return `b` when `a` is `NaN`, so `min(CRCL / 100, 1.5)` is `1.5`. The order matters: they are `if (a <= b) a else b` and `if (a >= b) a else b`, so when `b` is the `NaN` they return it, and `min(1.5, CRCL / 100)` is `NaN`;
- `<`, `<=`, `>`, `>=` and `==` are false for `NaN`, and `!=` is true, so `if (CRCL > 60) 1.0 else 2.0` takes the `else` branch and is `2.0`.

**Coming from NONMEM.** NONMEM protects these operations only when asked: `$ABBR PROTECT` makes NM-TRAN replace `LOG`, `SQRT` and `EXP` with `PLOG`, `PSQRT` and `PEXP`, guard `/` with `PDZ`, and rewrite `B**E` as `PEXP(E*PLOG(B))`. ferx always guards `/`, `mod`, `log`, `sqrt` and `logit`, with the thresholds in the table above, and never guards `exp` or `^`. A translated model can therefore behave differently on a value outside the domain. Without `$ABBR PROTECT`, NONMEM guards neither `LOG` nor `SQRT`, while ferx returns `-69.08` and `0`. With it, `PEXP` limits the argument of an exponential to avoid an overflow, while ferx returns `inf`. A quantity that can leave its domain is safest guarded in the model itself, with `present(...)` or `max(...)`.

## Continuation Lines

A long expression may be split across several physical lines. Two spellings work, and both are unambiguous because no statement can *begin* with a binary operator: put the operator at the start of the continued line, or at the end of the line being continued.

    [individual_parameters]
      LEMAX = LEMAX0
              + log(OR_ABATA) * ABATA
              + log(OR_ADALI) * ADALI
              + ETA_EMAX

      KEL   = CL /
              V

This is the natural layout for an additive-on-logit covariate model — one covariate per line — which previously had to be collapsed onto a single line ([\#1030](https://github.com/FeRx-NLME/ferx-core/issues/1030)). A trailing `=` continues too, so `LEMAX =` on its own line followed by an indented expression is accepted. The same applies in `[odes]`, `[scaling]`, `[derived]`, and `[initial_conditions]`; newlines *inside* `(...)` or `[...]` have always been ignored and still are.

## Conditional Logic (`if` / `else`)

Two forms are supported and may be combined freely.

### Block form

    [individual_parameters]
      if (WT > 70) {
        CL = TVCL * (WT / 70)^0.75 * exp(ETA_CL)
      } else if (SEX == 1) {
        CL = TVCL * 1.2 * exp(ETA_CL)
      } else {
        CL = TVCL * exp(ETA_CL)
      }
      V = TVV * exp(ETA_V)

The block form is appropriate when the body contains multiple statements or when several alternative branches are needed. Conditions support comparison operators (`<`, `<=`, `>`, `>=`, `==`, `!=`) and logical operators (`&&`, `||`, `!`); parentheses group sub-conditions.

#### A name must be assigned on every path before it is read

A name assigned inside an `if` that has no `else`, or in only some of its branches, has no value on a record where no branch assigning it runs. Reading such a name is a parse error (#1857). This covers a read by a later statement or `if` condition in the block, a read by any other block (`pk(...)`, `[odes]`, `[scaling]`, a `[structural_model]` readout, `[error_model]`, `[derived]`, an endpoint block, and so on), and the dose attributes the engine applies without a textual reference (`F`, `ALAG`/`LAGTIME`, `F1`, `ALAG1`, `D1`, `R1`):

    [individual_parameters]
      if (STUDY > 1) {
        E0 = TVE0 + ETA_E0        # error if anything reads E0: STUDY = 1 has no E0
      }

Give it a value on every path. Either assign a default before the `if`, or add an `else`:

    [individual_parameters]
      E0 = 0                      # the default when the branch is not taken
      if (STUDY > 1) {
        E0 = TVE0 + ETA_E0
      }

For a dose attribute, use the engine’s own default: `F = 1` (or `F1 = 1`), `ALAG = 0`. A default of `F = 0` would give the skipped records no dose at all.

A name used only inside the branch that assigns it (a helper for another assignment in that branch) is still fine. The check is lexical: a branch-only helper that shares its name (case-insensitively) with an identifier on the right-hand side of `=` in another block is refused too, even if that identifier means something else there. Rename the helper in that case. What is left of `=` does not count, because it is written, not read: a key (`rate`, `shape`, `obs_scale`), `d/dt(central)`, `init(central)`, or `transition A -> B`. The fixed words a key accepts as its value do not count either: in the endpoint blocks `family = weibull`, `type`, `clock`, `link` and the `states` labels (#1902); in `[adaptive_dosing]` the `every`, `from` and `to` of `at`, the words of `route` and `with_assay_error = true`/`false`; and in `[covariate_nn]` the `activation` and `output` names (#1905). So a helper named `RATE`, `SHAPE`, `WEIBULL`, `EVERY` or `TANH` is fine. Any other name on such a line still counts, as does every name in `observe` or in `inputs`. A line that is not of that `target = expr` shape, such as a `pk one_cpt_oral(cl=CL, …)` call or `DV ~ …`, counts whole, its keys and function names included, so a helper named `PK` or `ONE_CPT_ORAL` is still refused.

**Translating from NONMEM.** NM-TRAN accepts `IF (...) E0 = ...` without an `ELSE`, but what the variable holds when the condition fails depends on the variable:

- If it depends on an `ETA`, NONMEM sets it to 0 and prints WARNING 3. `E0 = 0` before the `if` reproduces that.
- If it does not depend on an `ETA`, NONMEM keeps the value from the previous evaluation. That can come from another subject, and it can differ between the `PRED` and `IPRED` passes of the same record. ferx evaluates subjects independently, so there is no equivalent. Write the value you intend explicitly.

The common NONMEM pattern of one `IF` per category with no `ELSE` is refused too, even when the categories cover every subject in the data:

    [individual_parameters]
      if (SEX == 0) {
        TVCLS = TVCL
      }
      if (SEX == 1) {
        TVCLS = TVCL * THETA_SEX
      }
      CL = TVCLS * exp(ETA_CL)    # error: TVCLS is unassigned when SEX is neither 0 nor 1

The check cannot know which values `SEX` takes, so rewrite the pattern as one `if`/`else if`/`else` chain, or assign a default before the first `if`.

### Inline (ternary) form

    [individual_parameters]
      CL = if (SEX == 1) TVCL * 1.5 else TVCL
      V  = TVV  * exp(ETA_V)

The inline form produces a value and can appear anywhere an expression is allowed. Both `then` and `else` branches are required.

### `present(...)` — guarding a covariate that may be missing

A missing covariate value (blank, `.`, `NA` in the data) is carried as `NaN`. `present(X)` is true whenever `X` is not missing:

    [individual_parameters]
      CL = TVCL * (if (present(CRCL)) (CRCL / 100)^THETA_CRCL else 1.0) * exp(ETA_CL)

Guard any covariate that can be missing. Without the guard the factor above is `NaN` on a row with no `CRCL`, because `NaN / 100` is `NaN` and so is its power. That subject’s predictions are then `NaN`, the objective is non-finite, and the fit is reported as not converged.

The same factor written through `log` gives no such signal. `exp(0.75 * log(CRCL / 100))` is `3.2e-23` on a row with no `CRCL`, because `log` floors the `NaN` to `1e-30` (see [Values outside an operation’s domain](#values-outside-an-operations-domain)). The fit runs to the end with that subject’s `CL` at almost zero. The data reader’s warning that `CRCL` has no value for the subject is then the only sign of it, since the objective stays finite.

`present(...)` takes any expression (`present(WT * 2)`), negates (`!present(WT)`) and combines (`present(WT) && WT > 100`) like any other condition. It is equivalent to the older idiom `X == X`, which works for the same reason (`NaN` compares false against itself) but reads like a typo.

It is a *condition*, not a value-returning function, so `TVCL * present(WT)` is not valid — deliberately: as arithmetic it would produce exactly the silently zeroed parameter the guard exists to prevent. A covariate column actually named `present` is unaffected; the name is only special immediately followed by `(` at the head of a condition.

The [`[covariate_model]`](../model-file/covariate-model.llms.md) block emits this guard around every factor it generates.

### Time-dependent parameters

`TIME` and `time` are built-ins, not dataset covariates. They evaluate to the current PK event time when ferx evaluates `[individual_parameters]`: dose records, observations, and EVID=2 parameter-update records each see their own event time. This supports NONMEM-style `$PK` switches such as:

    [individual_parameters]
      if (TIME > 45) {
        CL = TVCL_LATE * exp(ETA_CL)
      } else {
        CL = TVCL * exp(ETA_CL)
      }
      V = TVV * exp(ETA_V)

For analytical models, using `TIME`/`time` routes the subject through the same event-driven parameter-switching path used for time-varying covariates. This matches the NONMEM `$PK IF (TIME.GT.45) ...` event-time convention: `$PK` is re-evaluated at each event, and the analytical amount is advanced across each inter-event interval with the parameters in effect at the interval’s end event.

Each record reads its `TIME` as written in the data file, as NONMEM’s `$PK` does ([\#1969](https://github.com/FeRx-NLME/ferx-core/issues/1969)). Two cases make this differ from the clock ferx integrates on. A trough or `EVID=2` row listed before a co-timed dose is ordered one ULP earlier ([Data format](../data-format.llms.md)). In a period that an `EVID=3`/`EVID=4` reset starts by restarting `TIME`, ferx shifts the records past the previous period, and each record there still reads the `TIME` written for it. So `if (TIME >= 24)` switches at 24 within every period, and a dose’s `F` or lag, or an `init(...)` re-seeded at the reset row, reads that row’s own written `TIME`. Before \#1969 the parameters of a restarted period read the shifted clock. **Results change for a model that reads `TIME` in `[individual_parameters]` on such data.** On a two-period fixture the old objective was 9800 units off NONMEM’s; it now agrees to 2e-8 (Linux). `TIME` inside `[odes]` still reads the integrator’s clock, which is the shifted one in a restarted period.

#### Numerical check against NONMEM

A one-compartment IV bolus (dose 100 at `t = 0`, `V = 10`) with a `CL` switch at `TIME = 10` from `CL_E = 1` to `CL_L = 5`, observed at `t = 5` and `t = 20`:

    [individual_parameters]
      if (TIME > 10) { CL = CL_L } else { CL = CL_E }
      V = V

| Obs `TIME` | Active `CL` advance | ferx `PRED` | NONMEM `$PK IF(TIME.GT.10)` |
|---:|----|---:|---:|
| 5 | `CL_E` over `[0, 5]` | `10·e^(−0.5)` = 6.065307 | 6.065307 |
| 20 | `CL_E` `[0,5]` then `CL_L` `[5,20]` | `10·e^(−8.0)` = 0.003355 | 0.003355 |

The `t = 20` prediction is **not** `10·e^(−2) ≈ 1.35` (what a frozen `TIME = 0` would give, since the switch would never fire) and **not** `10·e^(−10)` (what a single `CL_L` applied over the whole history would give): the value `10·e^(−8)` is the event-driven result NONMEM produces, where `CL_L` governs only the `[5, 20]` advance. This equivalence is locked by `tests/time_origin.rs::time_builtin_cl_switch_matches_nonmem_event_time_semantics`; the same `TIME` event clock drives ODE right-hand sides (`tests/time_origin.rs::ode_time_builtin_*`) and `[derived]` columns (`tests/derived_output.rs::derived_time_builtin_echoes_per_observation_time`).

The same event clock drives the hazard pass of an **ODE-accumulated (drug-driven) hazard**: a parameter that reads `TIME` and is integrated by the `[odes]` RHS or an `init(...)` seed of a joint PK-TTE model is read at every record there too ([\#1920](https://github.com/FeRx-NLME/ferx-core/issues/1920)); see [TTE models](../estimation/tte.llms.md#time-dependent-disposition). A `TIME`-reading dose quantity (`MTT`, `ALAG1`, …) is read at its own dose record.

#### Analytic gradient & SE check against NONMEM (#486)

On closed-form (non-IOV) 1-/2-/3-cpt models, a `TIME`-switched structural parameter gets the **exact analytic FOCE/FOCEI gradient** (the per-event time is threaded into the same event-driven sensitivity walk used for time-varying covariates), not finite differences — so the optimiser, its standard errors, and NONMEM’s `METHOD=1 INTER` agree. Fitting a 60-subject 1-cpt IV bolus simulated with a CL switch at `TIME = 45` (`IF (TIME.GT.45) CL = TVCL_LATE …`):

| Parameter   |      ferx (analytic) | NONMEM `METHOD=1 INTER` |
|-------------|---------------------:|------------------------:|
| OFV         |            −3737.394 |               −3737.394 |
| `TVCL`      |   2.1029 (SE 0.0733) |      2.1029 (SE 0.0736) |
| `TVCL_LATE` |   1.0457 (SE 0.0381) |      1.0456 (SE 0.0383) |
| `TVV`       |    53.107 (SE 1.364) |       53.108 (SE 1.364) |
| ω²(CL)      | 0.07212 (SE 0.01343) |    0.07212 (SE 0.01344) |
| ω²(V)       | 0.03458 (SE 0.00692) |    0.03458 (SE 0.00692) |
| `PROP_ERR`  | 0.10274 (SE 0.00299) |    0.10274 (SE 0.00299) |

The same dataset fit with an **ODE** version of the model (`ode(states=[central])` with `d/dt(central) = -(CL/V)·central` and a Form-C `[scaling] y = central/V` readout) reproduces the fit under its own analytic gradient — OFV −3737.395, `TVCL` 2.1029, `TVCL_LATE` 1.0457, `TVV` 53.107, identical SEs — confirming the ODE route threads the per-event `TIME` the same way (the ~0.002 OFV difference is ODE-integrator vs NONMEM’s analytic ADVAN1).

Estimates match to 4–5 significant figures and standard errors to ~0.3%. The analytic gradient itself is pinned against central finite differences of the production predictor across every supported route: `time_builtin_provider_matches_fd_of_production` (closed-form non-IOV, 1-/2-cpt IV switch and 1-cpt oral), `iov_time_builtin_provider_matches_fd_of_predict_iov` (closed-form IOV, stacked `[η_bsv, κ]`), and `ode_time_builtin_provider_matches_fd_of_production` (non-IOV ODE), and `ode_iov_time_builtin_provider_matches_fd_of_predict_iov` (ODE IOV) — including in combination with an η-dependent `ExpressionScale` obs_scale (the event-driven walk now applies the scale quotient post-walk, per observation since \#3248). A direct `pk(...=TIME)` structural mapping is served analytically too: the parser desugars the mapped slot into a hidden individual parameter (`__ferx_pktime_*`), so it is exactly the explicit `[individual_parameters]` form and rides the same per-event walk (`time_builtin_direct_pk_mapping_matches_fd_of_production`, `time_builtin_direct_pk_mapping_equivalent_to_explicit_indiv_param`).

### Interaction with mu-referencing

When the assignment to a parameter is wrapped in an `if` block, the `(ETA → THETA)` relationship is no longer unconditional, so ferx skips mu-reference detection for that parameter. Unconditional assignments in the same block continue to be detected normally.

> **Tip:** if you want mu-referencing for a covariate-adjusted parameter, keep the assignment unconditional and bury the conditional inside the covariate term (e.g. `CL = TVCL * (if (WT > 70) (WT / 70)^0.75 else 1.0) * exp(ETA_CL)`).

## Common Parameterizations

### Exponential (log-normal) random effects

The standard approach for PK parameters that must be positive:

    [individual_parameters]
      CL = TVCL * exp(ETA_CL)
      V  = TVV  * exp(ETA_V)
      KA = TVKA * exp(ETA_KA)

### Switching a random effect off: `omega ~ 0 FIX`

Declaring a variance of zero, fixed, switches the random effect off:

    [parameters]
      omega ETA_CL ~ 0.0 FIX
      omega ETA_V  ~ 0.09

As in NONMEM, where `$OMEGA 0 FIX` holds an η at 0, ferx **removes such a placeholder η from the model** (#3150): `ETA_CL` reads as `0` in `[individual_parameters]`, `[odes]`, `[scaling]` and `[derived]`, and the model is the one written without it, so the fit and its objective are those of that model, bit for bit, and cost what it costs. (A term `+ ETA_CL`, `- ETA_CL` or `ETA_CL +` is deleted from its sum; in any other spelling, such as `ETA_CL * k`, the η reads as `0`, the same value, but mu-referencing is read from the text and can differ.) Before, the placeholder stayed a full dimension of every subject’s inner problem at a variance of `1e-8`, which made a fit with six of them 2.5 times slower and moved the OFV by a few units in the sixth decimal. A `block_omega` whose entries are all `0` and `FIX` goes the same way. The model carries one `W_ZERO_FIX_ETA_DROPPED` note naming what was removed. From Rust, `ferx_core::parser::model_parser::zero_fix_drops` returns the removed η and κ names, and answers even for a file that fails to parse after its blocks are read; an unknown block is still an error (#3583).

What follows from the removal:

- **No row for it** in Ω, in the EBEs, in the shrinkage tables or in an `sdtab` η column. Write the η as a placeholder only when you want it out of the model.
- **An input sized for the declared shape is refused.** A supplied Ω of the declared size (`E_PARAM_SHAPE`), or per-subject η that name the removed η (`E_SUPPLIED_ETAS`), is refused, and the refusal quotes the note that names it. Give Ω and η for the remaining random effects.
- **Seeded stochastic methods** (`saem`, `imp`, `impmap`, `bayes`, `vi`) and simulation draw a different stream, since it follows the η count.

A zero-`FIX` `kappa` (or an all-zero `FIX` `block_kappa`) goes the same way (#3201): NONMEM holds a zero-`FIX` IOV block at 0 too, and a κ is carried once per occasion, so it costs more than an η. An η read by an endpoint block (`[binary_model]`, `[event_model]`, `[count_model]`, `[markov_model]`, unnamed or named) is removed too: those blocks read it as a plain value. Only their expressions are rewritten; a key’s metadata (`family = exponential`, `states = [...]`) is left as written, whatever word it spells.

A placeholder **stays** when anything else reads it: `iiv_on_ruv = NAME`, a `[mixture]` per-class override, `frem_predictions`, `[eta_shape]`, a second line of `[parameters]` that mentions it, or a `prior(...)` on its own line (refused, as a prior on any fixed parameter is). No κ is removed when that would leave the model with no κ. (A nested `level` whose only κ goes is left with none, which is allowed.)

When **every** η is a placeholder, all of them go when the file’s own `method` chain is `foce`, `focei` or `laplace` (the default is `focei`): the model is then a fixed-effects model, as if written without them (#3381), and the note says no random effect is left. Under any other method none goes: `saem`, `imp`, `impmap` and `bayes` refuse a model with no random effect, `gn` is start-sensitive on one (`W_GN_NO_RANDOM_EFFECTS`), and `gn_hybrid` and `vi` keep the placeholders as they did before. A model that also declares a `kappa`, or a `[mixture]`, keeps its η placeholders. A method set at call time (`settings = list(method = "saem")` in R) on a model that lost them is refused (`E_SAEM_NO_RANDOM_EFFECTS` / `E_METHOD_NO_RANDOM_EFFECTS`), naming the placeholders, where before it ran with them at `1e-8`: declare an estimated omega for it. A placeholder that stays behaves as below.

In a **simulation** (`simulate`, VPC, `simulate_adaptive`, the NPDE reference distribution) a zero `omega` or `kappa` that stays draws exactly `ETA_CL = 0` for every subject, as NONMEM’s `$SIMULATION` does with `$OMEGA 0 FIX`. The other random effects draw from exactly their declared variances (here 0.09). This also holds when you simulate from a fit, where the fitted Ω stores the `FIX`-ed zero as `1e-8`: the model’s declaration identifies it. A variance you supply yourself for that `ETA` (anything above `2e-8`) is honoured, not replaced by the declared zero. Before \#1605 the zero was drawn with a standard deviation of `1e-4`, and `1e-8` was added to every other variance.

A simulation-only run also reads a zero without `FIX` (`omega ETA_CL ~ 0.0`) as switched off. NONMEM rejects a bare `$OMEGA 0` (NM-TRAN error 76), and ferx rejects it in a **fit**, because a free zero variance sits on the estimation rail (`E_OMEGA_INIT_AT_RAIL`, see the [parameters page](../model-file/parameters.llms.md)). Write `FIX` whenever the model will also be fitted.

During a fit, a placeholder that stays is held at `1e-8` internally so that Ω stays invertible. That floor is on its own diagonal only: the other random effects keep exactly the variances you declared (before \#3150 every diagonal of Ω carried the `1e-8`).

### Allometric scaling with covariates

    [individual_parameters]
      CL = TVCL * (WT/70)^0.75 * exp(ETA_CL)
      V  = TVV  * (WT/70)^1.0  * exp(ETA_V)

### Estimated covariate effects

Use additional theta parameters for covariate coefficients:

    [parameters]
      theta TVCL(0.134, 0.001, 10.0)
      theta THETA_WT(0.75, 0.01, 2.0)
      theta THETA_CRCL(0.5, 0.01, 2.0)

    [individual_parameters]
      CL = TVCL * (WT/70)^THETA_WT * (CRCL/100)^THETA_CRCL * exp(ETA_CL)

### Logit-normal bioavailability

Use `inv_logit(logit(THETA_F) + ETA_F)` to constrain bioavailability to (0, 1). The starting value for `THETA_F` is set **directly on the (0, 1) scale** — whatever fraction you specify is what the optimiser uses as the typical F:

    [parameters]
      theta THETA_F(0.70, 0.001, 0.999)  # typical bioavailability = 70%
      omega ETA_F ~ 0.10                 # BSV on the logit scale

    [individual_parameters]
      F = inv_logit(logit(THETA_F) + ETA_F)

- When `ETA_F = 0`, `F_i = THETA_F` exactly (the logit and inv_logit cancel).
- `ETA_F` shifts each individual’s F on the logit scale, symmetrically around the typical value.
- The estimated `THETA_F` in the output is directly interpretable as the typical bioavailability.
- `omega ETA_F` is variance on the **logit scale** — not the variance of F itself.

The alternative form `inv_logit(THETA_F + ETA_F)` is also supported, where `THETA_F` is on the logit scale (e.g., `logit(0.70) ≈ 0.847`). This is less readable but may be useful when comparing with NONMEM models — and, as the next section explains, it is the form whose typical value SAEM / IMP can update in closed form.

## Automatic MU-referencing

When a line matches one of the patterns

    PARAM = THETA * exp(ETA)              # multiplicative / log-normal
    PARAM = THETA * <anything> * exp(ETA) # multiplicative with covariate terms
    PARAM = exp(log(THETA) + ETA)         # canonical MU form
    PARAM = THETA + ETA                   # additive
    PARAM = inv_logit(THETA + ETA)        # logit-normal, THETA on the logit scale
    PARAM = inv_logit(logit(THETA) + ETA) # logit-normal, THETA on the (0,1) scale
    PARAM = 1/(1 + exp(-(THETA + ETA)))   # the same, written out by hand

ferx records the `(ETA → THETA)` mapping and uses it to re-centre the inner-loop ETA search at each outer iteration — reproducing NONMEM / nlmixr2’s MU-referencing behaviour without requiring you to write an explicit `MU_i` line. See the [FAQ](../faq.llms.md#do-i-need-to-use-mu-referencing-in-my-model-definitions-like-in-nonmem-nlmixr2) for details on which patterns are and are not detected, and for the `mu_referencing = false` escape hatch.

### Typical values on their own line, and explicit `MU_` variables

Detection also sees through a local variable that is defined earlier in the block, as long as that variable is assigned exactly once (never inside an `if`) and does not itself contain an ETA. So both of these are recognised, and give the same `(ETA_CL → TVCL)` mapping as the one-line forms above:

    [individual_parameters]
      # typical value on its own line
      TVCL = THETA_CL * (WT/70)^0.75
      CL   = TVCL * exp(ETA_CL)

      # NONMEM-style explicit MU_ syntax
      MU_1 = log(THETA_V)
      V    = exp(MU_1 + ETA_V)

An additive typical value may also share its line with other terms. Since [\#2544](https://github.com/FeRx-NLME/ferx-core/issues/2544) a sum of one bare theta, one eta, and terms that read neither is the same `(ETA_E0 → TVE0)` mapping as `E0 = TVE0 + ETA_E0`:

      BASE = TVE0 + PLACEBO + ETA_E0 + KAPPA_ARM   # same as E0 = TVE0 + ETA_E0, BASE = E0 + PLACEBO + KAPPA_ARM

The other terms may read kappas, covariates and other thetas (`B * FLARE`). Not recognised:

- a second eta in the sum, or the eta inside a term (`0.5 * ETA_E0`);
- the theta in a term as well (`TVE0 + 0 * TVE0`), directly or through a local;
- a theta that is not bare (`2 * TVE0 + ...`): give the typical value a theta of its own;
- a term reading a local the detection cannot resolve (assigned twice, in an `if`, or holding an eta);
- a theta or eta that reaches the model by another route: another block names it, or another individual parameter that the model reads does. This holds for the two-term `E0 = TVE0 + ETA_E0` too, and splitting the line does not change it.

### Logit-normal parameters and the EM estimators

SAEM and IMP/IMPMAP update a mu-referenced typical value with the closed-form EM step `mu += gamma * mean(eta)`, which is much better conditioned than the numeric M-step. That step is applied on the scale the optimiser packs the theta on, so it is used only when the packed scale *is* the mu scale:

| Form | mu scale | Closed-form EM step |
|----|----|----|
| `THETA * exp(ETA)` | `log(THETA)` | yes — `THETA` is log-packed (lower bound ≥ 0) |
| `inv_logit(THETA + ETA)` | `THETA` | yes — a logit-scale `THETA` has a negative lower bound, so it is packed as-is |
| `inv_logit(logit(THETA) + ETA)` | `logit(THETA)` | no — falls back to the numeric M-step |
| `THETA + ETA` | `THETA` | SAEM: yes, on the natural scale whatever the packing ([\#2540](https://github.com/FeRx-NLME/ferx-core/issues/2540)); IMP/IMPMAP: no |

Both logit forms are correct and both are mu-referenced; the difference is only which one gets the faster, better-behaved M-step. For a bounded parameter that is estimated with SAEM or IMP — especially in a model that also has IIV on the residual error, where the numeric M-step sees noisy conditional samples — prefer

    theta LOGIT_F(-0.477, -10.0, 10.0)   # declared on the logit scale

    F = inv_logit(LOGIT_F + ETA_F)       # or 1/(1 + exp(-(LOGIT_F + ETA_F)))

and convert back with `inv_logit(LOGIT_F)` when reporting.

### Covariate models that read several thetas

A typical value built from two or more thetas has no single anchor theta:

    CL = (TVCL + (CRCL - 90) * TH_CRCL) * exp(ETA_CL)   # additive covariate
    CL = TVCL * (WT / 70) ^ TH_WT * exp(ETA_CL)           # estimated allometric exponent
    CL = TVCL * exp(TH_AGE * (AGE - 40)) * exp(ETA_CL)    # exponential covariate
    F  = inv_logit(LOGIT_F + TH_SEX * SEX + ETA_F)        # logit-scale covariate

Since [\#619](https://github.com/FeRx-NLME/ferx-core/issues/619) the parser records each of these as a **covariate mu-reference** — the whole eta-free typical value, all the thetas it reads, and the link (`log` for the `* exp(ETA)` and `exp(log(A) + ETA)` spellings, logit for `inv_logit(A + ETA)`). SAEM and IMP/IMPMAP then re-fit those thetas jointly to the population of individual values every iteration, the way NONMEM does for a MU written as a function of several thetas (`MU_1 = LOG(THETA(1) + (CRCL-90)*THETA(2))`), instead of leaving the slope on the eta-frozen numerical M-step where it used to drift. Local definitions are seen through (`TVCL = THETA_CL + TH_CRCL * (CRCL - 90)` then `CL = TVCL * exp(ETA_CL)`), as long as the intermediate is assigned once and carries no eta.

Since [\#1422](https://github.com/FeRx-NLME/ferx-core/issues/1422) a covariate local that an `if` / `else` assigns in **every** arm is seen through as well, and so is a two-argument `min` / `max` of a local — the usual way a renal-function covariate is written:

    if (AGE >= 17) {
      CRCLR = (((140 - AGE) * WT) / (72 * SCR)) * 0.85 ^ (1 - SEX)
    } else {
      CRCLR = 0.413 * HT / SCR
    }
    CRCLM = min(CRCLR, 120)
    CL = TVCL * (FFM / 25) ^ 0.75 * (CRCLM / 100) ^ CL_CRCL * exp(ETA_CL)

`CL_CRCL` joins `TVCL` in the covariate mu-reference, as `THETA(7)*LOG(CRCLM/100)` sits inside `MU_1` in the NONMEM control stream. The local qualifies when the `if` has an `else`, each arm assigns it once at the arm’s own level, nothing outside the `if` assigns it, and the arms and conditions read only data, literals and locals defined above the `if` — no theta, eta or `TIME`.

The single-anchor forms above are unaffected: a value with exactly one theta keeps its plain mu-reference, and a form that also matches one (the allometric power, whose anchor is `TVCL`) keeps it alongside the covariate mu-reference for the inner-loop centring and reporting. FOCE/FOCEI/Laplace fits do not change. Not recorded: a value that reads `TIME` or `MIXNUM`, a second eta, an NN output or θ level block, or a local variable an `if` assigns in only some of its arms, also assigns outside the `if`, or computes from a theta — those stay on the numerical M-step, and the SAEM warning still names them.

A theta the rest of the model also reads (`CL = (TVCL + TH_X*WT) * exp(ETA_CL)` next to `V = TVV + TH_X`) is still estimated by the group, but the M-step keeps the observation term: preserving the individual `CL` does not pin `V`, so the data are not independent of `TH_X`. ferx detects this and names the theta in a fit warning; the only cost is a slower M-step.

Two covariate mu-references can read the **same** estimated theta — the shared allometric exponent of `examples/two_cpt_oral_cov.ferx`:

    CL = TVCL * (WT / 70) ^ THETA_WT * (CRCL / 100) ^ THETA_CRCL * exp(ETA_CL)
    V1 = TVV1 * (WT / 70) ^ THETA_WT * exp(ETA_V1)

Since [\#1620](https://github.com/FeRx-NLME/ferx-core/issues/1620) such typical values form **one** group: SAEM and IMP/IMPMAP re-fit all of their thetas in a single M-step and re-centre both etas, and the fit says so in a warning naming the etas and the shared theta. Here `THETA_WT` is read by nothing but the two typical values, so the group still takes the fast exact M-step. Two typical values that share only a `FIX`ed theta stay separate. A covariate mu-reference that reads another eta’s single-theta anchor (`V1 = TVV2 * TH_R * (WT/70)^THETA_WT_V1 * exp(ETA_V1)` next to `V2 = TVV2 * exp(ETA_V2)`) takes that anchor into its group in the same way ([\#1630](https://github.com/FeRx-NLME/ferx-core/issues/1630)). See the SAEM page for the [M-step](../estimation/saem.llms.md#saem-mstep-covariate-mu-ref) and its validation against NONMEM.

## How an ETA row is labelled

The patterns above decide MU-referencing. How an ETA’s variance is **reported** — `CV%`, `SD`, or neither (see [the fit output](../output.llms.md)) — is a separate, wider rule (#1656), read along the whole path from the ETA up to the parameter (#1714). Through `+` and `-` only, the ETA is additive. `inv_logit` makes it logit. `exp(...)` makes it log-normal **only if every operation between that `exp` and the parameter is a `*` or `/`**, so that the log of the parameter is the ETA plus terms free of it. Any other operation — `*`, `/`, `^` or a function below the `exp`, or `^`, `+`, `-`, a function or a second `exp` above it — makes it custom, because the printed `CV%` would not be the CV of the parameter. A unary minus is a sign, which no CV depends on, so it keeps the label anywhere on the path (#1724). So an ETA stays additive however many terms sit beside it, and log-normal however many factors multiply it:

| Expression | ETA reported as |
|----|----|
| `TVV + ETA_V` | additive, `SD` |
| `TVE0 + B_FLARE * FLARE + ETA_E0` | additive, `SD` |
| `TVE0 + PLACEBO[STUDY] + ETA_E0 + KAPPA_ARM` | additive, `SD` |
| `inv_logit(TH + TH_WT * WT + ETA)` | logit, `SD = …, logit scale` |
| `TVCL * exp(ETA_CL + ETA_X)` | log-normal, `CV%`, for both |
| `TVV * exp(ETA_V) * (WT / 70)^0.75`, `TVV / exp(ETA_V)` | log-normal, `CV%` |
| `-TVV * exp(ETA_V)`, `TVV * -exp(ETA_V)`, `TVV * exp(-ETA_V)` | log-normal, `CV%` |
| `TVV + ETA_V * WT` | custom, no CV% or SD |
| `TVV * exp(ETA_V)^2`, `TVV * exp(ETA_V)^TH` | custom, no CV% or SD |
| `TVV * exp(ETA_V) + TH`, `TVV / (1 + exp(ETA_V))` | custom, no CV% or SD |
| `sqrt(TVV^2 * exp(ETA_V))`, `TVV * exp(exp(ETA_V))` | custom, no CV% or SD |

An ETA that reaches the top of an intermediate variable is followed to where that variable is used, exactly as a kappa is (see [How a kappa row is labelled](../model-file/iov.llms.md#how-a-kappa-row-is-labelled)): with `ECL = ETA_CL` and `CL = TVCL * exp(ECL)`, `ETA_CL` is log-normal. The walk stops at a variable a block reads as a parameter — `[structural_model]`, `[odes]`, a `[scaling]` readout, `[initial_conditions]` or an endpoint block — and continues past one that only `[derived]` reports. So `V = TVV + ETA_V` is additive when the model reads `V`, but custom when only `K10 = CL / V` does. The row is still listed under the variable the ETA is assigned in (`ECL`). A log-normal path is followed the same way: with `EV = exp(ETA_V)`, a later `V = TVV * EV` keeps `ETA_V` log-normal, while `V = TVV * EV^TH` or `VI = TVV * exp(ETA_V)` read as `V = VI + TH` makes it custom.

A block reads a variable’s **last** value, so a reassignment is followed before the walk stops (#1673): after `CL = TVCL + ETA_CL`, a later `CL = CL * TVV` makes `ETA_CL` custom, as `CL = (TVCL + ETA_CL) * TVV` on one line is, while `CL = CL + TH` keeps it additive and `CL = exp(CL)` makes it log-normal. Likewise after `V = TVV * exp(ETA_V)`, `V = V * 2` keeps `ETA_V` log-normal and `V = V^0.5` makes it custom. A reassignment inside an `if` leaves the earlier value in use on the other path, so the two scales must agree. A statement only sees the value in force where it sits: a line before the assignment, a line after a reassignment that replaces it, or one in the other branch of an `if` does not change the label.

**A hand-written Box-Cox ETA is custom.** The Box-Cox transform `ETAT = (exp(ETA_V)^LAMBDA - 1) / LAMBDA`, used as `V = TVV * exp(ETAT)`, puts a `^` above the inner `exp`, so `ETA_V` gets no `CV%` (before \#1714 it printed `100·√ω`, which is not the CV of `V`: at `ω = 0.1` the printed 31.6 against a true 30.1 / 36.2 / 44.8 at `λ = −1 / +0.5 / +1`). Do not start or fix `LAMBDA` at exactly 0: the transform is then `0 / 0`, which ferx evaluates as 0, so `ETAT` carries no variability at all rather than tending to `ETA_V`. Start it slightly away from zero, e.g. 0.01 — the initial λ Pharmpy’s `transform_etas_boxcox` declares (bounds −3 to 3) — or use the built-in `boxcox(ETA_V, LAMBDA)`, which is exact through `λ = 0` (see [Random-effect shapes](../model-file/eta-shape.llms.md), \#1716). It is labelled custom too: its row gives quantiles of the shaped effect, but no `CV%`.

### An ETA that enters its scale twice

Every label assumes the ETA enters its scale **once**: `log V = log TVV + η` for log-normal, `V = TVV + η` for additive. An ETA that enters twice in one evaluation is `2·η` there, and `log V = log TVV + 2·η` has CV `√(e^{4ω} − 1)` (70.1% at ω = 0.1), not the `100·√ω` (31.6%) a log-normal label prints. So it is custom, however it is spelled: two `exp` factors, `exp(ETA_V + ETA_V)`, an intermediate read twice (`ECL = ETA_CL`, `CL = TVCL * exp(ECL) * exp(ECL)`), an `exp` intermediate multiplied in twice (`EV = exp(ETA_V)`, `V = TVV * EV * EV`), or a later line that adds it again (`CL = TVCL + ETA_CL`, then `CL = CL + ETA_CL`) (#1724).

ferx checks this on what the model computes rather than on how it is written: it evaluates `∂P/∂η` exactly at a few fixed points and withdraws the label (and the linked θ) when the coefficient on the label’s scale — `∂P/∂η`, `∂log P/∂η` or `∂logit P/∂η` — is the same at every point but not ±1. A coefficient that varies is left to the rule above. An ETA row is checked on its own parameter when a block reads it, otherwise on every parameter it reaches. A variable assigned inside an `if` statement is not checked, nor is anything computed from it: there the label comes from the rule above alone.

### Printing the OMEGA rows from a wrapper

A wrapper prints the same OMEGA rows through the engine’s own formatter, at print time (#1859), as it does the KAPPA rows. It builds a `ferx_core::io::output::OmegaRowsInput` from the fit’s `omega`, ETA names, FIX flags, `se_omega` (one SE per ETA, or the packed lower triangle of a block Ω), each ETA’s type resolved by name from `eta_param_info`, and the covariance status (`OmegaRowsInput::from_result` does this for a `FitResult`), then calls `format_omega_rows_from`. With `OmegaRowsOptions::default()` the rows are the console’s: a fixed ETA reads `[FIX]` with `SE = ---`, and a covariance step that failed or fell back to SIR prints no `CV%` or `SD` on any row. Block-Ω correlations are not part of the rows; a wrapper reads them from `ferx_core::io::output::offdiag_corrs` (#2231), the walk the console’s `--- Correlations ---` block and `format_summary()` use. Given the matrix, its optional parameter-correlation matrix (`omega_param_corr`) and the names, it returns one `OffDiagCorr` per reported pair, in row-major lower-triangle order: every `(i, j)`, `j < i`, with `|cov| > 1e-15`, its names, covariance and correlation. `corr_source` says whether the correlation is the parameter-correlation entry (`ParamCorr`) or `cov / (√var_i · √var_j)` (`Fallback`, 0 when a variance is not positive), so the wrapper can label it. The same call over `omega_iov` and `omega_iov_param_corr` gives a `block_kappa`’s pairs.

Three options add what a wrapper’s print may want. They are off by default, so the CLI and `format_summary()` never print them:

| Option | Adds |
|----|----|
| `type_tag` | `[log-normal]`, `[additive]`, `[logit]` or `[custom]` after the name |
| `typical_value_spread` | inside the note, for an ETA linked to a θ (`TVV + ETA_V`, `inv_logit(TH + ETA)`): an additive ETA’s `+/-1 SD = [lo, hi] at TVV = …` (the θ minus and plus the SD), and a logit ETA’s `+/-1 SD = [lo, hi]` on the probability scale |
| `init_as_sd` | `[initial specified as SD]` after an ETA declared `omega NAME ~ X (sd)` |

An additive ETA’s spread is the range `[θ − SD, θ + SD]`, not a CV% (#3250). `SD/θ·100` grows without limit as the estimate nears 0, which a θ held at a lower bound of 0 does, and changes sign for a θ that may go negative, such as `theta TVE0(0, -50, 50)` in `E0 = TVE0 + ETA_E0` (an intercept or an offset). The range is finite and exact for every θ.

A logit ETA’s ±1 SD range is centred on the θ on the logit scale: the θ itself, or `logit(θ)` when the θ’s transform is `LogitProbability` (it is a probability). The spread goes wherever the note goes, so a failed covariance step drops it too. The view’s `eta_linked_thetas` carries each ETA’s θ name, estimate and transform, resolved by name like the types. An ETA whose uses link different θs has none.

### How a θ’s transform is reported

Each θ also carries a **transform** — `identity`, `log`, `logit` or `logit_probability` — in the fit result, the `.fitrx` file and the fit YAML. A wrapper back-transforms the estimate with it (ferx-r’s `estimate_natural`). It is read from every place the θ appears in `[individual_parameters]`, apart from the ETAs (#3624, \#3625):

| Every appearance of θ is | Transform | Examples |
|----|----|----|
| a `+` term of an `exp(...)` argument | `log` | `exp(TVCL + ETA_CL)`, `exp(TVCL) * exp(ETA_CL)`, ETA-free `exp(TVCL)`, `exp(TVCL + 0.75*log(WT/70) + ETA_CL)`, `exp(TVCL) * (WT/70)^0.75 * exp(ETA_CL)`, `exp(TVCL + boxcox(ETA_CL, L))` |
| a `+` term of an `inv_logit` / `expit` argument, or a `-` term of `X` in `1 / (1 + exp(X))` | `logit` | `inv_logit(TH + ETA)`, `inv_logit(TH + 0.1*WT + ETA)`, ETA-free `inv_logit(TH)`, `1 / (1 + exp(-(TH + ETA)))` |
| `logit(θ)` as a `+` or `-` term of such a logistic argument | `logit_probability` | `inv_logit(logit(TH) + ETA)`, `inv_logit(logit(TH) + 0.1*WT + ETA)` |
| anything else | `identity` | `TVCL * exp(ETA_CL)`, `exp(log(TVCL) + ETA_CL)`, `exp(2*TVCL)`, `exp(-TVCL)` |

A term is a top-level `+` operand, or the left side of a `-`. The right side of a `-` and a unary minus negate θ, so `exp(0.1*WT - TVCL)` is `identity` (its natural value would be `exp(-θ)`). What sits above the `exp` or `inv_logit` does not matter: `exp(TVCL) + ETA_CL`, `TVV / exp(TVCL)` and `exp(TVCL)^0.5` are all `log`. A θ that is also read anywhere else — raw (`V = TVV * TVCL`), in an `if` condition, or on another scale — is `identity`, since it has no single natural value. An intermediate counts as part of the argument when it is assigned once, outside any `if`, no other block reads it, and every use of it is itself a term of the argument: with `ECL = TVCL + ETA_CL` and `CL = exp(ECL)`, `TVCL` is `log`. A θ read only outside `[individual_parameters]` (a `[markov]` rate written `exp(LQ01)`) is not scanned and stays `identity`.

Only `logit_probability` changes an estimate: SIR, the uncertainty draws and Bayes keep such a θ inside (0, 1) ([SIR](../estimation/sir.llms.md)). `log` and `logit` are reported only; the estimates and the OFV do not depend on them.

## Covariate Detection

Any uppercase identifier in the expression that does not match a theta name, eta name, or built-in such as `TIME` is automatically treated as a covariate. The covariate value is read from the corresponding column in the data file.

For example, in `CL = TVCL * (WT/70)^0.75 * exp(ETA_CL)`: - `TVCL` matches a theta parameter - `ETA_CL` matches an omega parameter - `WT` matches neither, so it is treated as a covariate column

A covariate factor like the one above can also be declared as data in [`[covariate_model]`](../model-file/covariate-model.llms.md) — `CL ~ WT power(center = 70)` — which desugars into exactly this expression, with the theta declaration, the default bounds and a missing-value guard filled in. That form is worth reaching for when a covariate search or an agent will be rewriting the model.

### Forgetting an omega declaration

Because unmatched names fall through to covariates, deleting an `omega` line while leaving its `exp(ETA_…)` term in place turns that random effect into a covariate lookup. ferx catches this on the name’s shape: an unresolved identifier beginning `ETA` or `KAPPA` is reported as an undeclared random effect rather than a missing covariate.

    $ ferx check model.ferx --data data.csv
    error[E_ETA_NOT_DECLARED] parameters:1: Model references ETA_CL as a random effect
    but no `omega` / `kappa` declaration defines it. Declare the random effect in
    [parameters] (e.g. `omega ETA_CL ~ 0.09`), or — if this is meant to be a data
    column — add that column to the data file. A model with no random effects at all
    is valid (#989): to make it fixed-effects-only, drop the `exp(ETA_CL)` term as
    well as the omega line.
        help: declare `omega ETA_CL ~ <variance>`
    invalid: model — 1 error(s), 0 warning(s)

(The diagnostic is one line; it is wrapped here to fit the page.)

Without `--data` this is a warning rather than an error, since ferx cannot yet know whether the dataset carries such a column: reading a NONMEM-exported `ETA_CL` column as a genuine covariate is legitimate, and in that case the name resolves and nothing is reported.

To make a model deliberately fixed-effects-only, remove the `exp(ETA_…)` term as well as the `omega` line — see [no omega at all](../model-file/parameters.llms.md#no-omega-at-all-fixed-effects-only-naive-pooled-fits).

## PK Parameter Names

The parameter names on the left side of each assignment must map to recognized PK parameter names:

| Name | PK Parameter |
|----|----|
| `CL` | Clearance |
| `V` or `V1` | Volume of distribution (central compartment) |
| `Q` | Intercompartmental clearance |
| `V2` | Peripheral volume |
| `KA` | Absorption rate constant |
| `F` | Bioavailability (default 1.0 if omitted) |
| `LAGTIME` (alias: `ALAG`) | Dose/absorption lagtime (default 0.0 if omitted) — see [Lagtime](../model-file/lagtime.llms.md) |

`F` and `LAGTIME`/`ALAG` are the analytical engine’s single bioavailability and lag slots. A compartment-indexed `F{n}`/`ALAG{n}`/`LAGTIME{n}` name is an [ODE-model](../model-file/ode-models.llms.md) dose attribute; on an analytical `pk` model you may map such a name into the single slot (`pk(..., f=F1)`), but an *unmapped* `F{n}`/`ALAG{n}` is a parse error rather than a silent no-op ([\#725](https://github.com/FeRx-NLME/ferx-core/issues/725)).

> **IMPORTANT:**
>
> On an ODE model the engine consumes `F`, `LAGTIME`/`ALAG` and the indexed `F{n}`/`ALAG{n}`/`LAGTIME{n}` **at the dose event** — they never appear in a correct `[odes]` **RHS**, `[scaling]` readout, or `[adaptive_dosing] observe` signal. Declaring one *and* referencing it on the prediction path applies it twice and is rejected with `E_DOSE_ATTR_DOUBLE_USE` ([\#993](https://github.com/FeRx-NLME/ferx-core/issues/993)). If you need an ordinary parameter, rename it: the name is what routes it.
>
> An `init(...)` seed is **not** one of those surfaces, on either engine: an initial condition is not an absorbed dose, so the engine seeds it with the raw value and `init(central) = F * 100` applies `F` exactly once ([\#1046](https://github.com/FeRx-NLME/ferx-core/issues/1046)).
>
> The **analytical** engine applies the same rule, with one difference: there the `pk(...)` mapping — not the name — is what binds a parameter to the dose ([\#1004](https://github.com/FeRx-NLME/ferx-core/issues/1004)). A model that maps `pk(..., f=F)` or `lagtime=TLAG` and *also* reads that parameter in `[scaling]` or `[adaptive_dosing] observe` is rejected with the same code. So the remedy differs: **drop the mapping**, not the name — renaming a mapped parameter changes nothing, because the mapping follows it. A parameter merely *named* `F` that no `pk(...)` argument maps is an ordinary parameter on this engine and stays silent.
>
> `[initial_conditions]` is *not* one of those surfaces either — the analytical spelling of the same carve-out: the engine deposits the amount with `F = 1` and no lag, so `init(depot) = F * 500` applies `F` exactly once.
>
> This is a deliberate divergence from NONMEM, which computes the same doubled value without a diagnostic: `$PK` defining `F1` **and** `S2 = V/F1` (rather than the `CL/F`, `V/F` apparent-parameter convention, where `F1` is *not* separately defined) runs clean under ADVAN2 and returns predictions scaled by exactly `F1` — measured in `tests/dose_attr_double_use_nonmem_anchor.rs`.
>
> `D{n}`/`R{n}` (modeled infusion duration/rate) carry the same reservation, but the engine only consults them for a dose that codes `RATE=-2`/`-1`. That check therefore runs against the dataset, not the model file — see [Reading a dose attribute is an error, not a warning](../model-file/ode-models.llms.md#reading-a-dose-attribute-is-an-error-not-a-warning).
>
> Reporting is unaffected: referencing any of these from `[derived]` or `[output]` is post-solve tabulation, not a second application, and stays silent.

For ODE models, the parameter names are user-defined and passed as a flat vector to the ODE right-hand side function.
