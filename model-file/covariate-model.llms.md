# Covariate model

> **Maturity: experimental** — see [Feature Maturity](../maturity.llms.md) for what this means.

The optional `[covariate_model]` block declares covariate–parameter relationships as **structured data** instead of as free-text expressions inside [`[individual_parameters]`](../model-file/individual-parameters.llms.md).

It is **sugar**: each relation is rewritten into exactly the classical expression you would have written by hand, before anything else reads the model. Same OFV, same estimates, same gradients — the classical form stays fully supported and nothing about it changes.

    [covariates]
      WT   continuous
      CRCL continuous
      SEX  categorical(levels = [0, 1])

    [covariate_model]
      CL ~ WT   power(center = median)
      CL ~ CRCL linear(center = 100)
      V  ~ WT   power(center = 70, fix = 0.75)
      CL ~ SEX  categorical(ref = mode)

## Why declare them this way

Writing the factor out by hand is fine for one model. It is the wrong shape for a machine writing a hundred:

- **One line per relation, no cross-line dependencies.** A covariate search (PsN `scm`, `ferx_cov_screen()`, an agent) adds or drops a relation with a pure line insert/delete, and rewrites this block only — the rest of the file is invariant.
- **Nothing to hand-write.** The centering constant, the θ declaration with sensible bounds, and the missing-data guard all come from the form.
- **The relations come back on the result.** `FitResult.covariate_relations` (and a `covariate_model:` section in the fit YAML) states what covariate model ran, what each centring statistic resolved to, and each θ’s estimate and SE — so downstream tooling never parses a `.ferx` file to find out.

If you are writing one model by hand and prefer to see the expression, keep writing it classically. Both are first-class.

## Grammar

    PARAM ~ COV form(kwargs) [*|+] [=> THETA_NAME(init[, lower, upper][, level = L])[, ...]]

- `PARAM` — a top-level `[individual_parameters]` name.
- `COV` — a column declared in [`[covariates]`](../model-file/covariates.llms.md). Unlike the lenient classical path, which warns about an undeclared covariate and reads it anyway, **the declaration is required here**: the form and the levels are read off it, so guessing would make the generated θ vector depend on the dataset.
- `=> …` — optional. Left out, the θ is named `THETA_<PARAM>_<COV>` (with `_LO`/`_HI` for `hockey` and `_<LEVEL>` for both categorical forms) and takes the form’s default init and bounds. A `theta` of that name already declared in `[parameters]` takes precedence and is used as declared. `NAME(init)`, without bounds, keeps the form’s default bounds, one θ per name in the order the form generates them. This is how `ferx_update_model()` and a search’s seeding write a fitted coefficient back (#2864). On other data the init is only a start value: one outside the bounds that data gives the form is moved onto the nearer bound, with a warning (#3228). A categorical part may name its level, `NAME(init, level = 1)`, as the seeding does; it then goes to that level, not to its position, and a clause that names a level the data does not offer (or misses one) is refused by level. Drop the clause to take the form’s defaults on such data.
- `*` / `+` — optional, and the **last token before any `=>` clause**. `*` is the default: the effect is a factor on the parameter. `+` makes it a term added to the parameter instead — see [Multiplicative and additive effects](#multiplicative-and-additive-effects).

`fix = v` on any form pins the θ at `v` and declares it `FIX`. It pins the θ as written, and does not reinterpret it per form: the no-effect value is `fix = 0` for every form whose θ is an offset, and `fix = 1` for `categorical2`, whose θ *is* the factor.

## Forms

| form | factor | notes |
|----|----|----|
| `none` | `1` | declares no θ, changes no expression |
| `linear(center=c)` | `1 + θ·(COV − c)` | θ carries the reciprocal of the covariate’s units |
| `linear_relative(center=c)` | `1 + θ·(COV/c − 1)` | dimensionless θ; exact reparameterization of `linear` (θ_rel = c·θ_abs) |
| `exponential(center=c)` | `exp(θ·(COV − c))` |  |
| `power(center=c)` | `(COV/c)^θ` | the classical allometric factor |
| `hockey(breakpoint=b)` | `1 + θ_lo·(COV − b)` below `b`, `1 + θ_hi·(COV − b)` above | **two** θ |
| `categorical(ref=r)` | `1 + θ_k` at each non-reference level, `1` at `r` | one θ per non-reference level |
| `categorical2(ref=r)` | `θ_k` at each non-reference level, `1` at `r` | same θ count; θ is the factor itself, null at **1** |
| `expr("…")` | verbatim | escape hatch |

`none` exists so a search can record “tested, rejected” in the file and have the generated model round-trip through the parser unchanged.

## Multiplicative and additive effects

The table above is the **multiplicative** form of each relation, which is the default and everything the block could express before. A trailing `+` makes the relation a term added to the parameter instead:

    [covariate_model]
      CL ~ WT linear(center = 70) +
      →  CL = TVCL * exp(ETA_CL) + (if (present(WT)) (THETA_CL_WT * (WT - 70)) else 0.0)

The additive form of each relation is the multiplicative one **minus its leading `1`**, so that θ = 0 means no effect:

| form | factor (`*`) | term (`+`) |
|----|----|----|
| `linear(center=c)` | `1 + θ·(COV − c)` | `θ·(COV − c)` |
| `linear_relative(center=c)` | `1 + θ·(COV/c − 1)` | `θ·(COV/c − 1)` |
| `exponential(center=c)` | `exp(θ·(COV − c))` | `exp(θ·(COV − c)) − 1` |
| `power(center=c)` | `(COV/c)^θ` | `(COV/c)^θ − 1` |
| `hockey(breakpoint=b)` | `1 + θ_lo/θ_hi·(COV − b)` | `θ_lo/θ_hi·(COV − b)` |
| `categorical(ref=r)` | `1 + θ_k`, `1` at `r` | `θ_k`, `0` at `r` |
| `expr("…")` | verbatim | verbatim (the operator says how it combines, it does not rewrite it) |

Three things therefore mean the same thing under `+` — θ = 0, a covariate sitting exactly at its centre, and a covariate that is **missing** — and all three contribute nothing. The units work out too: `θ·(WT − 70)` is a clearance, where a dimensionless `1` added to a clearance is not.

> **WARNING:**
>
> Pharmpy’s MFL has the same operator — `COVARIATE(CL, WT, lin, +)` — but reuses the *multiplicative* template under it, so its additive linear effect adds `1 + θ·(WT − median)`. A covariate at its centre then adds `1` to the parameter and θ = 0 is not “no effect”. ferx drops that leading `1`, so a model translated from Pharmpy with `+` does **not** reproduce Pharmpy’s equations: the two differ by a constant `1` on the parameter. Both fit, so the difference is invisible unless it is stated — `ferx_search_space()` states it as a note on any space that asks for `+`.

> **WARNING:**
>
> A factor scales a parameter and cannot change its sign; a term can. With `CL ~ WT linear(center = 70) +` at θ = 0.05, a 45 kg subject contributes `−1.25` to a typical `CL` of 4, and an individual with `ETA_CL` below `−0.4` lands at a *negative* clearance. Neither ferx nor NONMEM refuses that — the expression is what it says — but the individual objective around it is no longer well behaved, and an inner optimizer can find a different mode there.
>
> This is a property of the model, not of the block: bound θ so the term cannot exceed the parameter over the covariate’s observed range, or use a multiplicative form.

> **NOTE:**
>
> An additive term makes the typical value a sum, so it is no longer log-linear in one θ and the SAEM mu-reference detector does not match it. The parameter’s η falls back to the numerical M-step under `method = saem` / `imp`, which is slower but correct — the covariate effect is in the expression either way. The parser says so in a warning naming the parameter. FOCE/FOCEI are unaffected.

### Coming from PsN `scm`

Every `scm` state is expressible:

| PsN state | PsN code | ferx form |
|----|----|----|
| 1 `none` | `PARCOV = 1` | `none` |
| 2 `linear` (continuous) | `1 + THETA(1)*(COV - median)` | `linear(center = median)` |
| 2 `linear` (categorical) | `IF(COV.EQ.mode) PARCOV=1; ELSE PARCOV = 1 + THETA(1)` | `categorical(ref = mode)` |
| 3 `hockey-stick` | two slopes, breakpoint at median | `hockey(breakpoint = median)` |
| 4 `exponential` | `EXP(THETA(1)*(COV - median))` | `exponential(center = median)` |
| 5 `power` | `(COV/median)**THETA(1)` | `power(center = median)` |
| arbitrary `[code]` | NONMEM verbatim | `expr("…")` |

`categorical2` has **no** `scm` state: PsN’s categorical state is state 2, the `1 + θ` shape. It is Pharmpy MFL’s `cat2`, an exact reparameterization of `categorical` by `θ_cat2 = 1 + θ_cat` — same degrees of freedom, same OFV at the corresponding θ, and the same reference factor of `1`. Use it when the multiplicative reading is what you want to report (`θ = 1.3` → “30% higher”) and when `θ > 0` matters: `1 + θ` with `θ < −1` can turn the parameter negative, `θ` alone bounded below at `0` cannot.

The **default inits and bounds** are close to PsN’s but not identical (`categorical2`, which has no PsN state, takes the image of `categorical`’s row — see below):

| form | init | lower | upper |
|----|----|----|----|
| `linear` | `0.001/(c−min)` | `1/(c−max)` | `1/(c−min)` |
| `categorical` | `−0.001` | `−1` | `5` |
| `categorical2` | `0.999` | `0` | `6` |
| `hockey` (θ_lo, θ_hi) | `0.001/(c−min)`, `0.001/(c−max)` | `−1e6`, `1/(c−max)` | `1/(c−min)`, `1e6` |
| `exponential` | `0.001` | `−100` | `1e6` |
| `power` | `0.001` | `−100` | `1e6` |

Where they differ from PsN 5.7.2:

- PsN’s open bounds are `±100000`, not `±1e6`.
- PsN derives the `exponential` bounds from the data, limiting the covariate factor to 0.01–100, and moves the init when `0.001` falls outside them.
- PsN’s `linear` init is `0.001` times whichever bound is smaller in magnitude.
- PsN rounds the `linear` and `hockey` bounds to three decimals.

State PsN 5.7.2’s values with `=> NAME(init, lower, upper)` to start from the same θ declarations as its `scm`.

`categorical2`’s row is the image of `categorical`’s under `θ_cat2 = 1 + θ_cat`, so the two forms start at the *identical model* and admit the identical set of factors. Its bounds `(0, 6)` are also Pharmpy’s `cat2` bounds; its init is not — Pharmpy uses `1.01`, ferx `0.999`, because ferx follows PsN’s sign on the `categorical` init (`−0.001`, where Pharmpy uses `+0.001`) and carries that choice across the reparameterization rather than mixing the two.

Both shapes are anchored against NONMEM 7.5.1 on the same 60-subject dataset (`tests/nonmem/covariate_cat2.{ctl,ext}` and its `cat` twin, `tests/covariate_cat2_nonmem.rs`). NONMEM reaches OFV −73.8266171 from either spelling with its two θ exactly 1 apart; ferx reaches −73.8266174 from either, matching every NONMEM estimate to within 3.5e-6 relative and the θ(SEX) SE to 1.3e-3.

The linear bounds are not cosmetic: `θ ∈ [1/(c−max), 1/(c−min)]` is exactly what keeps `1 + θ·(COV − c)` positive over the observed covariate range.

Those bounds only exist, and only come back ordered, when the centre lies **strictly inside** the observed range, so the linear family requires it:

- a covariate that does not vary around its centre makes both bounds infinite;
- a centre *outside* the range makes both the same sign, which would emit `lower > upper` (centre `100` over a `50..90` range gives `(0.1, 0.02)`).

Both are rejected with a message rather than given a θ the optimiser cannot move. State the θ yourself (`=> NAME(init, lower, upper)`) if you really want a centre outside the data.

Two forms **divide** by the centre, so it also has to be usable as a divisor — this engine underflows `x/0` to `0` rather than raising, so an unusable centre would silently flatten the covariate factor instead of failing. `power` needs a positive centre (a negative base is `NaN` for a non-integer θ) and `linear_relative` a non-zero one; both are checked when the model is parsed. `linear` and `exponential` subtract, and accept any finite centre.

What PsN calls `[test_relations]`, `valid_states`, `included_relations` and `p_forward` is **search configuration, not model**. It belongs in an SCM harness that reads the relation table and rewrites these lines; the block does not try to express the search.

## One θ per relation

Each relation declares its own θ. Two relations cannot **share** one, so the common hand-written idiom — a single allometric exponent estimated jointly on `CL` and `V` — has no spelling in this block:

    # Not expressible: both lines would have to own the same θ.
    CL ~ WT power(center = 70) => THETA_WT(0.75, 0.1, 1.5)
    V  ~ WT power(center = 70) => THETA_WT(0.75, 0.1, 1.5)   # error: duplicate θ

This follows PsN, whose `scm` also gives every (parameter, covariate) relation its own θ, and it is what keeps a relation a self-contained line — sharing would couple two lines, and a search could no longer drop one without reasoning about the other.

Write a shared exponent classically instead; a θ declared in `[parameters]` can appear in as many `[individual_parameters]` expressions as you like, and a model may mix the two styles:

    [parameters]
      theta THETA_WT(0.75, 0.1, 1.5)

    [individual_parameters]
      CL = TVCL * (WT/70)^THETA_WT * exp(ETA_CL)
      V  = TVV  * (WT/70)^THETA_WT * exp(ETA_V)

    [covariate_model]
      CL ~ CRCL power(center = median)   # the un-shared effects stay declarative

(A *fixed* exponent shared by convention — 0.75 on clearances, 1 on volumes — needs no sharing at all: write `fix = 0.75` on each relation.)

## Data-derived statistics

`center` / `breakpoint` accept `median`, `mean`, `min`, `max` or a literal number; `ref` accepts a level literal or `mode`; `[covariates]` accepts `categorical(levels = auto)`.

Statistics are computed **one value per subject** (PsN’s weighting — a subject with forty samples must not drag the median toward their own weight); a time-varying covariate contributes each distinct value it takes within the subject, counting **every** record — observations, doses, `EVID=2` covariate change markers and `EVID=3/4` resets alike. A value the evaluator reads is a value the summary sees, so the default bounds always cover the range the fit actually evaluates over, and `levels = auto` cannot miss a level that only appears on a dose row.

**Recommendation: literals for a final model, symbolic for an automated search.** A literal centre is reproducible from the file alone. A symbolic one keeps a generated covariate model portable across datasets — and the value it resolved to is written into the fit YAML, so the run stays reproducible:

``` yaml
covariate_model:
  - parameter: "CL"
    covariate: "WT"
    form: "power"
    center: 70.2  # resolved from median
    thetas:
      - name: "THETA_CL_WT"
        estimate: 0.712431
        se: 0.083120
  - parameter: "CL"
    covariate: "SEX"
    form: "categorical"
    center: 0  # resolved from mode
    thetas:
      - name: "THETA_CL_SEX_1"
        estimate: 0.184220
        se: 0.061400
        level: 1          # which level this contrast belongs to
  - parameter: "V"
    covariate: "WT"
    form: "expr"
    expression: "1 + 0.1 * WT"   # the hand-written factor, verbatim
    thetas: []                   # `none` and `expr` generate no θ
```

The table is meant to be read by a program: a categorical θ names its `level`, an `expr` relation carries the `expression` that actually ran, and a relation with no θ emits an empty *sequence* (`thetas: []`), never a bare key — so `thetas` always deserializes as a list.

A symbolic statistic can only be resolved once a dataset has been seen. Fits launched from a data file (`ferx <model> --data …`, `fit_from_files`, `ferx check --data`) bind it automatically. Driving the API directly, call `bind_covariate_stats(&mut parsed, model_text, &population)` before `fit`. Reaching a fit with one still unbound is a hard error (`E_COVSTAT_UNRESOLVED`) — never a quiet fit with the covariate effect missing.

## Declared levels are exhaustive

A `categorical` factor is an `if (COV == l₁) 1 + θ₁ else … else 1` chain whose trailing `1` *is* the reference level’s factor, so an undeclared code would be modelled as the reference with nothing in the output to say so. A value in the data that is not one of the relation’s levels is therefore refused (`E_COV_LEVEL_UNKNOWN`) by `fit()` and `ferx check`, the `simulate*` and adaptive entry points, `predict()` / `predict_diag()` / `predict_survival()` / `predict_categorical()`, `compute_npde_npd()`, and `run_sir()` / `run_covariance()` on a supplied population (the same subject IDs with a recoded column used to pass). The per-method estimators `fit()` dispatches to (`run_saem`, `run_bayes`, …) rely on `fit()` having checked first. For a model with literal levels, add the value to the levels and refit, use `categorical(levels = auto)` to read them off the data, or drop or recode the rows.

A model laid out on a fit (`bind_from_fit`, `layout_from_fit`) has the fit’s θ vector, which holds no θ for the new value. The repairs are to drop or recode those rows, or to refit on data that carries the value. If the relation’s levels are written out, add the value to `levels = [...]` before refitting; with `levels = auto` the refit discovers it. Any data-derived relation lays a model out on a fit, so this applies to a written-out relation in a model that also has a `center = median`, say. The message says which case it is.

A **missing** value (`.`) is not a level and is not refused: it takes the neutral branch described under [Missing covariate values](#missing-covariate-values), which for a categorical factor is the reference level’s factor.

## Where the factor is inserted

The parameter’s right-hand side is split into top-level product factors, and the covariate factors are multiplied into the **non-η half**, immediately before the first η/κ-bearing factor:

    CL = TVCL * exp(ETA_CL)
      →  CL = TVCL * (if (present(WT)) (WT / 70)^THETA_CL_WT else 1.0) * exp(ETA_CL)

Appending at the end of the expression would be numerically identical but would take the typical value out of the shape the SAEM mu-reference detector reads, and the covariate effect would be silently dropped under `method = saem`.

When the RHS is **not** a top-level product — a sum, a logit transform, a mixture branch — there is no unambiguous place for the factor, and that is a hard error rather than a guess. Every factor of the product has to be a plain multiplicative term, so `CL = TVCL * exp(ETA_CL) + BASE_CL` is rejected too: the factor would otherwise scale the first addend alone. This applies to a multiplicative relation only — an additive one is appended to the right-hand side rather than multiplied into it, so it has nothing to be ambiguous about. Wire it by hand instead:

    [individual_parameters]
      CL = TVCL * COV_CL * exp(ETA_CL)   # COV_CL = the factor, placed where you want it

Additive terms are appended **after** the finished product, so both kinds on one parameter land in one rewrite and read left to right in declaration order:

    CL ~ WT  power(center = 70)
    CL ~ AGE linear(center = 40) +
      →  CL = TVCL * (if (present(WT)) (WT / 70)^THETA_CL_WT else 1.0) * exp(ETA_CL)
              + (if (present(AGE)) (THETA_CL_AGE * (AGE - 40)) else 0.0)

The product is rebuilt from the right-hand side the *model file* carries, before any term is appended to it, so a multiplicative relation can never be multiplied into one addend of a sum this block created — whatever order the two lines are written in. When the right-hand side is not a plain product, the appended sum parenthesises it, since `if (c) a else b + t` would otherwise put the term inside the `else` arm.

An η reached through an intermediate still counts as η-bearing, so the factor lands in front of it:

    CLI = exp(ETA_CL)
    CL  = TVCL * CLI
      →  CL = TVCL * (if (present(WT)) (WT / 70)^THETA_CL_WT else 1.0) * CLI

> **NOTE:**
>
> `categorical` builds a conditional factor, which is not log-linear in one θ. As with a hand-written conditional, that is outside the SAEM mu-reference detector’s scope — prefer FOCEI for a categorical covariate effect, or check that the effect is actually estimated when using SAEM.

## Missing covariate values

Every generated factor is wrapped in a neutral guard:

    (if (present(WT)) (WT / 70)^THETA_CL_WT else 1.0)

A missing covariate is `NaN`, so `present(...)` is false and the factor is exactly `1.0`. Without the guard the factor is `NaN` for that subject: `/`, `-` and `^` all carry a `NaN` through, so `(WT / 70)^THETA_CL_WT` is `NaN` and the objective is non-finite (`W_NONFINITE_OBJECTIVE`). The guard is what lets the generated model run on such data at all. A hand-written relation that reads the covariate through `log` or `sqrt` is the dangerous case, because those two floor a `NaN` to a finite value and the fit goes on with a wrong parameter and no error (see [Values outside an operation’s domain](../model-file/individual-parameters.llms.md#values-outside-an-operations-domain)).

The neutral value is the **operator’s**, not a shared `1.0`: an additive relation guards to `0.0`, because a missing covariate must contribute nothing and `+ 1.0` is not nothing.

    (if (present(WT)) (THETA_CL_WT * (WT - 70)) else 0.0)

For this to hold on real data, “missing” has to survive the reader. A covariate column that exists but carries no value for a subject — every cell `.` — is read as `NaN` for that subject rather than being dropped from its covariate map, because a dropped key resolves to the map’s `0.0` default and would be indistinguishable from a genuine zero. The reader also warns, naming the covariate and the subjects:

    W_COVARIATE_MISSING: covariate CRCL has no value for 3 of 32 subjects (12, 17,
    25), so it is NaN for them. A relation that reads it is then NaN, which makes the
    objective non-finite, or, through `log`, `sqrt`, `min`, `max` or a comparison, a
    finite value with no further warning. Impute the column, exclude the subjects, or
    guard the relation with `present(CRCL)`.

`present(...)` is an ordinary condition available anywhere in [`[individual_parameters]`](../model-file/individual-parameters.llms.md), not something this block invented for itself — see [Conditional Logic](../model-file/individual-parameters.llms.md#conditional-logic-if-else).

## Seeing what was built

`ferx check` prints the desugared `[individual_parameters]`, and the same lines are on `CheckReport.desugared_individual_parameters` in `--json`:

    $ ferx check examples/two_cpt_oral_covmodel.ferx

    [individual_parameters] as built from [covariate_model]:
      CL = TVCL * (if (present(WT)) (WT / 70)^THETA_CL_WT else 1.0) * (if (present(CRCL)) (CRCL / 100)^THETA_CL_CRCL else 1.0) * exp(ETA_CL)
      V1 = TVV1 * (if (present(WT)) (WT / 70)^THETA_V1_WT else 1.0) * exp(ETA_V1)
      ...

A declaratively stated covariate model is otherwise unauditable — nothing in the file spells out the resolved constant, the guard, or where the factor landed. This is the text to compare against a NONMEM control stream.

## Validation

All of these are errors, not warnings:

- a covariate not declared in `[covariates]`
- a `PARAM` that is not a top-level `[individual_parameters]` name
- a duplicate `(PARAM, COV)` pair, or two relations generating the same θ name
- an explicit `=> NAME(...)` whose name is already declared in `[parameters]`
- `categorical` on a covariate declared `continuous`, or a continuous form on a categorical one
- `categorical` on a covariate with no `levels` and no `levels = auto`
- `categorical` on a covariate with only one level — there is no contrast to estimate, so the relation spends no θ
- a reference level outside the declared levels
- an unknown form or keyword argument (with a did-you-mean)
- `fix` on `none` or `expr(...)`, which declare no θ for it to pin
- a right-hand side that is not a top-level product, including a product that is one addend of a sum
- a symbolic statistic still unresolved when the model reaches a fit

## Example

See `examples/two_cpt_oral_covmodel.ferx`, which is `examples/two_cpt_oral_cov.ferx` restated with the block. The two are checked against each other in `tests/covariate_model_equivalence.rs`: bit-identical predictions at a fixed parameter vector, and a bit-identical OFV from the same start.
