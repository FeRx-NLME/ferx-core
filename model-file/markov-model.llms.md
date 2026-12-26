# Markov models (\[markov_model\])

A `[markov_model]` block declares a Markov-chain endpoint: the observed variable is a discrete *state*, and the model describes how it moves between states. Two families are available:

- **`type = ctmm`** (the default) — a **continuous-time Markov model**: the dynamics are the transition intensities between states. ferx builds the generator matrix `Q`, forms the transition-probability matrix `P(Δt) = expm(Q·Δt)`, and scores each consecutive pair of state observations — see [Continuous-time Markov models](../estimation/ctmm.llms.md) for the estimation side.
- **`type = dtmm`** — a **discrete-time Markov model**: each `transition` is the *probability* of moving between states from one record to the next, the NONMEM `PREVIOUS`-DV `$PRED` model. See [Discrete-time Markov models](#discrete-time-markov-models-type-dtmm) below and [the estimation page](../estimation/dtmm.llms.md).

> **NOTE:**
>
> The `[markov_model]` endpoint requires the `markov` cargo feature (`cargo build --features markov`). It is opt-in while maturing; see the plan.

## The transition-list form (recommended)

Declare the states — each bound to its integer **DV code** — and one line per allowed transition with its intensity:

``` default
[parameters]
  theta LQ01(-0.7, -6.0, 3.0)   # log intensity awake -> asleep
  theta LQ10(-1.2, -6.0, 3.0)   # log intensity asleep -> awake

[markov_model]
  type   = ctmm                     # ctmm (default), dtmm or mctmm
  cmt    = 5                        # data-file CMT for the state observations
  states = [awake=0, asleep=1]      # label = DV integer code (explicit, never positional)
  transition awake  -> asleep = exp(LQ01)   # intensity q_{awake→asleep} ≥ 0
  transition asleep -> awake  = exp(LQ10)
```

- **`states`** — a bracketed list of `label=code` entries. `code` is the integer value that appears in the `DV` column for that state; `label` names the state for the `transition` lines. States may be coded with any non-negative integers (e.g. `1`/`2`), not only `0…S−1`. Codes must be unique.
- **`transition A -> B = <expr>`** — one per allowed transition. `<expr>` is the intensity `q_{A→B} ≥ 0`, written as any θ/η/covariate/`[individual_parameters]` expression (wrap it in `exp(...)` to keep it positive, as above). The generator’s diagonal `q_jj = −Σ_{k≠j} q_jk` is filled automatically — **you never write it**.
- **`cmt`** — the CMT column value carrying the state observations. Rows on this CMT are read as integer states; the same CMT cannot also be a Gaussian (`[error_model]`) endpoint.
- **`type`** — optional; **defaults to `ctmm`**. Omitting the line parses as a CTMM. `dtmm` selects the [discrete-time model](#discrete-time-markov-models-type-dtmm); `mctmm` selects the [minimal CTMM](#minimal-ctmm-type-mctmm).

### Bare numeric states

Labels are optional. A purely numeric model reads:

``` default
[markov_model]
  type   = ctmm
  cmt    = 5
  states = [0, 1]
  transition 0 -> 1 = exp(LQ01)
  transition 1 -> 0 = exp(LQ10)
```

## Minimal CTMM (`type = mctmm`)

The **minimal continuous-time Markov model** (mCTMM; Schindler & Karlsson, *AAPS J* 2017;19:1424–1435) is a reduction of the CTMM for an **ordered** state scale — disease severity, a sleep stage, a toxicity grade. It is identifiable from sparse, irregularly timed observations where a full CTMM, with one free intensity per transition, often is not. Instead of listing intensities, the block declares two things:

- the **steady-state distribution** `π` over the states, a proportional-odds model with cut-points `α_k` and a linear predictor `lp` (covariates, a drug effect, η);
- one **mean equilibration time** `τ`.

``` default
[parameters]
  theta LTAU(0.5, -5.0, 5.0)    # log mean equilibration time
  theta C1(-0.3, -10.0, 10.0)   # first cut-point
  theta LD2(0.2, -5.0, 5.0)     # log increment to the second cut-point
  theta BX(0.3, -10.0, 10.0)    # effect on the linear predictor
  omega ETA_TAU ~ 0.1

[covariates]
  X continuous

[markov_model]
  type      = mctmm
  cmt       = 5
  states    = [none=0, mild=1, severe=2]   # ordered: the list order is the scale
  tau       = exp(LTAU + ETA_TAU)
  cutpoints = [C1, C1 + exp(LD2)]
  lp        = BX * X
```

### The generator

For `K` ordered states (index `k = 0…K−1`, in list order):

$$F_k = P(Y \le k) = \operatorname{logit}^{-1}(\alpha_k - \mathrm{lp}), \qquad
\pi_k = F_k - F_{k-1} \quad (F_{-1} = 0,\ F_{K-1} = 1),$$

and only **adjacent** states exchange, at

$$q_{k \to k+1} = \frac{\pi_{k+1}}{\tau\,(\pi_k + \pi_{k+1})}, \qquad
q_{k+1 \to k} = \frac{\pi_k}{\tau\,(\pi_k + \pi_{k+1})}.$$

Each adjacent pair is a two-state chain that relaxes at rate `1/τ` toward its local equilibrium `π_k : π_{k+1}`. The generator is in detailed balance with `π`, so `π` is its stationary distribution. A **larger `lp` shifts mass to higher states**, the sign convention of `P(Y ≤ k) = logit⁻¹(α_k − lp)`.

ferx expands the block into the equivalent `type = ctmm` transition list at parse time. The intensities above are written into `transition` lines, from your own `tau`, `cutpoints` and `lp` text. So an mCTMM is scored, differentiated and guarded exactly like the CTMM it expands to. That covers the `expm` likelihood, the exact η-gradient, and every CTMM rule on covariates, `TIME` and IOV below. It also covers the drug-driven route: an `lp` (or `tau`) that reads an ODE state makes `Q(t)` time-inhomogeneous and uses the occupancy-ODE path, described under *Drug- / PD-driven intensities* below.

The expansion writes each intensity as a ratio of steady-state probabilities, so it stays exact to rounding however deep in a logit tail the scale sits. That holds whether the cut-points themselves are extreme or `lp` is far larger than their spacing.

### Keys

| Key | Required | Meaning |
|----|----|----|
| `states` | yes | The ordered scale. The **list order** defines adjacency, and the DV codes must **increase strictly** along it. A list whose codes disagree with its order is refused rather than guessed at. |
| `tau` | yes | Mean equilibration time `τ > 0` (e.g. `exp(LTAU + ETA)`). A subject whose `τ` is zero, negative or below `1e-30` repels the optimizer rather than being scored. |
| `cutpoints` | yes | Exactly `K − 1` cut-point expressions, in increasing order. |
| `lp` | no | Linear predictor; defaults to `0`. |
| `cmt` | yes | As for `ctmm`. |

`transition` lines are refused under `type = mctmm`, since the block builds its own generator. `tau`, `cutpoints` and `lp` are refused under `type = ctmm`.

The cut-points must stay **strictly increasing** or a `π_k` goes negative. Write the later ones as the previous plus a positive increment, as in `C1 + exp(LD2)`. ferx checks the ordering for each subject before using any rate. A subject whose cut-points decrease or tie repels the optimizer instead of being scored, as for any negative CTMM intensity. Any gap that double precision can represent is accepted and scored exactly, down to gaps of about `1e-30`. So a category that becomes rare, with nearly coincident cut-points, is still fitted rather than rejected.

A complete runnable model is `examples/mctmm_3state.ferx` (with `data/mctmm_3state.csv`), which matches NONMEM — see [Continuous-time Markov models](../estimation/ctmm.llms.md).

## Data format

The `DV` column holds the **integer state code** for each observation — the same numeric convention as every other ferx endpoint (no string labels). Rows are ordinary observations (`EVID = 0`, `MDV = 0`); a missing `DV` is skipped as `MDV = 1`. The likelihood conditions on each subject’s first observed state, so no `EVID = 3` / occupancy-flag rows are needed (unlike the NONMEM CTMM dataset convention).

``` default
ID,TIME,DV,CMT,EVID,MDV
1,0.0,0,5,0,0
1,1.1,0,5,0,0
1,1.8,1,5,0,0
1,4.6,0,5,0,0
```

An observed `DV` that is not one of the declared `states` codes is rejected fail-loud at fit setup (naming the CMT and the offending value). Each subject’s CTMM rows must be **non-decreasing in `TIME`** — the reader does not reorder observations, so an out-of-order subject is rejected at fit setup rather than silently dropped.

## Random effects and covariates

An intensity may carry between-subject variability and covariates:

``` default
[parameters]
  theta LQ01(-0.7, -6.0, 3.0)
  theta LQ10(-1.2, -6.0, 3.0)
  theta BAGE(0.0, -3.0, 3.0)
  omega ETA_Q ~ 0.1

[covariates]
  AGE continuous

[markov_model]
  type   = ctmm
  cmt    = 5
  states = [awake=0, asleep=1]
  transition awake  -> asleep = exp(LQ01 + BAGE * AGE + ETA_Q)
  transition asleep -> awake  = exp(LQ10)
```

The intensities read a **baseline** covariate snapshot, once per subject, for a time-homogeneous and a drug-driven generator alike. A covariate that is time-varying in the data is therefore rejected at fit setup rather than silently frozen. Intensities are also evaluated without the record time, so a bare `TIME` in an intensity (directly, or through an `[individual_parameters]` value it reads) is rejected at parse for every generator kind, including `type = mctmm`: it would silently resolve to 0. For an intensity that changes over time, reference an ODE state instead (see [below](#drug--pd-driven-intensities-time-inhomogeneous-qt)). Intensities are evaluated with per-subject (BSV) η only, so an inter-occasion (`[iov]` / κ) reference is rejected.

An intensity is a **rate** and must evaluate non-negative for every subject: a parameter/covariate regime that drives an off-diagonal negative makes the generator non-stochastic, and that subject’s contribution is treated as degenerate (it repels the optimizer) rather than silently scored. Write intensities on a scale that stays positive — e.g. `exp(...)` — rather than an unconstrained linear form.

## Drug- / PD-driven intensities (time-inhomogeneous `Q(t)`)

An intensity may instead depend on the **model state** — a drug concentration or a pharmacodynamic response that evolves over time — making the generator *time-inhomogeneous*, `Q(t) = f(state(t))`. Reference an ODE state by name in the transition (there is no `Cc` builtin — write a concentration as `central / V`, exactly as a drug-driven survival hazard does):

``` default
[structural_model]
  ode(obs_cmt=central, states=[depot, central])

[odes]
  d/dt(depot)   = -KA * depot
  d/dt(central) =  KA * depot - (CL/V) * central

[markov_model]
  type   = ctmm
  cmt    = 5
  states = [awake=0, asleep=1]
  transition awake  -> asleep = exp(LQ01 + SLOPE * (central / V))
  transition asleep -> awake  = exp(LQ10)
```

When an intensity references a state, ferx solves the model’s ODE system for the subject and integrates the occupancy equation `dP/dτ = P·Q(state(t))` (forward Kolmogorov, so `P(Δt)[from,to] = Pr(to | from)`) over each observation gap (there is no closed form once `Q` varies within the gap), scoring the same `−Σ log P(Δt_m)[s_m, s_{m+1}]`. Any transform is written inline (e.g. an Emax effect `EMAX * R / (EC50 + R)` on a response state `R`); a state reached only through an `[individual_parameters]` value is rejected — reference the state **directly** in the `transition` line. This requires an ODE (`[odes]`) model; the occupancy integration uses the model’s ODE tolerance (`TOL`).

The `[odes]` solve behind a drug-driven intensity reads `$PK` per record, as the Gaussian predictions and a drug-driven hazard do ([\#1920](https://github.com/FeRx-NLME/ferx-core/issues/1920)); dose quantities — `F`, `ALAG`, `D{n}`, absorption — at each dose record. An `[individual_parameters]` value that reads `TIME` and reaches a state the intensities read — through the `[odes]` right-hand side or an `init(...)` seed — is nevertheless still refused, since no reference has been compared against this endpoint under one: `fit()`, `ferx check`, `run_covariance()` and `run_sir()` refuse such a model with `E_ENDPOINT_TIME_DEPENDENT_PK`, naming the parameter ([\#1918](https://github.com/FeRx-NLME/ferx-core/issues/1918)); a `TIME`-dependent parameter the intensities’ states do not depend on, and a time-homogeneous CTMM, are unaffected.

The same holds on the covariate axis (the state rows themselves carry no per-row snapshot and read the **baseline** one), so a covariate that is time-varying in the data and reaches such a parameter — `CL = TVCL * (WT / 70)`, with `WT` changing within a subject — is refused the same way, with `E_ENDPOINT_TV_COVARIATE` on `[markov_model]`, naming the covariate and the parameter ([\#1854](https://github.com/FeRx-NLME/ferx-core/issues/1854)), although no intensity names the covariate. A time-varying covariate on a dose quantity (`KA`, `F`, …) or on a parameter the intensities’ states do not depend on is accepted. A change counts wherever it is recorded, including on the `[markov_model]` state rows themselves — a subject whose first row is a state row at `WT = 1`, with every dose at `WT = 0`, has a baseline of `WT = 1` and is refused too. So does a row the reader drops: the baseline is the first value on any row, so a leading `WT = 1` row skipped for a missing `DV` (or removed by `[data_selection]`) still sets it, and a subject whose every kept row has `WT = 0` is refused.

A complete runnable model is `examples/ctmm_pd_2state.ferx` (with `data/ctmm_pd_2state.csv`): a concentration-driven 2-state process where ferx recovers the transition intensities and the drug effect from the Gillespie-simulated data.

### A trend in time: a clock state

An intensity cannot read `TIME` (it is rejected at parse), so a trend in time is written with a clock state, `d/dt(clock) = 1`, referenced like any other state. The ODE solve, and so the clock, starts at the subject’s first dose, Gaussian observation, `EVID=2` row or reset. `[markov_model]` state rows, and the rows of every other non-Gaussian endpoint (time-to-event, count, binary, ordinal), do not move it. Before it, ODE states are held at their initial value. A subject with none of those rows counts from `TIME = 0`. An `EVID=3`/`4` reset re-seeds every state, so the clock restarts there.

A CTMM-only model needs the ODE scaffold for this: `[structural_model] ode(...)`, an `[individual_parameters]` block and an `[error_model]`. With no Gaussian observations, FIX the sigma, or the covariance step reports it as flat. In the example below `clock` is the only state, so the data must have no dose records (a dose into CMT 1 would add its amount to the clock); beside a PK model, add the clock as one more state:

``` default
[parameters]
  theta LQ01(-0.7, -6.0, 3.0)
  theta LQ10(-1.2, -6.0, 3.0)
  theta SLOPE(0.1, -5.0, 5.0)
  sigma ADD ~ 1.0 FIX

[individual_parameters]
  ONE = 1

[structural_model]
  ode(obs_cmt=clock, states=[clock])

[odes]
  d/dt(clock) = ONE

[error_model]
  DV ~ additive(ADD)

[markov_model]
  type   = ctmm
  cmt    = 5
  states = [awake=0, asleep=1]
  transition awake  -> asleep = exp(LQ01 + SLOPE * clock)
  transition asleep -> awake  = exp(LQ10)
```

## Discrete-time Markov models (`type = dtmm`)

A DTMM uses the same `states` / `transition` grammar, but the right-hand side of each `transition` is a **transition probability**, not an intensity: the probability that the state observed at a record is `B`, given that the state observed at the subject’s previous record was `A`. There is no generator and no `expm`:

``` default
[parameters]
  theta A_AS(-0.5, -10.0, 10.0)
  theta B_DOSE(0.2, -10.0, 10.0)
  theta A_SA(-0.5, -10.0, 10.0)
  omega ETA_AS ~ 0.3
  omega ETA_SA ~ 0.3

[markov_model]
  type   = dtmm
  cmt    = 5
  states = [awake=0, asleep=1]
  transition awake  -> asleep = inv_logit(A_AS + B_DOSE * DOSE + ETA_AS)
  transition asleep -> awake  = inv_logit(A_SA + ETA_SA)
```

- The **stay probability** `P_jj = 1 − Σ_{k≠j} P_jk` is filled in automatically — you never write it.
- Each probability must lie in `[0, 1]` and a row’s off-diagonals must sum to at most `1`. A parameter value that breaks this in **any** row of the matrix at a scored record — not only the row being stepped from — is **penalized**: the subject repels the optimizer, rather than scoring with a matrix that is not a valid transition matrix. Writing each probability through `inv_logit(...)` (alias `expit`) keeps it in range; with more than one transition out of a state, use the cumulative-logit form below so the row sum stays below 1 too.
- A change of state the data contain that no `transition` line declares has probability 0 for every parameter value. It is refused at fit setup (`E_CTMM_RECORDS`), naming the CMT, the two states and the `TIME` of the step.

### What is scored

For each subject, the `DV` codes of its rows on `cmt`, in record order, form a chain `s_0, s_1, …`, and the data term is

``` default
−Σ_{k ≥ 1} log P_k[s_{k−1}, s_k]
```

- **The first record is conditioned on** — it contributes nothing, as in a `PREVIOUS`-DV `$PRED` where the first record of an individual has no previous value. There is no `init` / stationary distribution. A subject with one record on the chain therefore scores nothing on it; when `[data_selection]` leaves a dosed subject with only that one record, the reader warns that the subject contributes nothing to the likelihood ([\#3207](https://github.com/FeRx-NLME/ferx-core/issues/3207)).
- **A step is a record, not a time unit.** `P_k` does not depend on the spacing of the records; irregular intervals are accepted and each step uses the same per-record probability. To make a probability depend on time, reference `TIME`.
- **The probabilities are those of the current record.** `P_k` is evaluated at record `k`, so a `TIME` term reads the time of the record being scored, not the previous one.
- **A missing state links to the last observed one.** A row with a missing `DV` (or `MDV = 1`) is not part of the chain; the next observed record steps from the last observed state, which is what a `PREVIOUS`-DV `$PRED` reading the last observed `DV` does.

### More than two ordered states: cumulative logit

For `K > 2` ordered states, write the probabilities of each previous state `j` as differences of a cumulative logit, `P(s ≤ k | prev = j) = inv_logit(α_k − γ_j)`, with monotone cut-points `α_k = α_{k−1} + exp(δ_k)` so every row is a valid distribution. The stay probability is the diagonal ferx fills in:

``` default
[parameters]
  theta A1(0.0, -10.0, 10.0)
  theta D2(0.0, -10.0, 10.0)    # α_2 = α_1 + exp(D2)
  theta G1(1.0, -10.0, 10.0)    # shift when the previous state was mild
  theta G2(2.0, -10.0, 10.0)    # … severe
  omega ETA ~ 0.3

[markov_model]
  type   = dtmm
  cmt    = 5
  states = [none=0, mild=1, severe=2]
  transition none   -> mild   = inv_logit(A1 + exp(D2) + ETA) - inv_logit(A1 + ETA)
  transition none   -> severe = 1 - inv_logit(A1 + exp(D2) + ETA)
  transition mild   -> none   = inv_logit(A1 - G1 + ETA)
  transition mild   -> severe = 1 - inv_logit(A1 + exp(D2) - G1 + ETA)
  transition severe -> none   = inv_logit(A1 - G2 + ETA)
  transition severe -> mild   = inv_logit(A1 + exp(D2) - G2 + ETA) - inv_logit(A1 - G2 + ETA)
```

### Covariates and `TIME`

Everything a transition probability reads except the previous *state* comes from the **record being scored** — as in a `$PRED`, which runs at the current record:

- **`TIME`** is that record’s `TIME` as written — as a `$PRED` reads it, so it restarts where the data restart it at a reset (`EVID = 3/4`).
- **Covariates** are that record’s values, so a covariate that changes within a subject takes effect at the first step landing on a record that carries the new value. (A subject whose state rows cannot be matched to per-record covariate values — one that also carries `[event_model]` rows — is refused at fit setup with `E_ENDPOINT_TV_COVARIATE` when such a covariate varies, rather than read at the baseline.)
- **Drug effects** are not in this release: a probability that names an ODE model state (e.g. `central / V`) is refused at parse. Reading a drug amount at a record needs NONMEM’s same-`TIME` record order against doses, which ferx does not carry in this release ([\#2510](https://github.com/FeRx-NLME/ferx-core/issues/2510)). Use a continuous-time `type = ctmm` for a drug-driven transition model.

As for the CTMM, IOV (κ) is not supported.

## Current limitations

- DTMM: drug-driven (state-dependent) transition probabilities (after [\#2510](https://github.com/FeRx-NLME/ferx-core/issues/2510)) and an `init` / stationary distribution for the first record — not in this release. DTMM simulation and prediction are in [DTMM](../estimation/dtmm.llms.md#simulation-and-prediction).
- The matrix (`q12 = …`) spelling and an `init` occupancy vector — not in this release.
- Simulation / prediction of a CTMM endpoint — not in this release (#820). `simulate()` refuses it with `E_CTMM_UNSUPPORTED`; `predict()` refuses data with no continuous observations and otherwise returns the continuous rows only (no CTMM rows).
- A drug/PD-driven intensity requires an ODE model and a state referenced **directly** in the transition; analytic (closed-form) PK as a driver is not in this release.
- Estimators: `focei` (default), `saem`, and `imp`. Gauss–Newton (`gn`/`gn_hybrid`) is rejected (its gradient is Gaussian-specific).
