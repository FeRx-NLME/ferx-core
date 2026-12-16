# DAEs in ferx-core: what they would buy over ODEs

The investigation that preceded the spike (see `README.md` in this folder for the spike itself).
Its scripts are next to this file (`e1_stiffness.py`, `e2_e4.py`, `e5_e6.py`); the models are
`qe_closed.ferx` and `full_kon*.ferx`-style variants of it, the data from `mkdata_one_target.py`.

## Bottom line

A DAE adds nothing to a model whose algebraic relations can be eliminated by hand: an index-1
semi-explicit DAE whose constraint has a closed-form solution *is* an ODE. Most PK/PD models
are like this (conservation laws such as `Rfree = Rtot − RC`), and for them DAE support is pure
cost.

The benefit is concentrated in one model family that ferx users already fight with:
**fast binding / quasi-equilibrium (QE/QSS) models**: TMDD, nonlinear protein binding,
receptor occupancy. There a DAE helps in three ways:

1. **It states constraints that have no closed form.** Examples are two targets, a soluble plus
   a membrane target, two drugs competing for one target, a bispecific ternary complex, or
   binding to two plasma proteins. Today these models can only be written as the full
   mechanistic model (stiff, with `kon`/`koff` usually not identifiable) or with a
   relaxation hack. Neither is good (E2). (Strictly, the cubic has Cardano's formula, but it is numerically unusable: see E10.)
2. **It removes hand-derived roots and their numerics.** The single-target QSS root
   `0.5*(B + sqrt(B² + 4·KD·Ctot))` loses every digit when the target exceeds the drug (E3).
   ferx currently handles this with a compiler pattern-matcher (#2846). A residual solved by
   Newton is accurate by construction, for any algebraic form.
3. **It replaces a stiff fast process with its equilibrium.** That removes the fast mode,
   so the cheap explicit stepper suffices, with no Jacobian or LU per step (E1, and on ferx itself).

**Recommendation:** worth doing, narrowly scoped. Use semi-explicit index-1 algebraic variables
solved by a nested Newton inside the right-hand side, not a mass-matrix DAE integrator. The
infrastructure for this mostly exists already (see "Fit with ferx's architecture"). I would
file it as P2: an important feature for an established model class, and it removes a
recurring source of numerical bugs.

## Evidence

### E1: QE reduction removes the stiffness (Python, scipy 1.18)

The model is full TMDD (C, R, RC; `KD = koff/kon = 1`) against the QE reduction (Ctot, Rtot;
free C from the binding root), 168 h, rtol 1e-8. "err" is the maximum relative difference of
free C from the QE reference.

| model | method | RHS evals | wall | err vs QE |
|---|---|---:|---:|---:|
| full, kon = 1 | RK45 | 9,602 | 84 ms | 8.5e-3 |
| full, kon = 100 | RK45 | 339,734 | 2.9 s | 8.5e-5 |
| full, kon = 1e3 | RK45 | 3,529,400 | 30.5 s | 8.5e-6 |
| full, kon = 1e3 | BDF (exact J) | 1,514 + 27 J | 69 ms | 8.5e-6 |
| full, kon = 1e5 | BDF (exact J) | 1,542 + 29 J | 73 ms | 5.9e-7 |
| **QE (DAE, nested Newton)** | **RK45** | **716** | **9 ms** | 3.7e-8 (its own ref.) |

Explicit cost grows linearly with `kon`. A stiff solver removes that growth, but the QE form is
still about 2× fewer evaluations than BDF, with no Jacobian or LU. The full model converges to
QE at rate `1/kon`, so QE is the right limit, and at `kon = 1` QE is off by 0.85 %.
**QE is an approximation, and it holds only when binding is fast relative to everything else.**

### E1 on ferx itself (release build, FOCEI evaluation `maxiter = 0`, 40 subjects, 1 thread)

The dataset was simulated from the QE model. The QE model uses ferx's existing closed-form root.

| model | `ode_method` | wall | OFV |
|---|---|---:|---:|
| QE (closed-form root) | auto (stays rk45) | 0.23 s | −712.0587 |
| QE (closed-form root) | rk45 | 0.22 s | −712.0587 |
| full, kon = 1 | auto | 1.17 s | −713.1925 |
| full, kon = 100 | auto (120 segments → rodas4) | 0.94 s | −712.0513 |
| full, kon = 1e4 | auto (120 segments → rodas4) | 1.05 s | −712.0301 |
| full, kon = 100 | rk45 | 59.3 s | **21207.46** (freeze-padded, flagged) |
| full, kon = 1e4 | rk45 | 13.2 s | **24023.57** (freeze-padded, flagged) |

On ferx the QE form is about 4–5× faster than the full model even with `auto` doing its job, and the
full model's OFV converges to the QE OFV as `kon` grows. Pinned `rk45` on the full model is
catastrophic, but `W_ODE_SOLVER_DIAGNOSTICS` and `W_ODE_OFV_SETTLEMENT_UNCHECKED` both flag it
correctly. This table uses the *existing* closed form. A DAE feature extends the same gain to
models that have no closed form.

### E2: two targets in QE, where the root is a cubic with no closed form

The model has membrane target R (KD1 = 1, internalised) and soluble target S (KD2 = 20).
`Ctot = C + Rtot·C/(KD1+C) + Stot·C/(KD2+C)`.

| model | method | RHS evals | wall | err in C vs QE |
|---|---|---:|---:|---:|
| **DAE, nested Newton** | RK45 | **656** | 30 ms | 3.0e-8 |
| full mechanistic, kon = 10 | BDF | 1,653 | 87 ms | 8.3e-4 |
| full mechanistic, kon = 1e5 | BDF | 1,687 | 85 ms | 4.0e-7 |
| relaxation `dC/dt = −k·g`, k = 10 | BDF | 993 | 45 ms | 1.4e-2 |
| relaxation, k = 1e3 | BDF | 977 | 47 ms | 1.4e-4 |
| relaxation, k = 1e5 | BDF | 925 | 45 ms | 1.2e-6 |

These are the two workarounds available in ferx today. The full model adds 4 rate constants
the data usually cannot identify. The relaxation hack has an error of order `1/k` and is
stiff by construction. Neither matches the DAE on accuracy *and* cost at once.

### E3: precision of the binding root (relative error vs exact rational arithmetic)

| Ctot | Rtot | naive `0.5(B+S)` | stable form (#2846) | Newton on the residual |
|---:|---:|---:|---:|---:|
| 1 | 1e3 | 1.5e-11 | 0 | 0 |
| 1e-2 | 1e5 | 1.8e-5 | 1.3e-16 | 1.3e-16 |
| 1e-4 | 4e7 | **1.0** (root = 0) | 0 | 0 |
| 1e-6 | 4e7 | **1.0** | 0 | 0 |

ferx already fixes the single-target case by rewriting the pattern at compile time
(`docs/model-file/ode-models.qmd#stable-quadratic-root`). That fix is fragile:
`CT - (RT + KSS) + sqrt((CT - RT - KSS)^2 + C)` is not matched, mixed factor and divisor
forms are not matched, and any root outside `[odes]` is left as written. A solved residual
has no such holes, and no cubic or quartic would ever need a matcher.

### E4: derivatives through the solve (hyper-dual numbers)

I started from the f64 root and took Newton steps over a type carrying first and second
derivatives, comparing against the analytic implicit-function-theorem derivatives:

| Newton steps | rel. err dC/dKD | rel. err d²C/dKD² |
|---:|---:|---:|
| 0 | 1.0 | 1.0 |
| 1 | 2.2e-16 | 0.45 |
| 2 | 2.2e-16 | 8.4e-15 |

Each step doubles the exact order. One step suffices for the first-order types, two for
`Dual2` (FOCEI's inner Hessian). This is the same fact `stats/eta_density_kinds.rs:74` and
`parser/kernel_jit_fixed.rs` already rely on.

## Fit with ferx's architecture

### Two ways to add DAEs

| | **A. Nested Newton (eliminate z inside the RHS)** | B. Mass-matrix Rosenbrock (`W = M/(γh) − J`) |
|---|---|---|
| Steppers | every one: rk45, vern7, rodas*, rosenbrock23 | Rodas4/Rodas5P only; explicit steppers cannot take a singular M |
| AGENTS.md "every feature works with every method" | yes | **no** |
| Doses, resets and `init()` | consistent automatically, since z is re-solved from x at every RHS call | each dose into a differential state makes z inconsistent and needs re-initialisation at every event |
| Sensitivities | implicit-function theorem via fixed Newton steps over `T` (E4) | the mass matrix enters the existing tableau code; the plan recorder needs `M` |
| Stiffness probe | sees the reduced Jacobian `J_xx − J_xz g_z⁻¹ g_x` automatically, through the RHS tangent | needs a generalized eigenproblem |
| Cost | an m×m Newton per RHS call (m = 1–3 here) | one (n+m)² LU per step, no inner iterations |
| Better when | few algebraic variables (all pharmacometric uses) | large algebraic systems, PBPK-scale QSP |

For B, the code change in `ode/rosenbrock.rs` itself is small: `factor_w_flag` and `factor_w`
would add `inv_gamma_h` only on differential rows, and Rodas4/Rodas5P are stiffly accurate and
designed for index-1 problems (the RODAS5P comment already says so). The surrounding cost is
what rules it out. It breaks the "every method" rule, and NLME data is dense with dose events,
each of which breaks consistency.

**A is the right choice for ferx.**

### What A reuses and what it needs

- **Reuse:** the generic `PkNum` kernels and `sens::linsolve` (m×m LU), plus the
  value-search-then-implicit-derivative pattern of `ss_fixed_point` / `record_fixed`
  (`parser/kernel_jit_fixed.rs`). The latter already solves on values at run time and attaches
  derivatives through the implicit function theorem, including the reverse adjoint. The
  `order_gate` pattern would run only the Newton steps the derivative order needs.
- **New work:**
  - DSL syntax for algebraic variables.
  - Interpreter and register-code support for a solve node.
  - A recording-type method in the style of `ss_fixed_point` that takes a *user residual* as a
    sub-plan. `HostFn` is a closed enum of fixed analyses, so a user residual cannot ride it.
  - JIT support. Until then a block with a solve keeps the interpreter, as `sqrt` did before
    #2844, at roughly 3–5× slower.
  - The `linear_exact` scope predicate must decline such models.
  - SDE/EKF (`ode/ekf.rs`) needs the reduced Jacobian, which it gets for free if it
    differentiates the RHS.
  - Docs, a changelog entry, and a public-API baseline if any type changes.
- **Failure modes to design for:**
  - No root, or several roots. Require or check monotonicity in z, safeguard Newton with a
    bracket where one exists (as E2 does), and warm-start from the previous accepted z.
  - `g_z` singular, meaning index > 1. That should be a parse-time or run-time error, not a
    silent fallback.
  - Non-convergence. Report it through the existing `W_ODE_SOLVER_DIAGNOSTICS` channel, as
    `FitResult.warnings`.

### Validation path (AGENTS.md requires a NONMEM comparison)

NONMEM has a DAE spelling: ADVAN9 (LSODI) and ADVAN15 (IDA) with equilibrium compartments and
algebraic equation blocks. An anchor in `nonmem_anchor/` is therefore required, and it is
possible. A useful pair:

1. **Single-target QE TMDD** with a multi-dose regimen (AGENTS.md's non-degeneracy rule: a
   dose must land on a state that already holds drug). Three independent answers would be
   compared: NONMEM ADVAN15, the existing ferx closed-form root, and the new solve.
2. **Two-target QE (E2)**, which has no closed form. Here NONMEM is the only external oracle,
   and the full mechanistic model at `kon → ∞` is a third answer.

Gradient parity against reconverged FD (`fd_oracle` in `sens/ode_adjoint_tests.rs`) is
mandatory, because this changes an analytic sensitivity path.

## What a DAE does *not* buy

- Nothing for standard PK/PD, or for conservation constraints that one line of algebra
  eliminates.
- No accuracy gain over a stiff solver on the full model when `kon`/`koff` are genuinely the
  parameters of interest.
- QE is not exact. When binding is not fast (E1: `kon = 1` gives a 0.85 % error), the
  reduction is the wrong model. A DAE makes the approximation easy to write, not correct.
  The docs should say how to check it, for example by fitting the full model at large `kon`.
- It is not needed for steady state. ferx already solves periodic steady state as a fixed point.

## Prior art and context in this repo

- There is no existing issue for DAEs. These closed issues are all symptoms of hand-written
  closed-form roots:
  - #958: Dual2 vs FD divergence with a sqrt binding quadratic.
  - #2844: `sqrt` kept the interpreter.
  - #2846: cancellation, OFV 1119 instead of 429.9.
  - #3002: QSS TMDD subjects sent to FD.
  - #3066 is still open: re-measure the QSS fixture.
- `ode/stiffness.rs` measured TMDD full forms (`cr`, `crib`, `ib`) at λ_max up to 126, which is
  stiff, and the `qss`/`mm` forms at about 2, which is not. This is the same split E1 shows.
- `examples/fluconazole_free_total_analytic.ferx` sidesteps the free/total inversion by
  making free drug the state and binding a readout only. A DAE would allow total drug as the
  state, where doses land, with free drug solved from it.

## Follow-up measurements (2026-12-16)

**E7: interim cost of shipping without native compilation.** FOCEI evaluation, ferx release, 1 thread,
warm runs. With `FERX_NO_RHS_JIT=1` the QE model takes 0.30 s instead of 0.16 s (2×). That is
still about 3× faster than the full model compiled to native code (0.86–0.92 s). A
solve node that first ships interpreter-only is therefore still a net win.

**E8: full estimation (FOCEI + covariance, 4 threads) on the QE-simulated data.**

| | QE (closed-form root) | Full TMDD, `KON` estimated |
|---|---:|---:|
| wall | 1.5 s | 10.9 s |
| final OFV | −718.7371 | −718.6734 (worse; the optimum is at `KON → ∞`) |
| final \|g\|∞ | 0.022 | 0.88 |
| `KON` | — | 13.5, **RSE 754 %** |
| other θ, ω, σ | | equal to 3 digits |

Fitting the full model is 7× slower and stops short of the optimum, with a parameter the data
cannot determine. ferx gave no warning about that parameter; only the RSE shows it. That gap is
a separate issue, not a DAE one.

**E9: robustness of a safeguarded scalar Newton (bracket plus bisection fallback).** Tested on
100k two-target parameter sets, log-uniform over 10 decades in the amounts and 6 in the KDs:

- no failures; the worst relative residual equals the requested tolerance;
- at a tolerance of 1e-14, the median is 6 iterations and the 99th percentile 63;
- the slow tail is linear-scale bisection over a bracket spanning many decades.

The production solver should bracket and step in `log C` (or use Brent). Measure its iteration
tail again before committing to that design.

**E10: correction to "no closed form".** The two-target cubic does have Cardano's closed
form. Over 2,000 random sets its error has a median of 2e-11, but 18 % of sets exceed 1e-6
relative and 4 % exceed 1e-2 or return no admissible root (one case below: 2.8 % error; another: NaN). The
benefit is therefore "no *usable* closed form", which is the same failure mode as E3.
