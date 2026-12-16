# DAE spike: an algebraic `root(...)` in `[odes]`, interpreter only

A prototype, not a feature. It answers whether a semi-explicit index-1 algebraic variable,
solved inside the right-hand side, is correct and affordable in ferx. Read `investigation.md`
first for why. No changelog fragment, docs page or NONMEM anchor is included; a real feature
needs all three.

## What was built

```
[odes]
  root(cf, 0, ctot) = cf + rtot * cf / (KD1 + cf) + stot * cf / (KD2 + cf) - ctot
  d/dt(ctot) = -KEL * cf - ...
```

`root(NAME, lo, hi) = residual` assigns to `NAME` the value in `[lo, hi]` where `residual = 0`.
The residual may read `NAME`, the states, the individual parameters, and earlier intermediates.

How it works (`crates/ferx-model/src/parser/model_parser.rs`):

- **Parsing.** The parser lowers the line to `NAME = __root(((NAME + lo) + hi) + residual)`.
  The sums only carry the four parts, so every existing analysis that walks sub-expressions
  sees what the residual reads, and no `Expression` variant was added.
- **Bytecode.** The line compiles inline as `[lo] [hi] Op::Root{slot, end, id} [residual ops]`.
  The linear walkers over ops (dependency, "is dynamic", stack bound) see the residual's reads
  unchanged. The register code and native code decline `Op::Root`, so the block keeps the
  interpreter, which reports it as `W_ODE_RHS_INTERPRETED`.
- **Value.** The root and its exact slope come from a host call, `HostFn::Root(id)`, over a
  registry of residual programs.
  - The search is a secant iteration from this thread's last root of the same program.
  - When there is no usable warm start it falls back to a bracketed Illinois search.
  - It finishes with one exact-slope Newton correction.
  - It then canonicalizes the root: the smallest float with `σ·R ≥ 0`, where σ is the
    slope's sign.
- **Derivatives.** Up to 4 chord steps `c ← c − R(c)/R_c(c*)` over the evaluating type `T`,
  each wrapped in `T::order_gate(k, …)`.
  - Step `k` makes derivative order `k` exact (the step map has zero derivative at the root).
  - Each step adds its jets with a zero value, so the value lane stays `c*` bit for bit.
  - This is the pattern of `implied_shape` (`stats/eta_density_kinds.rs`). It works for every
    type, recording types included: a compiled plan records the host call and the steps as it
    records any arithmetic.
- **Failure.** A bracket with no sign change returns `NaN`, never a silent value.

## Results

All results are on Linux x86_64, release build, FOCEI.

### Correctness

| Check | Result |
|---|---|
| Single-target QE vs the closed-form root, one evaluation | OFV −712.058672 both (identical) |
| Same, full fit + covariance (analytic R-matrix, 3rd order) | OFV −718.737089 vs −718.737090; θ, ω, σ and SEs equal to 6 digits |
| Unit: jets over `Dual2` vs closed form at 4 points (`model_parser_root_tests.rs`) | value 2.1e-16, gradient 2.8e-16, Hessian 1.6e-15 (relative) |
| Mutation: 1 chord step instead of 4 / no steps | test dies (Hessian / gradient 100 % wrong) |
| `f64` and `Dual2` value lanes at the same point | bit-identical |
| Two-target QE vs full model at `KON = 1000` (tight tolerance) | OFV within 0.0036; fit estimates agree to O(1/`KON`) |
| `cargo test --lib`, both engine crates | 2018 + 7087 passed, 0 failed |

### Cost

Single target uses 40 subjects; two targets use 60 subjects at 3 dose levels with total drug observed.
The two-target runs use `ode_reltol = 1e-6`, `ode_abstol = 1e-8`. At the defaults, ferx warns
(`W_ODE_OFV_NOT_SETTLED`) that both models' OFV moves by 0.2–0.3.

| Model | Evaluation (1 thread) | Fit + covariance (4 threads) |
|---|---:|---:|
| Single target, closed-form root (native code) | 0.17 s | 1.3 s |
| Single target, `root(...)` (interpreter) | 0.83–0.87 s | 15.5–17.7 s |
| Two targets, `root(...)` (interpreter) | 2.4–2.5 s | 17.7–18.3 s |
| Two targets, full binding model, `KON = 1000` (stiff, auto → rodas4) | 3.2–3.6 s | 17.2 s |

- **Where a closed form exists, keep it.** The interpreted root is 5× slower per evaluation
  and about 12× slower per fit than the native closed form.
- **Where none exists, the root already ties the realistic alternative.** It matches the stiff
  full model in fit time and is faster per evaluation. It does so with fewer parameters and
  without `KON`, which the data cannot determine.
- **What the time is.** Profiled with callgrind, it is the per-call root search on the
  interpreted residual: about 5 residual evaluations plus fixed overhead, on every
  right-hand-side call, including each replay of a compiled plan. Compiling the residual to
  native code is the obvious next lever. The gain is not measured.

## Findings the spike surfaced

1. **The steady-state fixed-point call cannot nest in a right-hand side.**
   `PkNum::ss_fixed_point` records a loop call, and the native lowering of a right-hand-side
   chunk refuses one (`rhs_ir.rs`: "a loop call is the plan's, never a chunk's"). The host-call
   pattern is what works. The first attempt panicked here.
2. **Declining the recording sends every subject to finite-difference inner gradients.** That
   happens silently apart from a generic note, which names "e.g. an SDE or a per-CMT
   `obs_scale`" as the reason, wrongly in this case. At the default tolerance the OFV was then
   off by 0.0066, and the fit was slower.
3. **A warm start breaks bit-reproducibility.** The root then depends on the call history, and
   the `f64` and `Dual2` value lanes differed by 1 ulp. Canonicalizing the root fixed it, at
   1–2 extra evaluations. Any production solver needs the same property.
4. **The search dominated the cost before tuning.**
   - Cold bracketed search: about 10 residual evaluations per call.
   - The host memo: 15 % of the time, almost no hits.
   - Allocations: about 15 % of the time.
   - Warm start, secant, a memo bypass for `Root`, and reused buffers took an evaluation from
     1.56 s to 0.85 s.
5. **Shared atomic counters inflate multithreaded timings.** Temporary instrumentation made the
   4-thread fit 2.5× slower (38.8 s vs 15.5 s). Measure without it.
6. **`[scaling]` cannot read the root.** `[scaling]` sees no `[odes]` intermediate and has its
   own grammar. Observing *free* drug in a model with no usable closed form needs `root` there
   too. The spike observes total drug instead.
7. **Study design matters more than the solver.** With KD2 and S0 estimated, both models pushed
   KD2 to its upper bound and S0 to about 0, with RSE around 6e4 %. The soluble target is
   invisible in total drug. ferx regularized the covariance and gave no unidentifiability
   warning (see below).

## What a production feature still needs

- **Native code** for the residual inside the right-hand side (the cost above).
- **Registry ownership.** Today a static registry grows with every compile; programs should be
  owned per model.
- **A test of `TIME` in a residual.** The registered residual is compiled standalone, so
  `TIME` is read from the thread-local model time. That is probably correct but not tested.
- **`[covariate_nn]` outputs** in a model with a root; the spike declines that point.
- **A contract for multiple roots.** The residual must be monotone in the unknown over the
  bracket. A parse-time or run-time check, or documented semantics, is needed.
- **Vector roots** (more than one algebraic unknown), the same pattern with an m×m solve.
- **`root` in `[scaling]`.**
- **Validation and docs:**
  - NONMEM anchors (ADVAN9/15): a multi-dose single-target case where the closed form is a
    third answer, and the two-target case;
  - reconverged-FD parity (`fd_oracle`) per AGENTS.md;
  - a docs page, `docs/llms.txt`, and a changelog fragment.

## For the final evaluation: options to investigate separately

- **Harden the existing `sqrt` matching** (the #2846 compile-time rewrite) instead of, or
  before, a DAE feature. If demand for constraints with no usable closed form is close to
  zero, this is the cheaper option. The docs list forms it misses, for example
  `CT - (RT + KSS) + sqrt((CT - RT - KSS)^2 + C)`, a mixed factor and divisor, and any root
  outside `[odes]`.
- **Warn about unidentifiable parameters.** This deserves its own issue, separate from DAEs.
  On a fast-binding dataset the full TMDD model's best fit is at `KON → ∞`. The optimizer
  stopped short with `KON` RSE 754 %, and ferx gave no warning; only the RSE showed it. The
  two-target fit here repeated the pattern (KD2 at its bound, RSE about 6e4 %, covariance
  silently regularized). Warnings and guidance for this case matter.
- **Demand.** Count multi-target or competitive-binding models in the ferx-testdata library,
  ferx-r issues, and among users. This decides between the DAE feature and the `sqrt` option.

## Reproducing

```bash
python3 plans/dae-spike/mkdata_one_target.py tmdd.csv     # needs numpy, scipy
python3 plans/dae-spike/mkdata_two_targets.py tt.csv
cargo build --release -p ferx-cli
target/release/ferx plans/dae-spike/qe_root.ferx --data tmdd.csv --threads 1
target/release/ferx plans/dae-spike/qe_closed.ferx --data tmdd.csv --threads 1
target/release/ferx plans/dae-spike/tt_root.ferx --data tt.csv --threads 1
target/release/ferx plans/dae-spike/tt_full.ferx --data tt.csv --threads 1
cargo test --lib -p ferx-model root_tests
```

For a fit, set `maxiter = 300` and `covariance = true` in `[fit_options]`. For the two-target
table, add `ode_reltol = 1e-6` and `ode_abstol = 1e-8`, and fix KD2 and S0 at 20.
