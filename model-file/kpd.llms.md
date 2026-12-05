# K-PD Models (No Concentrations)

A **K-PD** (kinetic-pharmacodynamic) model describes response–time data when no drug concentrations were measured (Jacqmin et al. 2007). The dose goes into a **virtual compartment**, a one-compartment model with no volume to estimate, and the amount in it drives the pharmacodynamic model. Typical uses are dose–response–time data from studies without PK sampling, and clinical response models such as warfarin dose and INR (Hamberg et al. 2010).

ferx has no K-PD keyword, and needs none: every K-PD form below is a model you can already write with a closed-form `pk` model or `[odes]`, an `init(...)` baseline and a [Form C readout](../model-file/scaling.llms.md#form-c-explicit-output-expression). The examples `examples/kpd_linear_emax.ferx`, `examples/kpd_idr.ferx` and `examples/kpd_nonlinear_a50.ferx` are ready to run, and the first and third are anchored against NONMEM (see [NONMEM comparison](#nonmem-comparison)).

| Variant | Equations | ferx |
|----|----|----|
| Linear K-PD, direct effect | $\frac{dA}{dt} = -K_{DE} A$; $E = E_0 + \frac{E_{max} (K_{DE} A)^\gamma}{EDK_{50}^\gamma + (K_{DE} A)^\gamma}$ | `pk one_cpt_iv(cl=KDE, v=V1)` with `V1 = 1`, Form C readout |
| Oral linear K-PD | depot $\xrightarrow{k_a}$ $A$ $\xrightarrow{K_{DE}}$ | `pk one_cpt_oral(cl=KDE, v=V1, ka=KA)`, Form C readout |
| Linear K-PD driving a turnover model | $\frac{dR}{dt} = k_{in}(1 \pm S(K_{DE} A)) - k_{out} R$ | `[odes]` with `init(resp) = KIN / KOUT` |
| Nonlinear K-PD (Ooi et al. 2020) | $\frac{dA}{dt} = -\frac{V_{max} A}{K_M^* + A}$; drive $\frac{A}{A_{50} + A}$ | `[odes]`, `KM` fixed |

## Linear K-PD with a direct effect

The virtual compartment eliminates at the first-order rate $K_{DE}$. Its elimination rate $K_{DE} \cdot A$, in dose units per time, is the “apparent rate in” that drives the effect, and $EDK_{50}$ is the rate that gives half the maximal effect. With the volume fixed to 1, the closed-form one-compartment model does the kinetics, and the Form C readout sees `central` as the amount $A$:

``` ferx
[individual_parameters]
  KDE   = TVKDE * exp(ETA_KDE)
  E0    = TVE0 * exp(ETA_E0)
  EMAX  = TVEMAX
  EDK50 = TVEDK50 * exp(ETA_EDK50)
  V1    = 1                  # the virtual compartment has no volume to estimate

[structural_model]
  pk one_cpt_iv(cl=KDE, v=V1)

[scaling]
  y = E0 + EMAX * KDE * central / (EDK50 + KDE * central)
```

A sigmoid (Hill) response is `y = E0 + EMAX * (KDE * central)^GAM / (EDK50^GAM + (KDE * central)^GAM)`. An inhibitory response swaps the sign or uses `E0 * (1 - IMAX * ...)`. This is the whole of `examples/kpd_linear_emax.ferx`.

For an extravascular dose, use `pk one_cpt_oral(cl=KDE, v=V1, ka=KA)` with the same readout. Response data alone cannot tell which of `KA` and `KDE` is the faster one (flip-flop), so bound or fix one of them, or give them starting values on the side you believe.

## EDK50 or A50

Under linear elimination $EDK_{50} = CL \cdot EC_{50}$, and dividing by $K_{DE} = CL / V$ gives the amount at half the maximal effect, $A_{50} = EDK_{50} / K_{DE} = V \cdot EC_{50}$. So

$$\frac{K_{DE} A}{EDK_{50}} = \frac{A}{A_{50}} = \frac{C}{EC_{50}},$$

and the linear K-PD is exactly a one-compartment PK-PD model with $V$ and $F$ folded into the potency. Either parameterisation fits the same model:

``` ferx
[scaling]
  y = E0 + EMAX * central / (A50 + central)
```

**Under nonlinear elimination they are not the same.** With Michaelis–Menten elimination the clearance depends on the amount, so $EDK_{50} = CL \cdot EC_{50}$ is no longer a constant. González-Sales et al. (2017) found K-PD biased for drugs with nonlinear elimination; Ooi et al. (2020) showed that the bias comes from the $EDK_{50}$ parameterisation, and that driving the effect by amount through $A_{50}$ was unbiased and precise (ΔAIC ≈ 435 in their simulation study).

| Elimination | Use                                 |
|-------------|-------------------------------------|
| Linear      | $EDK_{50}$ or $A_{50}$ (equivalent) |
| Nonlinear   | $A_{50}$ only, with $K_M^*$ fixed   |

`tests/kpd_models.rs` pins both halves: the two forms give the same objective under linear elimination and a different one under Michaelis–Menten elimination. This is also why ferx has no `kpd(...)` shorthand: it would build the $EDK_{50}$ form into the syntax.

## K-PD driving a turnover model

A virtual compartment can drive an indirect-response (turnover) model instead of a direct effect (Jacqmin et al. 2007; Gabrielsson, Jusko & Alari 2000). The response is a second ODE state, and starts at its baseline $R(0) = k_{in}/k_{out}$:

``` ferx
[individual_parameters]
  KDE  = TVKDE * exp(ETA_KDE)
  BASE = TVBASE * exp(ETA_BASE)
  KOUT = TVKOUT
  EMAX = TVEMAX
  EDK50 = TVEDK50
  KIN  = BASE * KOUT

[structural_model]
  ode(states=[virt, resp])

[odes]
  init(resp) = BASE
  d/dt(virt) = -KDE * virt
  d/dt(resp) = KIN - KOUT * (1 + EMAX * KDE * virt / (EDK50 + KDE * virt)) * resp

[scaling]
  y = resp
```

This is `examples/kpd_idr.ferx` (stimulated loss). The other three turnover forms (inhibited or stimulated production, inhibited loss) move the drug term to the other factor or flip its sign. Parameterise with the baseline, not $k_{in}$, so that the baseline carries its own between-subject variability.

## Nonlinear K-PD: A50, with KM fixed

With Michaelis–Menten elimination, write the virtual compartment in `[odes]` and drive the effect by amount through $A_{50}$:

``` ferx
[individual_parameters]
  VMAX = TVVMAX * exp(ETA_VMAX)
  A50  = TVA50 * exp(ETA_A50)
  BASE = TVBASE * exp(ETA_BASE)
  KOUT = TVKOUT
  IMAX = TVIMAX
  KM   = 1                   # fixed: not identifiable from response data
  KIN  = BASE * KOUT

[structural_model]
  ode(states=[virt, resp])

[odes]
  init(resp) = BASE
  d/dt(virt) = -VMAX * virt / (KM + virt)
  d/dt(resp) = KIN * (1 - IMAX * virt / (A50 + virt)) - KOUT * resp

[scaling]
  y = resp
```

$K_M^*$ is the Michaelis constant in amount units ($K_M \cdot V$). Without concentrations $V_{max}$ and $K_M^*$ are strongly correlated (ρ ≈ 0.82–0.88 in Ooi et al. 2020), which is why that study fixed $K_M^*$ to 1. This is `examples/kpd_nonlinear_a50.ferx`.

## Limitations

A K-PD model trades the PK data it does not have for assumptions. State them when you report one:

- **F and V cannot be estimated.** $EDK_{50}$ mixes PK and PD, so a covariate on it can be either, and a change of formulation or food shifts the apparent $EDK_{50}$.
- **Between-subject variability is overestimated**, because PK and PD variability are lumped together.
- $K_{DE}$ and $k_{out}$ can swap or be poorly identified. Separating them needs 3–4 dose levels across the Emax range, the onset and the offset of the effect, and ideally repeated doses or several routes (Gabrielsson et al. 2000).
- **Extrapolating to other routes or schedules** needs great caution (Jacqmin et al. 2007). Full PK-PD remains the reference when it can be identified, and a sparse PK design can beat PD-only sampling (González-Sales et al. 2017).
- **A separate effect compartment** ($k_{e0}$) on top of the virtual compartment is rarely identifiable.

## NONMEM comparison

Two anchors under `nonmem_anchor/` check that ferx fits these models the way NONMEM 7.5.1 does. Both datasets come from NONMEM’s own `$SIMULATION`: 36 subjects in three dose groups (10, 30 and 100 mg), two doses each, responses only. The second dose lands on a residual amount. The fits are FOCEI from starting values deliberately off the truth.

- **Linear K-PD** (`kpd_linear.ctl`, ADVAN1 with `V = 1`; the ferx twin is `examples/kpd_linear_emax.ferx`, on the closed form).
- **Nonlinear K-PD driving a turnover model** (`kpd_nonlinear_idr.ctl`, ADVAN13 with `A_0(2)` as the baseline; the ferx twin is `examples/kpd_nonlinear_a50.ferx`).

|  | ferx | NONMEM 7.5.1 |
|----|----|----|
| **Linear K-PD** OFV | 1157.962888 | 1157.962898 |
| $K_{DE}$ / $E_0$ / $E_{max}$ / $EDK_{50}$ | 0.103499 / 50.5379 / 39.2300 / 1.85562 | 0.103501 / 50.5376 / 39.2300 / 1.85566 |
| ω² $K_{DE}$ / $E_0$ / $EDK_{50}$ | 0.059937 / 0.069045 / 0.146796 | 0.059908 / 0.069041 / 0.147043 |
| SE $K_{DE}$ / $E_0$ / $E_{max}$ / $EDK_{50}$ | 0.00633 / 2.294 / 1.609 / 0.1767 | 0.00631 / 2.275 / 1.595 / 0.1753 |
| **Nonlinear K-PD** OFV | 2011.928025 | 2011.928413 |
| $V_{max}$ / $A_{50}$ / BASE / $k_{out}$ / $I_{max}$ | 1.04215 / 8.70409 / 100.231 / 0.098822 / 0.783471 | 1.04232 / 8.70613 / 100.198 / 0.098816 / 0.783503 |
| ω² $V_{max}$ / $A_{50}$ / BASE | 0.093357 / 0.058877 / 0.041432 | 0.093362 / 0.058491 / 0.041432 |

Both NONMEM runs stop with `ROUNDING ERRORS (ERROR=134)` on a flat optimum, and ferx’s objective ends slightly lower in both. At NONMEM’s final estimates, ferx’s objective is within 1.4e-7 (linear) and 9.2e-6 (nonlinear) of NONMEM’s, and every subject’s EBE within 4e-6. NONMEM’s `$COV` step aborts on the nonlinear run, so only the linear standard errors are compared (ferx’s are `R⁻¹`, as `$COV MATRIX=R`).

The nonlinear example sets `ode_reltol = 1e-8`. At the default `1e-4` its objective is 0.0116 too high, and the gap closes at `1e-8`; see [Is the OFV settled at the tolerance?](../model-file/ode-models.llms.md#ofv-tolerance-check).

`tests/kpd_nonmem_anchor.rs` evaluates ferx at NONMEM’s final estimates on every pull request (objective and every subject’s EBEs), and runs the free fits nightly.

## References

- Jacqmin P, Snoeck E, van Schaick EA, et al. Modelling response time profiles in the absence of drug concentrations: definition and performance evaluation of the K-PD model. *J Pharmacokinet Pharmacodyn* 2007;34(1):57–85. [doi:10.1007/s10928-006-9035-z](https://doi.org/10.1007/s10928-006-9035-z)
- Gabrielsson J, Jusko WJ, Alari L. Modeling of dose-response-time data: four examples of estimating the turnover parameters and generating kinetic functions from response profiles. *Biopharm Drug Dispos* 2000;21(2):41–52.
- Gabrielsson J, Andersson R, Jirstrand M, Hjorth S. Dose-response-time data analysis: an underexploited trinity. *Pharmacol Rev* 2019;71(1):89–122. [doi:10.1124/pr.118.015750](https://doi.org/10.1124/pr.118.015750)
- González-Sales M, Nekka F, Tanguay M, Tremblay PO, Li J. Modelling the dose–response relationship: the fair share of pharmacokinetic and pharmacodynamic information. *Br J Clin Pharmacol* 2017;83(6):1240–1251. [doi:10.1111/bcp.13225](https://doi.org/10.1111/bcp.13225)
- Ooi QX, Hasegawa C, Duffull SB, Wright DFB. Kinetic-pharmacodynamic model for drugs with non-linear elimination: parameterisation matters. *Br J Clin Pharmacol* 2020;86(2):196–198. [doi:10.1111/bcp.14154](https://doi.org/10.1111/bcp.14154)
- Hamberg AK, et al. A pharmacometric model describing the relationship between warfarin dose and INR response with respect to variations in CYP2C9, VKORC1, and age. *Clin Pharmacol Ther* 2010;87(6):727–734.
