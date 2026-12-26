# Neural Networks

> **Maturity: experimental** — see [Feature Maturity](../maturity.llms.md) for what this means.

ferx-core has one neural-network extension in this release: the [`[covariate_nn]`](../model-file/covariate-nn.llms.md) block (deep compartment model, DCM). It is behind the `nn` cargo feature, which is off by default. A second extension, low-dimensional neural ODEs (`[dynamics_nn]`), is **not in this release**: a model file containing a `[dynamics_nn]` block is rejected with `E_UNKNOWN_BLOCK`.

This page explains when the neural-network block fits a modeling problem. The [`[covariate_nn]`](../model-file/covariate-nn.llms.md) page is its full reference.

## TL;DR — which one do I need?

| Known PK / PD structure? | Known covariate model? | Use |
|----|----|----|
| Yes (e.g. 2-cpt oral) | Yes | Classical analytical — no NN needed |
| Yes | No / partial | [`[covariate_nn]`](../model-file/covariate-nn.llms.md) (DCM) |
| No / partial | Yes | Not in this release (`[dynamics_nn]` is rejected) |

If you also need *structural uncertainty* — system noise that accumulates between observations regardless of covariates or dynamics — see [`[diffusion]`](../model-file/diffusion.llms.md) (SDE / Extended Kalman Filter). It is orthogonal to the neural-network block.

## The extension point

### `[covariate_nn]` — Deep Compartment Models (DCM)

A neural network replaces the **typical-value covariate model**: instead of writing

    CL = TVCL * (WT / 70)^THETA_WT * (CRCL / 100)^THETA_CRCL * exp(ETA_CL)

you write a network whose inputs are subject covariates and whose outputs are PK typical values, then combine with etas as usual:

    [covariate_nn TYPICAL_PK]
      inputs  = [WT, CRCL]
      outputs = [CL, V1, Q, V2, KA]
      layers  = [16]
      activation = tanh
      output     = softplus

    [individual_parameters]
      CL = TYPICAL_PK.CL * exp(ETA_CL)
      V1 = TYPICAL_PK.V1 * exp(ETA_V1)
      …

The compartmental ODE / analytical solution downstream is unchanged. Etas attach to the *final* PK parameters (not the NN weights), so the inner FOCEI loop runs exactly as it does for an analytical model.

Reference: **Janssen et al. 2022** — *Deep compartment models: a deep learning approach for the reliable prediction of time-series data in pharmacokinetic modeling.* CPT Pharmacometrics Syst Pharmacol 11:934–945. DOI [10.1002/psp4.12808](https://doi.org/10.1002/psp4.12808).

## In this release

- **`[covariate_nn]`** (DCM) fits with the usual estimators, behind the `nn` cargo feature. A fit emits `W_EXPERIMENTAL_NN`.
- **Fit output**: the fit YAML (CLI) and `.fitrx` carry a `neural_networks:` section listing each block, its shape and its weight count.
- **Not in this release**: the `[dynamics_nn]` block (neural ODE terms, Bräm et al. 2025), rejected with `E_UNKNOWN_BLOCK`; and the fixed-effects `method = nn_mse` objective of Janssen et al. 2022.

The Rust-level API (the `CovariateMapper` trait and `MlpMapper`) is already callable today — see `tests/nn_dcm_smoke.rs` for an end-to-end example.
