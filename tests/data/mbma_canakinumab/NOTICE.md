# Canakinumab MBMA data: source and licence

`mbma_canakinumab.csv` in this folder is third-party data. It is **not** covered by
ferx-core's MIT licence.

## Source

Case Study 2 of

> Bracis C, Taneja A, Lyauk YK, Barcomb H, de la Peña A, Cellière G.
> Model-Based Meta-Analysis With MonolixSuite: A Tutorial for Longitudinal
> Categorical and Continuous Data. *CPT Pharmacometrics Syst Pharmacol.*
> 2026;15:e70158. doi:10.1002/psp4.70158 (PMC12896392)

Upstream file: `supplemental/case_study_2/data_9studies.csv` inside the supplement
`PSP4-15-e70158-s002.zip`, sha256
`d71c7e0882e95eae4f096387a95c33ed1c4fa0fe85eb57d317886dee94553b27`. 9 studies,
15 arms, 140 longitudinal ACR20 responder proportions.

## Licence and permission

The article is published under CC BY-NC-ND 4.0
(<https://creativecommons.org/licenses/by-nc-nd/4.0/>), and its supplement carries no
licence of its own. A ferx-layout CSV is an adaptation, which that licence alone
does not allow to be redistributed. In December 2026 Géraldine Cellière, for the
authors, gave the ferx project written permission to include this converted
dataset in the ferx-core GitHub repository and in the ferx R package as a worked
example. Their conditions: document the transformations applied to the original
dataset (see "Derivation" below) and clearly reference the publication (see
"Source" above).

The file is not relicensed under MIT: apart from that permission, it remains
under the article's CC BY-NC-ND 4.0 terms. The permission covers ferx-core and
the ferx R package only; redistributing this file anywhere else (a fork or
mirror of this repository included) is not covered by it. Cite the article
whenever you use it.

## Derivation

`mbma_canakinumab.csv` (sha256
`ecc4a9fb284983c8be7f66b84bf295ffa09ff714f10e8e4d00c962a78c8cf738`) is a mechanical
transformation of the upstream file:

| ferx column | from upstream |
|---|---|
| `ID` | `STUDY`, copied unchanged (the study is the unit of between-study variability) |
| `ARM` | `ARM`, copied unchanged: 0 is the placebo arm (the occasion for the between-arm kappa) |
| `TIME` | `TIME` (weeks) |
| `DV` | `transY / sqrt(Narm)` |
| `NARM` | `Narm` (kappa weight and residual weight) |
| `ABATA`, `ADALI`, `CANAKI` | 1 where `DRUG` is `abata`, `adali`, `canaki`; 0 otherwise (placebo is the reference) |
| `MDV` | `0` |

`DV` is `transY / sqrt(Narm)`, not `logit(Y / 100)`: `transY` is what the published
Monolix run fitted, and `Y` is rounded, so recomputing the logit from it moves the
weighted value by up to 5.5e-3. Every other upstream column (`Y`, `Publication`,
`TRT`, `DRUGinteger`, the three baseline covariates) is dropped; the published final
model (run r03) uses none of them. Rows keep the upstream order (140 rows, no row
added or removed), and `DV` is written at full double precision (Python `repr`
of the float).

The file was produced by `tools/mbma_canakinumab_fetch.py` (its `derive`
function), removed when the data were committed; see that script at commit
`17a50d4b0` of <https://github.com/FeRx-NLME/ferx-core>.
