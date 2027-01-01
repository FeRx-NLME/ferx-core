- SAEM: `saem_kernel` takes a set of kernels by its name, `ferx` or `nonmem`, or your own list with
  the number of each per iteration, such as `[population 2, hmc 1, componentwise 1]`. The kernels
  are `population`, `past`, `jump`, `hmc`, `random_walk` and `componentwise`. The fit reports which ran and
  the share of each that was accepted (`saem_kernels`). Proposals from the population let a chain
  cross between far apart parts of a posterior, and `jump` moves a subject between the modes found for it: with
  one late sample per subject `hmc` alone ended 5.9 above the best −2 log L on average, `ferx` 0.3.
  A bare `saem_kernel = hmc` is refused; use
  `ferx`, or `[hmc 1]` for that kernel alone. The default stays `rw` (#PR-TODO).
