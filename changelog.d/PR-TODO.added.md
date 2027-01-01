- SAEM: `saem_kernel` takes a set of kernels by its name, `ferx` or `nonmem`, or your own list with
  the number of each per iteration, such as `[population 2, hmc 1, componentwise 1]`. The kernels
  are `population`, `past`, `hmc`, `random_walk` and `componentwise`. The fit reports which ran and
  the share of each that was accepted (`saem_kernels`). Proposals from the population let a chain
  cross between far apart parts of a posterior: with one late sample per subject `hmc` alone ended
  5.8 above the best −2 log L on every seed, `ferx` 0.5. A bare the kernel `hmc` is refused; use
  `ferx`, or `[hmc 1]` for that kernel alone. The default stays `rw` (#PR-TODO).
