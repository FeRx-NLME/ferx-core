# License

ferx is not under one license. Most of it is MIT; the model-search crate is LGPL-3.0-or-later; and the `ferx` binary links both, plus third-party code.

## Which part is under which license

| Part | License | Where the text is |
|----|----|----|
| `ferx-core` (the engine) | MIT | `LICENSE` |
| `ferx-tools` (bootstrap, GAM screening) | MIT | `crates/ferx-tools/LICENSE` |
| `ferx-cli` source | MIT | `crates/ferx-cli/LICENSE` |
| `ferx-search` (modelsearch, covsearch, iivsearch, iovsearch, ruvsearch, allometry, amd, globalsearch) | LGPL-3.0-or-later | `crates/ferx-search/COPYING.LESSER`, `COPYING`, `NOTICE` |
| The `ferx` binary | MIT and LGPL parts, plus third-party notices | `ferx --licenses` |
| `data/mbma_naproxen.csv` (test data only) | CC BY-NC 4.0 | `data/mbma_naproxen.LICENSE` |
| `tests/data/mbma_canakinumab/mbma_canakinumab.csv` (test data only) | CC BY-NC-ND 4.0, included by the authors’ permission, which covers ferx-core and the ferx R package only (not forks or mirrors) | `tests/data/mbma_canakinumab/NOTICE.md` |

The root `LICENSE` file states the same split. Everything under `crates/ferx-search` is LGPL, including its tests and test fixtures. The scripts under `tools/pharmpy-*`, which run Pharmpy to produce those fixtures, are MIT: they call Pharmpy as a program and contain none of its code.

### Why ferx-search is LGPL

The search tools follow the behaviour of [Pharmpy](https://github.com/pharmpy/pharmpy) (LGPL-3.0-or-later), and parts of them were written with its source as a reference. The crate’s `NOTICE` records this. The LGPL version 3 is a set of additional permissions on top of the GNU GPL version 3, so the crate ships both texts.

The global search (`ferx globalsearch`) is modelled on the ideas of [pyDarwin](https://github.com/certara/pyDarwin) (GPL-3.0, Certara). It is an independent reimplementation, not a port: it takes pyDarwin’s option names and default penalty numbers from its published documentation, and contains no code translated from pyDarwin or from DEAP, the GA library pyDarwin builds on. It is not affiliated with or endorsed by Certara. The NOTICE records this too, and [Global model search](tools/global-search.llms.md#compared-with-pydarwin) lists where the two differ.

`ferx-core` and `ferx-tools` never depend on `ferx-search`, so their source stays MIT.

## The ferx binary

`ferx` is built from all four crates. Its own source (`crates/ferx-cli`) is MIT, but it statically links `ferx-search`, so a copy of the binary carries the LGPL terms for that part. It also links the NLopt C library, whose Luksan routines (including L-BFGS) are LGPL-2.1-or-later; the `nlopt` crate declares only MIT, so crate metadata alone would miss this.

`ferx --licenses` prints everything a binary has to carry: the MIT license, the LGPL-3.0 and GPL-3.0 texts, the `ferx-search` notice, how to rebuild the binary, and the notices of every third-party crate it links. The third-party part is generated from `Cargo.lock` by `tools/third-party-notices.py` into `crates/ferx-cli/THIRD-PARTY-NOTICES.txt`; the `Licenses` CI job fails when it is stale.

The R package (ferx-r) links `ferx-search` the same way and documents its own notices.
