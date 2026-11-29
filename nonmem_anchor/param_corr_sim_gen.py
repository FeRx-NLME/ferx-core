#!/usr/bin/env python3
"""Regenerate param_corr_sim.csv, or summarise NONMEM's simulated table (#3256).

Run from nonmem_anchor/.

  param_corr_sim_gen.py            writes param_corr_sim.csv (N subjects, one record each)
  param_corr_sim_gen.py sim.tab    prints the Pearson correlation of (CL, V), (CL2, V2), (CL3, V3)
                                   over the subproblems of the table param_corr_sim.ctl
                                   writes: mean, SD and SE of the mean
  param_corr_sim_gen.py simneg.tab neg
                                   the same for param_corr_neg_sim.ctl's pairs
                                   (CL, V), (CL2, V2) and (CL3, V3) (#3262)

The two correlations are what `src/api/tests/tests_param_corr.rs` compares against
`compute_param_corr`'s log-normal x additive and log-normal x log-normal formulas.
"""
import math
import sys

N = 100000


def pearson(xs, ys):
    n = len(xs)
    mx, my = sum(xs) / n, sum(ys) / n
    sxy = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
    sxx = sum((x - mx) ** 2 for x in xs)
    syy = sum((y - my) ** 2 for y in ys)
    return sxy / math.sqrt(sxx * syy)


PAIRS = [
    ("CL, V   log-normal x additive  ", 1, 2),
    ("CL2, V2 log-normal x log-normal", 3, 4),
    ("CL3, V3 log-normal x additive, unequal variances", 5, 6),
]
NEG_PAIRS = [
    ("CL, V   log-normal x negated log-normal", 1, 2),
    ("CL2, V2 log-normal x negated additive", 3, 4),
    ("CL3, V3 log-normal x log-normal with a negative factor", 5, 6),
]


def summarise(path, pairs):
    rows = [list(map(float, line.split())) for line in open(path) if line.strip()]
    assert len(rows) % N == 0, len(rows)
    reps = [rows[k : k + N] for k in range(0, len(rows), N)]
    for label, a, b in pairs:
        rs = [pearson([r[a] for r in rep], [r[b] for r in rep]) for rep in reps]
        m = sum(rs) / len(rs)
        sd = math.sqrt(sum((r - m) ** 2 for r in rs) / (len(rs) - 1))
        print(f"corr({label}): mean {m:.6f}, SD {sd:.6f}, SE of mean {sd / math.sqrt(len(rs)):.6f}, "
              f"{len(rs)} subproblems of {N}")


if __name__ == "__main__":
    if len(sys.argv) > 1:
        summarise(sys.argv[1], NEG_PAIRS if sys.argv[2:] == ["neg"] else PAIRS)
    else:
        with open("param_corr_sim.csv", "w") as f:
            f.write("ID,TIME,DV\n")
            for i in range(1, N + 1):
                f.write(f"{i},0,0\n")
