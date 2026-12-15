#!/usr/bin/env python3
"""Generate nonmem_anchor/reset_clock_tad.csv (#3612, #3611): TAFD and TAD in [odes] after a
reset that restarts TIME.

Two periods per subject, period 2 restarting TIME at 0. Each period has two IV boluses of 100,
so TAD != TAFD after the second. Two layouts of period 2:

  IDs  1-10  A: an EVID=4 row at 0 restarts TIME and doses; second dose at 6.
  IDs 11-20  B: an EVID=3 row at 0 restarts TIME; observations at 1 and 2 before the
               period's first dose at 3 (the restarted pre-dose window); second dose at 9.

Period 1 is the same in both: doses at 0 and 6. A constant input KIN keeps the amount
non-zero before a period's first dose, so the clock read there moves the objective.

The rule under test: a restart starts a new dose history. Inside a period
  TAFD = T - (the period's first dose time),
  TAD  = T - (the period's last dose time before T), or T - (the period's first dose time)
         before that dose (negative, ferx's pre-first-dose convention),
with T the restarted clock. Two columns carry the per-record anchors for $DES:

  FDT  the period's first dose time
  LDT  the TAD anchor over the integration interval that ends at this record: the latest
       dose of the period strictly before this record's TIME, else FDT

NONMEM uses a record's $PK values over the interval that ends at it, so $DES reads both as
constants over every interval and its right-hand side is smooth there. ferx ignores the two
columns and reads its own TAFD / TAD built-ins.

Stdlib only, seeded, so the file regenerates byte for byte:

    python3 make_reset_clock_tad.py      # from nonmem_anchor/
"""

import math
import random

TVCL, TVV, KIN, S_TAFD, S_TAD = 2.0, 20.0, 2.0, 0.01, 0.03
OM_CL, OM_V = 0.09, 0.04
SIG_PROP, SIG_ADD = 0.01, 0.0001

PERIOD1 = {"doses": [0.0, 6.0], "obs": [1, 3, 5, 7, 9, 12, 18, 23], "evid0": 1}
LAYOUT = {
    "A": {"doses": [0.0, 6.0], "obs": [1, 3, 5, 7, 9, 12, 18, 23], "evid0": 4},
    "B": {"doses": [3.0, 9.0], "obs": [1, 2, 4, 6, 8, 10, 12, 15, 20, 23], "evid0": 3},
}


def fmt(x):
    if x is None:
        return "."
    return "%d" % x if float(x).is_integer() else "%.6g" % x


def period_rows(p):
    """(time, kind) rows of one period in file order; kind is 'reset', 'dose' or 'obs'."""
    rows = []
    if p["evid0"] == 3:
        rows.append((0.0, "reset"))
    rows += [(t, "dose") for t in p["doses"]]
    rows += [(float(t), "obs") for t in p["obs"]]
    order = {"reset": 0, "dose": 1, "obs": 2}
    return sorted(rows, key=lambda r: (r[0], order[r[1]]))


def anchors(p, t):
    fdt = p["doses"][0]
    before = [d for d in p["doses"] if d < t]
    return fdt, (max(before) if before else fdt)


def advance(a, t0, t1, cl, v, fdt, ldt, h=1e-3):
    """RK4 of dA/dt = KIN - CL/V*(1 + S_TAFD*(T-FDT) + S_TAD*(T-LDT))*A over [t0, t1]."""

    def f(t, a):
        return KIN - cl / v * (1 + S_TAFD * (t - fdt) + S_TAD * (t - ldt)) * a

    n = max(1, int(math.ceil((t1 - t0) / h)))
    h = (t1 - t0) / n
    t = t0
    for _ in range(n):
        k1 = f(t, a)
        k2 = f(t + h / 2, a + h / 2 * k1)
        k3 = f(t + h / 2, a + h / 2 * k2)
        k4 = f(t + h, a + h * k3)
        a += h / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
        t += h
    return a


def main():
    rng = random.Random(3612)
    out = ["ID,TIME,DV,AMT,EVID,CMT,MDV,FDT,LDT"]
    for sid in range(1, 21):
        cl = TVCL * math.exp(rng.gauss(0, math.sqrt(OM_CL)))
        v = TVV * math.exp(rng.gauss(0, math.sqrt(OM_V)))
        for p in (PERIOD1, LAYOUT["A" if sid <= 10 else "B"]):
            a, t_prev = 0.0, 0.0  # a period starts from zero: the subject start or a reset
            for t, kind in period_rows(p):
                fdt, ldt = anchors(p, t)
                a = advance(a, t_prev, t, cl, v, fdt, ldt)
                t_prev = t
                if kind == "reset":
                    out.append(f"{sid},{fmt(t)},.,.,3,1,1,{fmt(fdt)},{fmt(ldt)}")
                elif kind == "dose":
                    evid = p["evid0"] if (t == p["doses"][0] and p is not PERIOD1) else 1
                    if p["evid0"] == 3:
                        evid = 1
                    a += 100.0
                    out.append(f"{sid},{fmt(t)},.,100,{evid},1,1,{fmt(fdt)},{fmt(ldt)}")
                else:
                    c = a / v
                    dv = c * (1 + rng.gauss(0, math.sqrt(SIG_PROP))) + rng.gauss(
                        0, math.sqrt(SIG_ADD)
                    )
                    out.append(f"{sid},{fmt(t)},{dv:.6g},.,0,1,0,{fmt(fdt)},{fmt(ldt)}")
    with open("reset_clock_tad.csv", "w") as f:
        f.write("\n".join(out) + "\n")


if __name__ == "__main__":
    main()
