#!/usr/bin/env python3
"""Synthetic PK/PD data: oral 1-cpt PK driving an indirect response on KIN (#2976).

An analogue of the turnover model a collaborator reported on #2976 (FOCEI; 1-cpt PK plus an
indirect response; residual SDs landing on their lower bounds). Fitted by pd_turnover.ferx here.

    depot' = -KA depot;  central' = KA depot - CL/V central;  C = central / V
    R' = KIN (1 - IMAX C / (IC50 + C)) - KOUT R,   R(0) = KIN / KOUT

IIV (log-normal) on CL, V, KIN and KOUT; proportional PK error, additive PD error.
40 subjects, 100 mg at 0, 24 and 48 h, PK at 0.5-72 h (CMT 2), PD at 0-120 h (CMT 3).
Plain Python (RK4), never runs ferx, deterministic given SEED.
Writes pd_turnover.csv next to this script; `sim_pd_turnover.py OUT.csv SEED N` writes another draw.
"""
import csv, math, os, random, sys

TRUE = dict(CL=5.0, V=50.0, KA=1.0, KIN=10.0, KOUT=0.1, IMAX=0.8, IC50=1.0)
OMEGA_SD = dict(CL=0.3, V=0.3, KIN=0.25, KOUT=0.25)
PK_PROP_SD, PD_ADD_SD = 0.10, 2.0
DOSES = [(0.0, 100.0), (24.0, 100.0), (48.0, 100.0)]
PK_T = [0.5, 1, 2, 4, 8, 12, 24.5, 26, 48.5, 50, 72]
PD_T = [0, 4, 8, 12, 24, 36, 48, 60, 72, 96, 120]
SEED, N_SUBJECTS = 2976, 40
DT = 0.02


def deriv(y, p):
    depot, central, r = y
    c = central / p["V"]
    return (
        -p["KA"] * depot,
        p["KA"] * depot - p["CL"] / p["V"] * central,
        p["KIN"] * (1.0 - p["IMAX"] * c / (p["IC50"] + c)) - p["KOUT"] * r,
    )


def rk4(y, p, h):
    k1 = deriv(y, p)
    k2 = deriv([a + 0.5 * h * b for a, b in zip(y, k1)], p)
    k3 = deriv([a + 0.5 * h * b for a, b in zip(y, k2)], p)
    k4 = deriv([a + h * b for a, b in zip(y, k3)], p)
    return [a + h / 6 * (b + 2 * c + 2 * d + e) for a, b, c, d, e in zip(y, k1, k2, k3, k4)]


def main(out, seed, n):
    rnd = random.Random(seed)
    rows = []
    for i in range(1, n + 1):
        p = dict(TRUE)
        for k, sd in OMEGA_SD.items():
            p[k] = TRUE[k] * math.exp(rnd.gauss(0, sd))
        events = [(t, 0, a) for t, a in DOSES]
        events += [(t, 1, None) for t in PK_T] + [(t, 2, None) for t in PD_T]
        events.sort(key=lambda e: (e[0], e[1] != 0))  # a dose at t precedes a sample at t
        y, t_now = [0.0, 0.0, p["KIN"] / p["KOUT"]], 0.0
        for t, kind, amt in events:
            steps = max(1, int(round((t - t_now) / DT)))
            for _ in range(steps if t > t_now else 0):
                y = rk4(y, p, (t - t_now) / steps)
            t_now = t
            if kind == 0:
                y[0] += amt
                rows.append(dict(ID=i, TIME=t, DV=".", EVID=1, AMT=amt, CMT=1, MDV=1))
            elif kind == 1:
                dv = max(y[1] / p["V"] * (1 + rnd.gauss(0, PK_PROP_SD)), 1e-3)
                rows.append(dict(ID=i, TIME=t, DV=float(f"{dv:.5g}"), EVID=0, AMT=".", CMT=2, MDV=0))
            else:
                dv = y[2] + rnd.gauss(0, PD_ADD_SD)
                rows.append(dict(ID=i, TIME=t, DV=round(dv, 4), EVID=0, AMT=".", CMT=3, MDV=0))
    with open(out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["ID", "TIME", "DV", "EVID", "AMT", "CMT", "MDV"], lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


if __name__ == "__main__":
    if len(sys.argv) > 1:
        main(sys.argv[1], int(sys.argv[2]), int(sys.argv[3]))
    else:
        main(os.path.join(os.path.dirname(os.path.abspath(__file__)), "pd_turnover.csv"), SEED, N_SUBJECTS)
