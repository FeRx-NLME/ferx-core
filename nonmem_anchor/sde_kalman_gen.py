#!/usr/bin/env python3
"""Write sde_kalman.csv and sde_kalman_{focei,laplace,nomean}.ctl: the #1285 anchor.

Run from nonmem_anchor/. A one-compartment IV bolus over amounts with system noise on the
central state, `dA = -(CL/V)·A dt + sqrt(Q) dW`, observed with additive error of variance R.
The data are drawn from that SDE (exact discretisation, seed 1285). NONMEM has no Kalman
filter, so the control stream writes the scalar filter in `$PRED`, unrolled: every
observation row carries the subject's earlier observation times and values (`T1..T5`,
`Y1..Y5`) and its own index `J`, and `$PRED` runs the filter from the dose to that row,
assimilating `Y1..Y(J-1)`. Each row's prediction is then a function of THETA and ETA alone,
so NONMEM's ETA-derivatives are exact. Between records the scalar filter is closed form:
`x ← x·e^{-kΔ}`, `P ← P·e^{-2kΔ} + Q/(2k)·(1 − e^{-2kΔ})`.

`sde_kalman_nomean.ctl` is the control: the same filter without the mean update (the
covariance-only filter ferx ran before #1285), scored with the Laplace objective.
"""
import math
import random

N_OBS = 5
TIMES = [1.0, 2.0, 4.0, 6.0, 8.0]
CL, V, Q, R, OMEGA = 5.0, 50.0, 0.5, 0.25, 0.09


def simulate(rng):
    k = CL * math.exp(rng.gauss(0.0, math.sqrt(OMEGA))) / V
    x, t0, ys = 100.0, 0.0, []
    for t in TIMES:
        e = math.exp(-k * (t - t0))
        x = x * e + rng.gauss(0.0, math.sqrt(Q / (2 * k) * (1 - e * e)))
        ys.append(round(x + rng.gauss(0.0, math.sqrt(R)), 4))
        t0 = t
    return ys


def csv(rows):
    cols = ["ID", "TIME", "DV", "EVID", "AMT", "CMT", "MDV", "J"]
    cols += [f"T{i}" for i in range(1, N_OBS + 1)] + [f"Y{i}" for i in range(1, N_OBS + 1)]
    out = [",".join(cols)]
    for r in rows:
        out.append(",".join(str(r[c]) for c in cols))
    return "\n".join(out) + "\n"


def pred(mean_update=True):
    lines = [
        "$PRED",
        "  CL = THETA(1) * EXP(ETA(1))",
        "  V  = THETA(2)",
        "  QD = THETA(3)",
        "  RV = THETA(4)",
        "  K  = CL / V",
        "  X  = 100",
        "  P  = 0",
        "  TP = 0",
    ]
    for i in range(1, N_OBS + 1):
        lines += [
            f"  IF (J.GE.{i}) THEN",
            f"    E1 = EXP(-K * (T{i} - TP))",
            "    X  = X * E1",
            "    P  = P * E1 * E1 + QD / (2 * K) * (1 - E1 * E1)",
            f"    TP = T{i}",
            "  ENDIF",
            f"  IF (J.GT.{i}) THEN",
            "    S = P + RV",
            f"    X = X + P / S * (Y{i} - X)" if mean_update else "    X = X",
            "    P = P * RV / S",
            "  ENDIF",
        ]
    lines += ["  IPRED = X", "  W = SQRT(P + RV)", "  Y = IPRED + W * EPS(1)"]
    return "\n".join(lines) + "\n"


def ctl(name, est, mean_update=True):
    cols = " ".join([f"T{i}" for i in range(1, N_OBS + 1)] + [f"Y{i}" for i in range(1, N_OBS + 1)])
    return (
        f"$PROBLEM {name}  1-cpt IV SDE, scalar Kalman filter in $PRED (#1285)\n"
        f"$INPUT ID TIME DV EVID=DROP AMT CMT=DROP MDV J {cols}\n"
        "$DATA sde_kalman.csv IGNORE=@\n"
        + pred(mean_update)
        + f"$THETA (0.1, {CL}, 50)    ; TVCL\n"
        f"$THETA {V} FIX             ; TVV\n"
        f"$THETA {Q} FIX             ; DIFF_CENTRAL (Q)\n"
        f"$THETA {R} FIX             ; ADD variance (R)\n"
        f"$OMEGA {OMEGA}\n"
        "$SIGMA 1 FIX\n"
        f"$ESTIMATION {est} MAXEVAL=0 POSTHOC NOABORT PRINT=1 SIGL=12\n"
        f"$TABLE ID TIME IPRED W ETA1 NOPRINT ONEHEADER FILE={name}.tab FORMAT=,1PE17.10\n"
    )


def main():
    rng = random.Random(1285)
    rows = []
    for i in range(1, 9):
        ys = simulate(rng)
        wide = {f"T{j + 1}": TIMES[j] for j in range(N_OBS)}
        wide.update({f"Y{j + 1}": ys[j] for j in range(N_OBS)})
        rows.append(dict(ID=i, TIME=0.0, DV=0, EVID=1, AMT=100, CMT=1, MDV=1, J=0, **wide))
        for j, (t, y) in enumerate(zip(TIMES, ys), start=1):
            rows.append(dict(ID=i, TIME=t, DV=y, EVID=0, AMT=0, CMT=1, MDV=0, J=j, **wide))
    open("sde_kalman.csv", "w").write(csv(rows))
    open("sde_kalman_focei.ctl", "w").write(ctl("sde_kalman_focei", "METHOD=1 INTERACTION"))
    open("sde_kalman_laplace.ctl", "w").write(
        ctl("sde_kalman_laplace", "METHOD=1 LAPLACIAN INTERACTION")
    )
    open("sde_kalman_nomean.ctl", "w").write(
        ctl("sde_kalman_nomean", "METHOD=1 LAPLACIAN INTERACTION", mean_update=False)
    )


if __name__ == "__main__":
    main()
