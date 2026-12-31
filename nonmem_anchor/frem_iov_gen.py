#!/usr/bin/env python3
"""Simulate frem_iov.csv: oral one-compartment, FREM WT and AGE, kappa on CL, 3 occasions."""
import math
import random

random.seed(20261230)
TVCL, TVV, TVKA, WT, AGE = 0.134, 8.0, 1.0, 70.0, 40.0
# SDs and correlations of (ETA_CL, ETA_V, ETA_KA) with the two covariates.
sd = [0.25, 0.20, 0.50, 12.0, 10.0]
corr = {(0, 3): 0.6, (1, 3): 0.5, (0, 4): -0.3}
cov = [[sd[i] * sd[j] * (1.0 if i == j else corr.get((min(i, j), max(i, j)), 0.0)) for j in range(5)] for i in range(5)]
L = [[0.0] * 5 for _ in range(5)]
for i in range(5):
    for j in range(i + 1):
        s = cov[i][j] - sum(L[i][k] * L[j][k] for k in range(j))
        L[i][j] = math.sqrt(s) if i == j else s / L[j][j]

rows = ["ID,TIME,DV,EVID,AMT,CMT,RATE,MDV,FREMTYPE,OCC"]
for sid in range(1, 61):
    z = [random.gauss(0, 1) for _ in range(5)]
    eta = [sum(L[i][k] * z[k] for k in range(i + 1)) for i in range(5)]
    rows.append(f"{sid},0,{WT + eta[3]:.3f},0,.,2,0,0,100,1")
    rows.append(f"{sid},0,{AGE + eta[4]:.3f},0,.,2,0,0,200,1")
    depot, central, now = 0.0, 0.0, 0.0
    v, ka = TVV * math.exp(eta[1]), TVKA * math.exp(eta[2])
    for occ in range(1, 4):
        ke = TVCL * math.exp(eta[0] + random.gauss(0, math.sqrt(0.03))) / v
        start = 168.0 * (occ - 1)
        dosed = False
        for dt in [0.0, 1.0, 3.0, 8.0, 24.0, 48.0, 96.0]:
            t = start + dt
            h = t - now
            central = central * math.exp(-ke * h) + depot * ka / (ka - ke) * (math.exp(-ke * h) - math.exp(-ka * h))
            depot *= math.exp(-ka * h)
            now = t
            if not dosed:
                rows.append(f"{sid},{t:g},.,1,100,1,0,1,0,{occ}")
                depot += 100.0
                dosed = True
            else:
                y = central / v * (1.0 + random.gauss(0, 0.1))
                rows.append(f"{sid},{t:g},{y:.4f},0,.,2,0,0,0,{occ}")
print("\n".join(rows))
