"""Write the #3366 fixture: a synthetic two-compartment IV bolus dataset whose default
FOCEI fit converges with a near-singular Omega correlation while a lower optimum exists.

Usage: python3 make_data.py <seed> <out.csv> <n_subjects> <obs_per_subject> <omega_V> <omega_V2> <rho_CL_V>
The committed data.csv is `python3 make_data.py 11 data.csv 60 2 0.2 0.4 0.9`
(in 800 seeded draws over several settings, scanned on both platforms, no dataset made the probe warn on both
macOS arm64 and Linux arm64 by much more than its 0.5 threshold; on this one the fit
converges next to a singular Omega on both, and the probe warns on macOS and notes on Linux).

True values: CL 20, V 13, Q 10, V2 9; omega_CL 0.13; proportional error SD 0.16; dose 1000;
each subject is sampled at <obs_per_subject> of 0.25, 0.5, 1, 1.5, 2, 3, 4, 6 h.
"""
import math
import random
import sys

seed = int(sys.argv[1])
out = sys.argv[2]
n = int(sys.argv[3])
nobs = int(sys.argv[4])
wv = float(sys.argv[5])
wv2 = float(sys.argv[6])
rho = float(sys.argv[7])
rng = random.Random(seed)
CL, V, Q, V2 = 20.0, 13.0, 10.0, 9.0
w = 0.13
# cholesky of [[w,c,0],[c,wv,0],[0,0,wv2]]
c = rho * math.sqrt(w * wv)
l11 = math.sqrt(w)
l21 = c / l11
l22 = math.sqrt(wv - l21 * l21)
l33 = math.sqrt(wv2)
times = [0.25, 0.5, 1, 1.5, 2, 3, 4, 6]
rows = ["ID,TIME,DV,EVID,AMT,CMT,RATE,MDV"]
for i in range(1, n + 1):
    z = [rng.gauss(0, 1) for _ in range(3)]
    e = [l11 * z[0], l21 * z[0] + l22 * z[1], l33 * z[2]]
    cl, v, v2 = CL * math.exp(e[0]), V * math.exp(e[1]), V2 * math.exp(e[2])
    k = cl / v
    k12 = Q / v
    k21 = Q / v2
    s = k + k12 + k21
    d = math.sqrt(s * s - 4 * k * k21)
    a = (s + d) / 2
    b = (s - d) / 2
    A = (a - k21) / (a - b) / v
    B = (k21 - b) / (a - b) / v
    dose = 1000.0
    rows.append(f"{i},0,.,1,{dose},1,0,1")
    for t in sorted(rng.sample(times, nobs)):
        f = dose * (A * math.exp(-a * t) + B * math.exp(-b * t))
        y = f * (1 + 0.16 * rng.gauss(0, 1))
        rows.append(f"{i},{t},{y:.5g},0,.,1,0,0")
with open(out, "w") as fh:
    fh.write("\n".join(rows) + "\n")
