import numpy as np
from scipy.integrate import solve_ivp
import importlib.util, sys
rng = np.random.default_rng(11)
KD1, KD2, kint, kS, kdR, kdS, R0, S0 = 1.0, 20.0, 0.05, 0.02, 0.2, 0.1, 5.0, 20.0
def free_c(Ct, Rt, St):
    lo, hi = 0.0, Ct
    C = Ct / (1 + Rt / KD1 + St / KD2)
    for _ in range(200):
        g = C + Rt*C/(KD1+C) + St*C/(KD2+C) - Ct
        if g > 0: hi = C
        else: lo = C
        Cn = C - g / (1 + Rt*KD1/(KD1+C)**2 + St*KD2/(KD2+C)**2)
        if not (lo < Cn < hi): Cn = 0.5*(lo+hi)
        if abs(Cn - C) <= 1e-15*C: return Cn
        C = Cn
    return C
t = [0.5, 1, 2, 4, 8, 24, 48, 72, 120, 168]
rows = ["ID,TIME,DV,EVID,AMT,CMT,MDV"]
for i in range(1, 61):
    dose = [1.0, 10.0, 100.0][(i - 1) % 3]
    kel = 0.1 * np.exp(0.3 * rng.standard_normal())
    def f(_, y):
        Ct, Rt, St = y; C = free_c(Ct, Rt, St)
        RC = Rt*C/(KD1+C); SC = St*C/(KD2+C)
        return [-kel*C - kint*RC - kS*SC, kdR*R0 - kdR*(Rt-RC) - kint*RC, kdS*S0 - kdS*(St-SC) - kS*SC]
    s = solve_ivp(f, (0, 168), [dose, R0, S0], rtol=1e-10, atol=1e-12, t_eval=t, method="DOP853")
    rows.append(f"{i},0,.,1,{dose},1,1")
    for tt, ct in zip(t, s.y[0]):
        rows.append(f"{i},{tt},{ct*np.exp(0.1*rng.standard_normal()):.6g},0,.,1,0")
open(sys.argv[1], "w").write("\n".join(rows) + "\n")
