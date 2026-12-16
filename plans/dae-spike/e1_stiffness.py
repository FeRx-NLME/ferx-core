"""E1: full TMDD (stiff as kon grows) vs the quasi-equilibrium DAE reduced by nested Newton.

Full model (Mager & Jusko 2001), states C, R, RC (concentrations, V folded in):
  dC  = -kel C - kon C R + koff RC
  dR  = ksyn - kdeg R - kon C R + koff RC
  dRC = kon C R - koff RC - kint RC
QE limit (kon, koff -> inf, KD = koff/kon fixed): differential Ctot, Rtot; algebraic C:
  0 = C - Ctot + Rtot*C/(KD + C)            (index-1: dg/dC = 1 + Rtot*KD/(KD+C)^2 > 0)
  dCtot = -kel C - kint (Ctot - C)
  dRtot = ksyn - kdeg (Rtot - (Ctot - C)) - kint (Ctot - C)
"""
import numpy as np, time
from scipy.integrate import solve_ivp

kel, ksyn, kdeg, kint, KD = 0.1, 1.0, 0.2, 0.05, 1.0
R0 = ksyn / kdeg  # 5
dose = 100.0
T = 168.0
tobs = np.array([0.5, 1, 2, 4, 8, 24, 48, 72, 120, 168.0])

def full(kon):
    koff = kon * KD
    def f(t, y):
        C, R, RC = y
        b = kon * C * R - koff * RC
        return [-kel * C - b, ksyn - kdeg * R - b, b - kint * RC]
    def jac(t, y):
        C, R, RC = y
        return [[-kel - kon * R, -kon * C, koff],
                [-kon * R, -kdeg - kon * C, koff],
                [kon * R, kon * C, -koff - kint]]
    return f, jac

def free_c(Ctot, Rtot):
    # Newton on g(C) = C - Ctot + Rtot*C/(KD+C), started from the stable closed-form root.
    B = Ctot - Rtot - KD
    S = np.sqrt(B * B + 4 * KD * Ctot)
    C = 2 * KD * Ctot / (S - B) if B < 0 else 0.5 * (B + S)
    for _ in range(3):
        g = C - Ctot + Rtot * C / (KD + C)
        dg = 1 + Rtot * KD / (KD + C) ** 2
        C -= g / dg
    return C

nrhs_inner = [0]
def qe(t, y):
    Ctot, Rtot = y
    C = free_c(Ctot, Rtot)
    nrhs_inner[0] += 1
    return [-kel * C - kint * (Ctot - C), ksyn - kdeg * (Rtot - (Ctot - C)) - kint * (Ctot - C)]

rt, at = 1e-8, 1e-10
# Reference QE solution
ref = solve_ivp(qe, (0, T), [dose, R0], method="DOP853", rtol=1e-12, atol=1e-14, t_eval=tobs)
Cref = np.array([free_c(a, b) for a, b in ref.y.T])

print(f"{'kon':>8} {'method':>6} {'nfev':>8} {'njev':>5} {'wall ms':>8}  max rel |C_full - C_QE|")
for kon in [1e4, 1e5]:
    f, jac = full(kon)
    # initial binding equilibrium of the predose system: R0 free, no drug -> RC = 0
    y0 = [dose, R0, 0.0]
    for m in ["Radau", "BDF"]:
        t0 = time.perf_counter()
        kw = dict(jac=jac) if m != "RK45" else {}
        s = solve_ivp(f, (0, T), y0, method=m, rtol=rt, atol=at, t_eval=tobs, **kw)
        w = (time.perf_counter() - t0) * 1e3
        err = np.max(np.abs(s.y[0] - Cref) / Cref) if s.success else float("nan")
        print(f"{kon:8.0e} {m:>6} {s.nfev:8d} {getattr(s,'njev',0):5d} {w:8.1f}  {err:.2e}")
t0 = time.perf_counter()
s = solve_ivp(qe, (0, T), [dose, R0], method="RK45", rtol=rt, atol=at, t_eval=tobs)
w = (time.perf_counter() - t0) * 1e3
Cq = np.array([free_c(a, b) for a, b in s.y.T])
print(f"{'QE-DAE':>8} {'RK45':>6} {s.nfev:8d} {0:5d} {w:8.1f}  {np.max(np.abs(Cq-Cref)/Cref):.2e}  (vs its own reference)")
