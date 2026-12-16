"""E2: two targets in quasi-equilibrium (membrane R internalised, soluble S) — free C solves a cubic.
E3: precision of the closed-form binding root vs Newton on the residual.
E4: Newton steps over hyper-dual numbers from the f64 root: order of exactness of the jets.
"""
import numpy as np, time
from fractions import Fraction
from scipy.integrate import solve_ivp

# ---------------- E2 ----------------
kel, kint, kS = 0.1, 0.05, 0.02          # S's complex cleared slowly
ksynR, kdegR, ksynS, kdegS = 1.0, 0.2, 2.0, 0.1
KD1, KD2 = 1.0, 20.0
dose, T = 100.0, 168.0
tobs = np.array([0.5, 1, 2, 4, 8, 24, 48, 72, 120, 168.0])
R0, S0 = ksynR / kdegR, ksynS / kdegS

def free_c(Ct, Rt, St):
    # g(C) = C + Rt C/(KD1+C) + St C/(KD2+C) - Ct, monotone in C; safeguarded Newton.
    lo, hi = 0.0, Ct
    C = Ct / (1 + Rt / KD1 + St / KD2)      # linear-binding start
    for _ in range(60):
        g = C + Rt * C / (KD1 + C) + St * C / (KD2 + C) - Ct
        if g > 0: hi = C
        else: lo = C
        dg = 1 + Rt * KD1 / (KD1 + C) ** 2 + St * KD2 / (KD2 + C) ** 2
        Cn = C - g / dg
        if not (lo < Cn < hi): Cn = 0.5 * (lo + hi)
        if abs(Cn - C) <= 1e-15 * max(C, 1e-300): C = Cn; break
        C = Cn
    return C

def qe(t, y):
    Ct, Rt, St = y
    C = free_c(Ct, Rt, St)
    RC = Rt * C / (KD1 + C); SC = St * C / (KD2 + C)
    return [-kel * C - kint * RC - kS * SC,
            ksynR - kdegR * (Rt - RC) - kint * RC,
            ksynS - kdegS * (St - SC) - kS * SC]

def full(kon):
    k1, k2 = kon * KD1, kon * KD2
    def f(t, y):
        C, R, RC, S, SC = y
        b1 = kon * C * R - k1 * RC; b2 = kon * C * S - k2 * SC
        return [-kel * C - b1 - b2, ksynR - kdegR * R - b1, b1 - kint * RC,
                ksynS - kdegS * S - b2, b2 - kS * SC]
    def jac(t, y):
        C, R, RC, S, SC = y
        return [[-kel - kon * R - kon * S, -kon * C, k1, -kon * C, k2],
                [-kon * R, -kdegR - kon * C, k1, 0, 0],
                [kon * R, kon * C, -k1 - kint, 0, 0],
                [-kon * S, 0, 0, -kdegS - kon * C, k2],
                [kon * S, 0, 0, kon * C, -k2 - kS]]
    return f, jac

def relax(krel):
    # The usual ODE-only workaround: free C as a fast state relaxing onto the constraint.
    def f(t, y):
        Ct, Rt, St, C = y
        d = qe(t, y[:3]) if False else None
        RC = Rt * C / (KD1 + C); SC = St * C / (KD2 + C)
        g = C + RC + SC - Ct
        return [-kel * C - kint * RC - kS * SC,
                ksynR - kdegR * (Rt - RC) - kint * RC,
                ksynS - kdegS * (St - SC) - kS * SC,
                -krel * g]
    return f

ref = solve_ivp(qe, (0, T), [dose, R0, S0], method="DOP853", rtol=1e-12, atol=1e-14, t_eval=tobs)
Cref = np.array([free_c(*y) for y in ref.y.T])
rt, at = 1e-8, 1e-10
print("E2: two-target QE, free C from a cubic (no closed form used)")
print(f"{'model':>22} {'method':>6} {'nfev':>7} {'wall ms':>8}  max rel err in C vs QE reference")
t0 = time.perf_counter()
s = solve_ivp(qe, (0, T), [dose, R0, S0], method="RK45", rtol=rt, atol=at, t_eval=tobs)
w = (time.perf_counter() - t0) * 1e3
print(f"{'DAE (nested Newton)':>22} {'RK45':>6} {s.nfev:7d} {w:8.1f}  {np.max(np.abs(np.array([free_c(*y) for y in s.y.T]) - Cref) / Cref):.2e}")
for kon in [10, 1e3, 1e5]:
    f, jac = full(kon)
    t0 = time.perf_counter()
    s = solve_ivp(f, (0, T), [dose, R0, 0, S0, 0], method="BDF", jac=jac, rtol=rt, atol=at, t_eval=tobs)
    w = (time.perf_counter() - t0) * 1e3
    print(f"{'full, kon=%g' % kon:>22} {'BDF':>6} {s.nfev:7d} {w:8.1f}  {np.max(np.abs(s.y[0] - Cref) / Cref):.2e}")
C0 = free_c(dose, R0, S0)
for krel in [10, 1e3, 1e5]:
    t0 = time.perf_counter()
    s = solve_ivp(relax(krel), (0, T), [dose, R0, S0, C0], method="BDF", rtol=rt, atol=at, t_eval=tobs)
    w = (time.perf_counter() - t0) * 1e3
    print(f"{'relaxation, k=%g' % krel:>22} {'BDF':>6} {s.nfev:7d} {w:8.1f}  {np.max(np.abs(s.y[3] - Cref) / Cref):.2e}")

# ---------------- E3 ----------------
print("\nE3: free conc. from Ctot, Rtot (KD=1): relative error vs exact rational arithmetic")
def exact_root(Ct, Rt, KD):
    # bisection in Fractions on g(C) = C^2 - B C - KD Ct, B = Ct - Rt - KD
    Ct, Rt, KD = Fraction(Ct), Fraction(Rt), Fraction(KD)
    B = Ct - Rt - KD
    lo, hi = Fraction(0), Ct
    for _ in range(200):
        m = (lo + hi) / 2
        if m * m - B * m - KD * Ct > 0: hi = m
        else: lo = m
    return float((lo + hi) / 2)
print(f"{'Ctot':>8} {'Rtot':>8} {'naive 0.5(B+S)':>15} {'stable form':>12} {'Newton on g':>12}")
for Ct, Rt in [(1.0, 1e3), (1e-2, 1e5), (1e-4, 4e7), (1e-6, 4e7), (5.0, 1.0)]:
    KD = 1.0
    B = Ct - Rt - KD; S = np.sqrt(B * B + 4 * KD * Ct)
    naive = 0.5 * (B + S)
    stable = 2 * KD * Ct / (S - B) if B < 0 else 0.5 * (B + S)
    C = Ct / (1 + Rt / KD)  # crude start, no closed form
    for _ in range(50):
        g = C - Ct + Rt * C / (KD + C); dg = 1 + Rt * KD / (KD + C) ** 2
        C -= g / dg
    ex = exact_root(Ct, Rt, KD)
    e = lambda x: abs(x - ex) / ex
    print(f"{Ct:8.0e} {Rt:8.0e} {e(naive):15.2e} {e(stable):12.2e} {e(C):12.2e}")

# ---------------- E4 ----------------
print("\nE4: Newton over hyper-duals from the f64 root; error in dC/dKD and d2C/dKD2 vs analytic IFT")
class HD:  # value, d/da, d/db, d2/dadb (hyper-dual with a = b = KD direction)
    def __init__(s, v, a=0., b=0., ab=0.): s.v, s.a, s.b, s.ab = v, a, b, ab
    def __add__(s, o): o = o if isinstance(o, HD) else HD(o); return HD(s.v+o.v, s.a+o.a, s.b+o.b, s.ab+o.ab)
    __radd__ = __add__
    def __neg__(s): return HD(-s.v, -s.a, -s.b, -s.ab)
    def __sub__(s, o): return s + (-(o if isinstance(o, HD) else HD(o)))
    def __rsub__(s, o): return HD(o) - s
    def __mul__(s, o):
        o = o if isinstance(o, HD) else HD(o)
        return HD(s.v*o.v, s.a*o.v+s.v*o.a, s.b*o.v+s.v*o.b, s.ab*o.v+s.a*o.b+s.b*o.a+s.v*o.ab)
    __rmul__ = __mul__
    def inv(s): v = s.v; return HD(1/v, -s.a/v**2, -s.b/v**2, -s.ab/v**2 + 2*s.a*s.b/v**3)
    def __truediv__(s, o): o = o if isinstance(o, HD) else HD(o); return s * o.inv()
    def __rtruediv__(s, o): return HD(o) * s.inv()

Ct, Rt, KDv = 0.5, 30.0, 1.0
KD = HD(KDv, 1.0, 1.0, 0.0)
g = lambda C, KD: C - Ct + Rt * C / (KD + C)
dgdC = lambda C, KD: 1 + Rt * KD / ((KD + C) * (KD + C))
B = Ct - Rt - KDv; S = (B*B + 4*KDv*Ct) ** 0.5
C0 = 2*KDv*Ct/(S - B)
s = KDv + C0
gC, gK = 1 + Rt*KDv/s**2, -Rt*C0/s**2
gCC, gCK, gKK = -2*Rt*KDv/s**3, Rt*(C0 - KDv)/s**3, 2*Rt*C0/s**3
d1 = -gK/gC
d2 = -(gCC*d1*d1 + 2*gCK*d1 + gKK)/gC
C = HD(C0)
for k in range(4):
    print(f"  after {k} Newton step(s): rel err dC/dKD = {abs(C.a - d1)/abs(d1):.1e}   rel err d2C/dKD2 = {abs(C.ab - d2)/abs(d2):.1e}")
    C = C - g(C, KD) / dgdC(C, KD)
