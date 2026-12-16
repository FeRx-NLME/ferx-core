import numpy as np, cmath
from fractions import Fraction as F
rng = np.random.default_rng(1)

def newton(Ct, Rt, St, K1, K2, warm=None):
    lo, hi = 0.0, Ct
    C = warm if warm is not None and 0 < warm < Ct else Ct / (1 + Rt / K1 + St / K2)
    for it in range(1, 100):
        g = C + Rt*C/(K1+C) + St*C/(K2+C) - Ct
        if g > 0: hi = C
        else: lo = C
        Cn = C - g / (1 + Rt*K1/(K1+C)**2 + St*K2/(K2+C)**2)
        if not (lo < Cn < hi): Cn = 0.5*(lo+hi)
        if abs(Cn - C) <= 2e-16 * C: return Cn, it
        C = Cn
    return C, -1

def exact(Ct, Rt, St, K1, K2):
    Ct, Rt, St, K1, K2 = map(F, (Ct, Rt, St, K1, K2))
    lo, hi = F(0), Ct
    for _ in range(120):
        m = (lo+hi)/2
        if m + Rt*m/(K1+m) + St*m/(K2+m) - Ct > 0: hi = m
        else: lo = m
    return float((lo+hi)/2)

def cardano(Ct, Rt, St, K1, K2):
    # (C - Ct)(K1+C)(K2+C) + Rt C (K2+C) + St C (K1+C) = 0  ->  a3 C^3 + a2 C^2 + a1 C + a0
    a2 = K1 + K2 - Ct + Rt + St
    a1 = K1*K2 - Ct*(K1+K2) + Rt*K2 + St*K1
    a0 = -Ct*K1*K2
    p = a1 - a2*a2/3; q = 2*a2**3/27 - a2*a1/3 + a0
    roots = []
    D = (q/2)**2 + (p/3)**3
    u = complex(-q/2 + cmath.sqrt(D)) ** (1/3)
    for k in range(3):
        uk = u * cmath.exp(2j*np.pi*k/3)
        r = uk - p/(3*uk) - a2/3 if uk != 0 else -a2/3
        roots.append(r)
    good = [r.real for r in roots if abs(r.imag) < 1e-6*max(1, abs(r.real)) and 0 <= r.real <= Ct]
    return min(good, key=lambda r: abs(r)) if good else float('nan')

print("E5: safeguarded Newton over 100k random log-uniform parameter sets (8 decades each)")
its, fails, worst = [], 0, 0.0
for _ in range(100000):
    Ct, Rt, St = 10**rng.uniform(-6, 4, 3)
    K1, K2 = 10**rng.uniform(-3, 3, 2)
    C, it = newton(Ct, Rt, St, K1, K2)
    if it < 0 or not np.isfinite(C): fails += 1; continue
    its.append(it)
    r = abs(C + Rt*C/(K1+C) + St*C/(K2+C) - Ct) / Ct
    worst = max(worst, r)
its = np.array(its)
print(f"  failures {fails}; iterations median {np.median(its):.0f}, p99 {np.percentile(its,99):.0f}, max {its.max()}; worst rel residual {worst:.1e}")
# warm start (previous RHS call's root after a small state change), as inside an integrator
its2 = []
for _ in range(20000):
    Ct, Rt, St = 10**rng.uniform(-6, 4, 3); K1, K2 = 10**rng.uniform(-3, 3, 2)
    C0, _ = newton(Ct, Rt, St, K1, K2)
    C, it = newton(Ct*(1+1e-3), Rt, St, K1, K2, warm=C0); its2.append(it)
print(f"  warm-started after a 0.1% state change: iterations median {np.median(its2):.0f}, max {max(its2)}")

print("\nE6: Cardano closed form of the two-target cubic vs safeguarded Newton (rel err vs exact)")
print(f"{'Ct':>7} {'Rt':>7} {'St':>7} {'K1':>5} {'K2':>5} {'Cardano':>10} {'Newton':>10}")
cases = [(100, 5, 20, 1, 20), (1, 1e3, 1e2, 1, 20), (1e-2, 1e5, 1e3, 1, 20), (1e-4, 4e7, 1e3, 1e-2, 50), (1e3, 1, 1, 1, 1)]
cerrs = []
for c in cases:
    ex = exact(*c)
    ca = cardano(*c); ne, _ = newton(*c)
    print(f"{c[0]:7.0e} {c[1]:7.0e} {c[2]:7.0e} {c[3]:5g} {c[4]:5g} {abs(ca-ex)/ex:10.1e} {abs(ne-ex)/ex:10.1e}")
for _ in range(2000):
    Ct, Rt, St = 10**rng.uniform(-6, 4, 3); K1, K2 = 10**rng.uniform(-3, 3, 2)
    ex = exact(Ct, Rt, St, K1, K2); ca = cardano(Ct, Rt, St, K1, K2)
    cerrs.append(abs(ca-ex)/ex if np.isfinite(ca) else np.inf)
cerrs = np.array(cerrs)
print(f"  random 2000 sets: Cardano rel err median {np.median(cerrs):.1e}, share > 1e-6: {np.mean(cerrs>1e-6):.0%}, share > 1e-2 or failed: {np.mean(cerrs>1e-2):.0%}")
