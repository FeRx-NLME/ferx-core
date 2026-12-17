#!/usr/bin/env python3
"""Exact reference values for the transit flip-flop closed form (#3258), outside ferx.

Two kinds of numbers, both in Python `decimal` at 80 digits:

1. The unit-dose convolution of a Gamma(a, KTR) absorption density with a disposition
   exponential, conv(a, KTR, k, t) = int_0^t f(u) e^{-k(t-u)} du, for every k (k > KTR is
   flip-flop). Integer a = n + 1: the elementary integral of u^n e^{(k-KTR)u}. Non-integer a:
   s^a e^{-s} / Gamma(a+1) * 1F1(1; a+1; -y) with the hypergeometric series summed in decimal
   (y < 0: positive terms; y >= 0: 1F1(1;b;-y) = e^{-y} sum (b-1)/(b-1+j) y^j/j!) and Gamma by
   recurrence plus Stirling's series. Consumed by `pk::analytical_absorption`'s tests (T1).

2. PRED of one 56-dose subject (BID, 4 weeks) of a 2-cpt transit model with n = 4, by
   superposition of the elementary convolution at the two macro-rates. Consumed by
   `tests/transit_analytic_equivalence.rs` (T6b, the external anchor of the static engine).

Regenerate: python3 nonmem_anchor/transit_flipflop_closed_form.py
"""
from decimal import Decimal as D, getcontext

getcontext().prec = 80

# Bernoulli numbers B_2k / (2k (2k-1)) for Stirling's series of ln Gamma.
_B = [D(1) / 6, D(-1) / 30, D(1) / 42, D(-1) / 30, D(5) / 66, D(-691) / 2730, D(7) / 6,
      D(-3617) / 510, D(43867) / 798, D(-174611) / 330, D(854513) / 138, D(-236364091) / 2730,
      D(8553103) / 6, D(-23749461029) / 870]


def ln_gamma(x):
    x = D(x)
    shift = D(0)
    while x < 60:
        shift += x.ln()
        x += 1
    s = (x - D("0.5")) * x.ln() - x + (2 * pi()).ln() / 2
    for k, b in enumerate(_B, start=1):
        s += b / (2 * k * (2 * k - 1) * x ** (2 * k - 1))
    return s - shift


def pi():
    # Machin.
    def arctan_inv(n):
        n = D(n)
        x, s, k, sign = 1 / n, D(0), 1, 1
        p = x
        while True:
            t = p / k
            if t < D(10) ** -85:
                break
            s += sign * t
            p /= n * n
            k += 2
            sign = -sign
        return s
    return 16 * arctan_inv(5) - 4 * arctan_inv(239)


def hyp1f1_1(b, z):
    """1F1(1; b; z) by its series (z >= 0: positive terms)."""
    s, t, j = D(0), D(1), 0
    while True:
        s += t
        j += 1
        t = t * z / (b - 1 + j)
        if j > 10 and abs(t) < abs(s) * D(10) ** -70:
            return s


def series_s(a, y):
    """S(a, y) = 1F1(1; a+1; -y)."""
    a, y = D(a), D(y)
    if y <= 0:
        return hyp1f1_1(a + 1, -y)
    # Kummer: 1F1(1; a+1; -y) = e^{-y} 1F1(a; a+1; y) = e^{-y} sum a/(a+j) y^j/j!.
    s, w, j = D(0), D(1), 0
    while True:
        s += w * a / (a + j)
        j += 1
        w = w * y / j
        if j > y + 10 and w < s * D(10) ** -70:
            return (-y).exp() * s


def conv_series(a, ktr, k, t):
    a, ktr, k, t = map(D, (a, ktr, k, t))
    s = ktr * t
    return (a * s.ln() - s - ln_gamma(a + 1)).exp() * series_s(a, (k - ktr) * t)


def conv_elementary(n, ktr, k, t):
    """int_0^t KTR^(n+1) u^n e^{-KTR u}/n! e^{-k(t-u)} du for integer n, any k."""
    ktr, k, t = D(ktr), D(k), D(t)
    c = k - ktr
    fact = 1
    for i in range(2, n + 1):
        fact *= i
    if c == 0:
        inner = t ** (n + 1) / (n + 1)
    else:
        s, f = D(0), D(1)
        for j in range(n + 1):
            s += (-1) ** j * f * t ** (n - j) / c ** (j + 1)
            f *= n - j
        inner = (c * t).exp() * s - (-1) ** n * D(fact) / c ** (n + 1)
    return ktr ** (n + 1) / D(fact) * (-k * t).exp() * inner


def kernel_cases():
    # (a, KTR, t, y) with k = KTR + y/t.
    cases = []
    for a in (1, 5):
        cases += [(a, "0.5", "10", "0"), (a, "0.5", "10", "1e-9"), (a, "0.5", "10", "0.5"),
                  (a, "0.1", "672", "83"), (a, "0.1", "672", "1270"), (a, "0.5", "10", "-0.04"),
                  (a, "0.25", "100", "-0.2")]
    cases += [("4.3", "0.25", "10", "1.232"), ("4.3", "0.25", "300", "36.96"),
              ("4.3", "0.5", "20", "-0.08"), ("21", "2", "50", "-0.9"), ("21", "2", "50", "40")]
    print("// (a, ktr, t, k, conv): k = ktr + y/t; integer a elementary, else decimal series")
    for a, ktr, t, y in cases:
        k = D(ktr) + D(y) / D(t)
        if D(a) == D(a).to_integral_value():
            v = conv_elementary(int(a) - 1, ktr, k, t)
        else:
            v = conv_series(a, ktr, k, t)
        check = conv_series(a, ktr, k, t)
        assert abs(check - v) <= abs(v) * D(10) ** -25, (a, ktr, t, y, v, check)
        print(f"({float(a)!r}, {float(ktr)!r}, {float(t)!r}, {k:.20e}, {v:.17e}),")


def two_cpt_pred(t, cl, v1, q, v2, mtt, n, amt, ii, ndose):
    cl, v1, q, v2, mtt = map(D, (cl, v1, q, v2, mtt))
    k10, k12, k21 = cl / v1, q / v1, q / v2
    s = k10 + k12 + k21
    disc = (s * s - 4 * k10 * k21).sqrt()
    al, be = (s + disc) / 2, (s - disc) / 2
    ca, cb = (al - k21) / (al - be), (k21 - be) / (al - be)
    ktr = D(n + 1) / mtt
    tot = D(0)
    for j in range(ndose):
        tau = D(str(t)) - D(j * ii)
        if tau <= 0:
            continue
        tot += D(amt) / v1 * (ca * conv_elementary(n, ktr, al, tau)
                              + cb * conv_elementary(n, ktr, be, tau))
    return tot


def pred_cases():
    times = [0.5, 2, 5, 10, 30, 100, 300, 672.5, 673.5, 675, 680]
    print("// 2-cpt n = 4, CL 5, V1 50, Q 10, V2 100, 200 mg BID x 56; PRED at the times")
    for mtt in ("1.5", "20"):
        vals = ", ".join(f"{two_cpt_pred(t, 5, 50, 10, 100, mtt, 4, 200, 12, 56):.17e}"
                         for t in times)
        print(f"MTT {mtt}: [{vals}]")


if __name__ == "__main__":
    kernel_cases()
    pred_cases()
