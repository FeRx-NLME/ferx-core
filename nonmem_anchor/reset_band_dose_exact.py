#!/usr/bin/env python3
# Oracle for tests/reset_band_dose_nonmem_anchor.rs (#3601): ID 3 - ID 4 of
# nonmem_anchor/reset_band_dose.ctl in -2LL, computed outside ferx and NONMEM.
# Laplace per subject: g(eta_hat) + log g''(eta_hat), g = -2 log joint; the constants cancel
# within the pair. eta_hat by root-finding; both derivatives numerical (mpmath.diff) at 40
# digits; the hazard integral by quadrature on the closed-form concentration.
# Needs mpmath. Run: python3 nonmem_anchor/reset_band_dose_exact.py
from mpmath import mp, mpf, exp, log, quad, findroot, diff

mp.dps = 40
OMEGA = mpf('0.04')
SIGMA = mpf('0.04')
OBS = [(1, mpf('9.2')), (4, mpf('6.4'))]


def gauss(e):
    k = mpf('0.1') * exp(e)
    return sum((y - 10 * exp(-k * t)) ** 2 / SIGMA for t, y in OBS)


def tte3(e):
    # After the reset at 6, a dose of 100 (C = 10) and the event 1 later.
    k = mpf('0.1') * exp(e)

    def h(u):
        return mpf('0.05') * exp(mpf('0.1') * 10 * exp(-k * u))

    return -2 * (log(h(1)) - quad(h, [0, 1]))


def tte4(e):
    # After the reset at 6, no drug: h = H0 on (6, 7].
    return -2 * (log(mpf('0.05')) - mpf('0.05'))


def obj(tte):
    def g(e):
        return gauss(e) + tte(e) + e ** 2 / OMEGA

    eta_hat = findroot(lambda e: diff(g, e), mpf('0.07'))
    return g(eta_hat) + log(diff(g, eta_hat, 2)), eta_hat


o3, e3 = obj(tte3)
o4, e4 = obj(tte4)
print('eta3', e3, 'eta4', e4)
print('ID3-ID4 exact', o3 - o4)
