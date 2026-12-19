"""Rational interval verification over boxes of (kappa, rho) for exponential-mixture kernels.
Extends analysis/exact.py (same interval class, outward rounding at 1e-32):
  * arbitrary kernel scale and finite positive exponential mixtures k(d)=sum w_m exp(-lam_m d),
  * arbitrary rational radii (x1, x2) of two aligned regular 12-gons, one packet per waypoint,
  * per-cell estimator weights (any a with g(x1)a1+g(x2)a2=1 yields a valid upper bound).
Box argument (Prop. 5): for kappa in [l, l(1+eps)] with q=1+eps the field quadratic forms lie within [1/q, q^2]
of their values at l; hence single >= L(l)/q and dual <= q^2 U(l); both are affine in rho, so checking the two rho
endpoints suffices. The certified gain on a cell is 1 - q^3 U/L.
"""

from fractions import Fraction as Q
from math import factorial

from analysis.exact import PI, I, iv


def expneg_any(x):
    x = iv(x)
    k = 0
    while x.h > 9:
        x = x / 2
        k += 1
    a = I(1)
    N = 82
    for j in range(N, 0, -1):
        a = 1 - x * a / j
    eps = Q(9 ** (N + 1), factorial(N + 1))
    a = a + I(-eps, eps)
    for _ in range(k):
        a = a * a
    return a


def harmonic_gen(z):
    """mean over theta of cos(theta) exp(-2 z sin(theta/2)), and d/dz, as intervals; z rational > 0."""
    z = Q(z)
    N = 40
    while Q(int((2 * z) ** (N + 1) * 10**34), 1) >= factorial(N + 1):  # remainder below 1e-34
        N += 10
    M = [I(1), 2 / PI]
    for i in range(2, N + 1):
        M.append(M[-2] * (i - 1) / i)
    c = I(0)
    dc = I(0)
    coeff = Q(1)
    for j in range(1, N + 1):
        coeff *= (-2 * z) / j
        term = M[j] * (-Q(j, j + 2) * coeff)
        c += term
        dc += term * Q(j, 1) / z
    r = (2 * z) ** (N + 1) / factorial(N + 1)
    d = 2 * (2 * z) ** N / factorial(N)
    return c + I(-r, r), dc + I(-d, d)


def tangent_mix(x, eta, w, lam):
    """lower bound for every single circle (convexity in p holds for each exponential component and for eta)."""
    x = Q(x)
    p = x * x / (1 + x * x)
    c = I(0)
    dcz = I(0)
    for wm, lm in zip(w, lam):
        z = x * lm
        cm, dm = harmonic_gen(z)
        c += wm * cm
        dcz += wm * dm * (z / 2)  # x d/dx C = z dC/dz for each component
    f = (c + eta) / (p * (1 - p))
    df = (dcz - (c + eta) * (1 - 2 * p)) / (p * (1 - p)) ** 2
    left = f - df * p
    right = f + df * (1 - p)
    return min(left.l, right.l)


COS12 = None


def cos12():
    global COS12
    if COS12 is None:
        a = I(3).sqrt() / 2
        cs = [I(1), a, I(Q(1, 2)), I(0), I(Q(-1, 2)), -a, I(-1)]
        COS12 = cs + cs[1:-1][::-1]
    return COS12


def field_entry(x, y, w, lam):
    tot = I(0)
    for c in cos12():
        D = x * x + y * y - 2 * x * y * c
        D = I(max(D.l, Q(0)), D.h).sqrt()
        kv = I(0)
        for wm, lm in zip(w, lam):
            kv += wm * expneg_any(D * lm)
        tot += c * kv
    return tot / 12


def gfun(x):
    return Q(x) / (1 + Q(x) ** 2)


def upper_dual(x1, x2, a1, a2, rho, w, lam):
    x1, x2 = Q(x1), Q(x2)
    s = gfun(x1) * a1 + gfun(x2) * a2
    a1, a2 = a1 / s, a2 / s  # exact normalization g^T a = 1
    T11 = field_entry(x1, x1, w, lam)
    T12 = field_entry(x1, x2, w, lam)
    T22 = field_entry(x2, x2, w, lam)
    U = a1 * a1 * T11 + 2 * a1 * a2 * T12 + a2 * a2 * T22 + (a1 * a1 + a2 * a2) * Q(rho) / 12
    return U.h
