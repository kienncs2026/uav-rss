"""Rational interval certificate for the single-radius lower and two-radius upper bounds.
Python >= 3.10, standard library only. No numerical quadrature or optimization required.
"""

import json
from fractions import Fraction as Q
from math import factorial, isqrt

from src.paths import PROOFS as HERE

D = 10**32


def down(x):
    return Q((x * D) // 1, D)


def up(x):
    return -down(-x)


class I:
    def __init__(self, x, y=None):
        self.l = Q(x)
        self.h = self.l if y is None else Q(y)
        assert self.h >= self.l

    def __neg__(self):
        return I(-self.h, -self.l)

    def __add__(self, y):
        y = iv(y)
        return I(down(self.l + y.l), up(self.h + y.h))

    __radd__ = __add__

    def __sub__(self, y):
        return self + (-iv(y))

    def __rsub__(self, y):
        return -self + y

    def __mul__(self, y):
        y = iv(y)
        z = [a * b for a in (self.l, self.h) for b in (y.l, y.h)]
        return I(down(min(z)), up(max(z)))

    __rmul__ = __mul__

    def __truediv__(self, y):
        y = iv(y)
        assert y.l > 0
        return self * I(1 / y.h, 1 / y.l)

    def __rtruediv__(self, y):
        return iv(y) / self

    def __pow__(self, k):
        assert isinstance(k, int) and k >= 0
        a = I(1)
        for _ in range(k):
            a = a * self
        return a

    def sqrt(self):
        assert self.l >= 0
        return I(Q(isqrt(self.l * D**2 // 1), D), Q(isqrt(self.h * D**2 // 1) + 1, D))

    def report(self):
        return dict(low=str(self.l), high=str(self.h), approx=float((self.l + self.h) / 2))


def iv(x):
    return x if isinstance(x, I) else I(x)


def atan_inverse(k):
    a = sum(Q((-1) ** j, (2 * j + 1) * k ** (2 * j + 1)) for j in range(31))
    return I(a - Q(1, 63 * k**63), a)


PI = 16 * atan_inverse(5) - 4 * atan_inverse(239)
assert PI.l > Q(31415926535897932, 10**16) and PI.h < Q(31415926535897933, 10**16)


def expneg(x, N=82):
    # Interval Horner evaluation of the degree N Taylor polynomial.
    x = iv(x)
    assert 0 <= x.l <= x.h <= 9
    a = I(1)
    for j in range(N, 0, -1):
        a = 1 - x * a / j
    eps = Q(9 ** (N + 1), factorial(N + 1))
    return a + I(-eps, eps)


def harmonic(z, N=66):
    # C(z)=mean cos(theta) exp[-2z sin(theta/2)], and its derivative.
    assert 0 < z < 4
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
        dc += term * (j / z)
    r = (2 * z) ** (N + 1) / factorial(N + 1)
    d = 2 * (2 * z) ** N / factorial(N)
    return c + I(-r, r), dc + I(-d, d)


def tangent(x, eta, ratio=Q(1, 2)):
    # The normalized one-ring lower envelope is convex in p.
    x = Q(x)
    p = x * x / (1 + x * x)
    z = x / ratio
    c, dc = harmonic(z)
    f = (c + eta) / (p * (1 - p))
    df = (dc * (z / 2) - (c + eta) * (1 - 2 * p)) / (p * (1 - p)) ** 2
    left = f - df * p
    right = f + df * (1 - p)
    return min(left.l, right.l), dict(
        p=str(p),
        z=str(z),
        C=c.report(),
        dC=dc.report(),
        F=f.report(),
        dF=df.report(),
        tangent_left=left.report(),
        tangent_right=right.report(),
    )


def matrix(x, y, ratio=Q(1, 2), n=12):
    if n == 12:
        a = I(3).sqrt() / 2
        cos = [I(1), a, I(Q(1, 2)), I(0), I(Q(-1, 2)), -a, I(-1)]
    elif n == 10:
        z = I(5).sqrt()
        a, b = (z + 1) / 4, (z - 1) / 4
        cos = [I(1), a, b, -b, -a, I(-1)]
    else:
        raise ValueError(n)
    cos += cos[1:-1][::-1]
    assert len(cos) == n

    def kernel(c):
        z = (x * x + y * y - 2 * x * y * c).sqrt() / ratio
        if z.h <= 9:
            return expneg(z)
        return expneg(z / 2) ** 2

    return sum(c * kernel(c) for c in cos) / n


def case(gamma, eta, x, gap, n=12):
    lo, report = tangent(x, eta)
    B = [Q(9, 8), Q(35, 32)]
    assert B[0] / 2 + B[1] * Q(2, 5) == 1
    T = [[matrix(i, j, n=n) + (gamma / n if i == j else 0) for j in (1, 2)] for i in (1, 2)]
    U = sum(T[i][j] * B[i] * B[j] for i in (0, 1) for j in (0, 1))
    reduction = 1 - U.h / lo
    assert reduction > gap
    return dict(
        gamma=str(gamma),
        eta=str(eta),
        reference_ratio=str(x),
        details=report,
        single_lower_rational=str(lo),
        single_lower=float(lo),
        linear_estimator_upper=U.report(),
        min_fractional_advantage_rational=str(reduction),
        min_percent_advantage=float(100 * reduction),
    )


def decagons():
    # Keep the 28-packet comparator and the original two estimator coefficients.
    proof = case(Q(4, 9), Q(1, 63), Q(69, 50), Q(579, 10000), n=10)
    assert Q(proof["linear_estimator_upper"]["high"]) < Q(49084, 100000)
    assert Q(proof["single_lower_rational"]) > Q(52103, 100000)
    sin18 = (I(5).sqrt() - 1) / 4
    length = 8 * (4 + 54 * sin18)
    t = length / 6 + 50
    e = 145 * length / 6 + 165 * 50
    assert t.h < Q(77583, 1000) and e.h < Q(122495, 10)
    assert (92 - t.h) > Q(1441, 100) and (14200 - e.h) > 1950
    assert (14200 - e.h) / 14200 > Q(137, 1000)
    return dict(
        proof=proof,
        distance_m=length.report(),
        time_s=t.report(),
        energy_J=e.report(),
        seconds_left=(92 - t).report(),
        joules_left=(14200 - e).report(),
    )


def main():
    primary = case(Q(4, 9), Q(1, 63), Q(69, 50), Q(134, 1000))
    assert Q(primary["single_lower_rational"]) > Q(52103, 100000)
    assert Q(primary["linear_estimator_upper"]["high"]) < Q(45119, 100000)
    extra = case(Q(1, 4), Q(0), Q(14949, 10000), Q(84, 1000))
    assert Q(extra["single_lower_rational"]) > Q(44920, 100000)
    assert Q(extra["linear_estimator_upper"]["high"]) < Q(41129, 100000)
    sin15 = (I(6).sqrt() - I(2).sqrt()) / 4
    L = 8 * (4 + 66 * sin15)
    seconds = L / 6 + 60
    joules = 145 * L / 6 + 165 * 60
    assert seconds.h < 92 and joules.h < 14200
    out = dict(
        decagons=decagons(),
        finite_budget=primary,
        unlimited_single=extra,
        distance_m=L.report(),
        time_s=seconds.report(),
        energy_J=joules.report(),
    )
    (HERE / "certificate.json").write_text(json.dumps(out, indent=2))
    for name, rec in [("M<=28", primary), ("unlimited", extra)]:
        print(
            name,
            rec["single_lower"],
            rec["linear_estimator_upper"]["approx"],
            rec["min_percent_advantage"],
        )
    print("cost", *[a.report()["approx"] for a in [L, seconds, joules]])


if __name__ == "__main__":
    main()
