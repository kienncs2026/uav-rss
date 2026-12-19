"""Rational interval verification for the measured bi-exponential kernel (AERIQ fit, Maeng et al.):
R(d) = 0.3 exp(-0.0112 d) + 0.7 exp(-0.188 d), d in meters, altitude H in [H0, H1], rho in [0, 1/2].
Normalized by H: k(d) = 0.3 exp(-0.0112 H d) + 0.7 exp(-0.188 H d). Both components scale with H, so the
cell argument of Proposition 5 applies with the common scale variable l = 1/(0.188 H) (kappa of the short component).
"""

import csv
import json
import time
from fractions import Fraction as Q

import numpy as np
from src.paths import PROOFS

from analysis.exact_ext import tangent_mix, upper_dual
from analysis.radial import g, kern, single_lower

W = [Q(3, 10), Q(7, 10)]
RATIO = [Q(112, 1880), Q(1)]  # lam_m = RATIO_m / l with l = 1/(0.188 H)
X = (Q(4, 5), Q(9, 5))
RHO = Q(1, 2)
TARGET = Q(10, 1000)


def rat(v, d=10**5):
    return Q(round(v * d), d)


def lam_of(l):
    return [r / l for r in RATIO]


def gls(x1, x2, lamf, rho):
    th = 2 * np.pi * np.arange(12) / 12

    def B(x, y):
        D = np.sqrt(np.maximum(x * x + y * y - 2 * x * y * np.cos(th), 0))
        return np.mean(np.cos(th) * kern(D, [0.3, 0.7], lamf))

    T = np.array([[B(x1, x1) + rho / 12, B(x1, x2)], [B(x1, x2), B(x2, x2) + rho / 12]])
    gv = np.array([g(x1), g(x2)])
    a = np.linalg.solve(T, gv)
    a = a / (gv @ a)
    return rat(a[0], 10**6), rat(a[1], 10**6)


def cell(l, eps):
    q = 1 + eps
    lam = lam_of(l)
    lamf = [float(v) for v in lam]
    a = gls(float(X[0]), float(X[1]), lamf, float(RHO) / 2)
    worst = None
    for rho in (Q(0), RHO):
        _, xs = single_lower([0.3, 0.7], lamf, float(rho) / 28)
        L = tangent_mix(rat(xs, 10**4), rho / 28, W, lam)
        U = upper_dual(X[0], X[1], a[0], a[1], rho, W, lam)
        gap = 1 - q**3 * U / L
        worst = gap if worst is None or gap < worst else worst
    return worst, a


def run(H0=5, H1=15):
    l = Q(1) / (Q(188, 1000) * H1)
    end = Q(1) / (Q(188, 1000) * H0)  # l increases as H decreases
    rows = []
    eps = Q(1, 100)
    t0 = time.time()
    while l < end:
        e = min(eps, end / l - 1)
        gap, a = cell(l, e)
        if gap >= TARGET:
            rows.append(
                dict(
                    H_high=float(1 / (Q(188, 1000) * l)),
                    H_low=float(1 / (Q(188, 1000) * l * (1 + e))),
                    l=str(l),
                    eps=str(e),
                    a1=str(a[0]),
                    a2=str(a[1]),
                    certified_gain=float(gap),
                )
            )
            l = l * (1 + e)
            eps = min(eps * Q(3, 2), Q(1, 50))
        else:
            if e < Q(1, 20000):
                raise ArithmeticError(f"Incomplete coverage at {l}")
            eps = e / 2
    with open(PROOFS / "biexp_cells.csv", "w", newline="") as file:
        w = csv.DictWriter(file, fieldnames=rows[0].keys())
        w.writeheader()
        w.writerows(rows)
    print(
        json.dumps(
            dict(
                H=[H0, H1],
                rho_max=str(RHO),
                radii=[str(v) for v in X],
                cells=len(rows),
                covered_H=[min(r["H_low"] for r in rows), max(r["H_high"] for r in rows)],
                min_certified_gain=min(r["certified_gain"] for r in rows),
                target=float(TARGET),
                seconds=round(time.time() - t0, 1),
            )
        )
    )


if __name__ == "__main__":
    run()
