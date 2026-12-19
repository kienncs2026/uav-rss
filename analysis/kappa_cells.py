"""Rational interval verification of Table I: a 24-packet dual circle versus every single circle
(at most 28 packets, arbitrary angles, flight costs ignored for the single circle) over cells of kappa = ell/H.
Usage: python -m analysis.kappa_cells ROW  with ROW in R1..R6 (rows of Table I).
The default target of each row is the reduction stated in Table I (10 or 5 per mille). Output: kappa_cells_ROW.csv (one line per verified cell)."""

import csv
import json
import sys
import time
from fractions import Fraction as Q

import numpy as np
from src.paths import PROOFS

from analysis.exact_ext import tangent_mix, upper_dual
from analysis.radial import g, single_lower

BOXES = {
    "R1": dict(k0=0.29, k1=1.00, rho=Q(1, 2), x=(Q(1), Q(2)), target=10),
    "R2": dict(k0=1.00, k1=1.60, rho=Q(1, 5), x=(Q(13, 20), Q(8, 5)), target=10),
    "R3": dict(k0=1.60, k1=2.20, rho=Q(1, 5), x=(Q(11, 20), Q(21, 20)), target=5),
    "R4": dict(k0=2.20, k1=2.60, rho=Q(17, 100), x=(Q(1, 2), Q(19, 20)), target=5),
    "R5": dict(k0=1.90, k1=4.00, rho=Q(1, 40), x=(Q(1, 2), Q(19, 20)), target=5),
    "R6": dict(k0=4.00, k1=6.20, rho=Q(1, 40), x=(Q(23, 50), Q(21, 25)), target=5),
}


def rat(v, d=10**5):
    return Q(round(v * d), d)


def gls_weights(x1, x2, kappa, rho):
    th = 2 * np.pi * np.arange(12) / 12

    def B(x, y):
        D = np.sqrt(np.maximum(x * x + y * y - 2 * x * y * np.cos(th), 0))
        return np.mean(np.cos(th) * np.exp(-D / kappa))

    T = np.array([[B(x1, x1) + rho / 12, B(x1, x2)], [B(x1, x2), B(x2, x2) + rho / 12]])
    gv = np.array([g(x1), g(x2)])
    a = np.linalg.solve(T, gv)
    a = a / (gv @ a)
    return rat(a[0], 10**6), rat(a[1], 10**6)


def check_cell(l, eps, box):
    q = 1 + eps
    lam = Q(1) / l
    x1, x2 = box["x"]
    rmax = box["rho"]
    _, xs0 = single_lower([1], [1 / float(l)], 0.0)
    _, xs1 = single_lower([1], [1 / float(l)], float(rmax) / 28)
    a1, a2 = gls_weights(float(x1), float(x2), float(l), float(rmax) / 2)
    worst = None
    for rho, xs in ((Q(0), xs0), (rmax, xs1)):
        L = tangent_mix(rat(xs, 10**4), rho / 28, [1], [lam])
        U = upper_dual(x1, x2, a1, a2, rho, [1], [lam])
        gap = 1 - q**3 * U / L
        worst = gap if worst is None or gap < worst else worst
    return worst, (a1, a2)


def run(name):
    box = BOXES[name]
    rows = []
    TARGET = Q(box["target"], 1000)
    l = Q(box["k0"]).limit_denominator(1000)
    end = Q(box["k1"]).limit_denominator(1000)
    eps = Q(1, 100)
    t0 = time.time()
    while l < end:
        e = min(eps, end / l - 1)
        gap, a = check_cell(l, e, box)
        if gap > TARGET:
            r = l * (1 + e)
            r = (
                Q((r.numerator * 10**9) // r.denominator, 10**9) if r < end else end
            )  # round the right end down (cell shrinks, check stays valid)
            rows.append(
                dict(
                    row=name,
                    left=str(l),
                    right=str(r),
                    eps=str(e),
                    rho_max=str(box["rho"]),
                    x1=str(box["x"][0]),
                    x2=str(box["x"][1]),
                    a1=str(a[0]),
                    a2=str(a[1]),
                    certified_gain=float(gap),
                )
            )
            l = r
            eps = min(eps * Q(3, 2), Q(1, 50))
        else:
            if e < Q(1, 20000):
                rows.append(
                    dict(
                        row=name,
                        left=str(l),
                        right="FAILED",
                        eps=str(e),
                        rho_max=str(box["rho"]),
                        x1=str(box["x"][0]),
                        x2=str(box["x"][1]),
                        a1=str(a[0]),
                        a2=str(a[1]),
                        certified_gain=float(gap),
                    )
                )
                break
            eps = e / 2
    with open(PROOFS / f"kappa_cells_{name}.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=rows[0].keys())
        w.writeheader()
        w.writerows(rows)
    ok = rows[-1]["right"] != "FAILED"
    reached = float(Q(rows[-1]["right"])) if ok else float(Q(rows[-1]["left"]))
    if not ok:
        raise ArithmeticError(f"Incomplete coverage for {name}")
    print(
        json.dumps(
            dict(
                row=name,
                cells=len(rows),
                complete=ok,
                kappa=[box["k0"], reached],
                rho_max=str(box["rho"]),
                radii=[str(v) for v in box["x"]],
                min_gain=min(r["certified_gain"] for r in rows if r["right"] != "FAILED"),
                target=float(TARGET),
                seconds=round(time.time() - t0, 1),
            )
        )
    )


if __name__ == "__main__":
    run(sys.argv[1])
