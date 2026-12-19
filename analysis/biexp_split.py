"""Numerical checks of Proposition 3 for exponential-mixture (bi-exponential) shadowing kernels.
(a) split asymptotics D_h = C(r,r) - C(r-h,r+h) ~ (2c/(pi r)) h^2 ln(1/h), c = -k'(0+) = sum w_m lam_m;
(b) finite gain of the best dual circle over every single circle with the AERIQ fit
    R(d) = 0.3 exp(-0.0112 d) + 0.7 exp(-0.188 d), d in meters [Maeng et al., arXiv:2210.07433].
"""

import csv

import numpy as np
from scipy.integrate import quad
from src.paths import PROOFS

from analysis.radial import best_dual, dual, single_lower


def Dh(r, h, w, lam):
    """Evaluate D_h without subtracting almost equal exponentials or chords."""

    def integrand(t):
        d0 = 2 * r * np.sin(t / 2)
        vertical = 2 * h * np.cos(t / 2)
        d1 = np.hypot(d0, vertical)
        delta = vertical**2 / (d0 + d1)
        diff = sum(
            wi * np.exp(-rate * d0) * (-np.expm1(-rate * delta))
            for wi, rate in zip(w, lam, strict=True)
        )
        return diff * np.cos(t) / (h * h)

    points = [2 * np.arcsin(h / r)] if h < r else None
    value, _ = quad(integrand, 0, np.pi, points=points, limit=800, epsabs=1e-12, epsrel=1e-12)
    return value * h * h / np.pi


def main():
    rows = []
    cases = [
        ("exponential kappa=1/2", [1.0], [2.0]),
        ("AERIQ at H=8 m", [0.3, 0.7], [0.0112 * 8, 0.188 * 8]),
        ("AERIQ at H=30 m", [0.3, 0.7], [0.0112 * 30, 0.188 * 30]),
        ("AERIQ at H=110 m", [0.3, 0.7], [0.0112 * 110, 0.188 * 110]),
    ]
    print("(a) split asymptotics")
    for name, w, lam in cases:
        c = sum(a * b for a, b in zip(w, lam))
        r = 1.0
        for lo, hi in ((-4, -2), (-5, -3), (-6, -4)):
            hs = np.logspace(lo, hi, 9)
            D = np.array([Dh(r, h, w, lam) for h in hs])
            X = np.c_[hs**2 * np.log(1 / hs), hs**2]
            A, B = np.linalg.lstsq(X, D, rcond=None)[0]
            pred = 2 * c / (np.pi * r)
            print(
                f"  {name:24s} h in [1e{lo},1e{hi}] c={c:8.4f} fitted A={A:.6f} predicted 2c/(pi r)={pred:.6f} rel.err={abs(A - pred) / pred:.2e}"
            )
            rows.append(
                dict(
                    part="asymptotic",
                    case=name,
                    h_min=10.0**lo,
                    h_max=10.0**hi,
                    c=c,
                    fitted_A=A,
                    predicted_A=pred,
                    rel_err=abs(A - pred) / pred,
                )
            )
    print("(b) finite gains, 24-packet dual circle vs single circle with <=28 packets")
    for H in (8, 30, 50, 70, 90, 110):
        w, lam = [0.3, 0.7], [0.0112 * H, 0.188 * H]
        for rho in (0.0, 0.2, 0.5):
            eta = rho / 28
            L, xs = single_lower(w, lam, eta)
            U, xb = best_dual(w, lam, rho)
            Uf = dual(1, 2, w, lam, rho) if rho > 0 else dual(1, 2, w, lam, 1e-12)
            print(
                f"  H={H:4d} m rho={rho:.1f}: single>={L:.5f} (x*={xs:.3f}) best dual={U:.5f} radii=({xb[0]:.3f},{xb[1]:.3f})H gain={100 * (1 - U / L):6.2f}%  fixed(1,2)H gain={100 * (1 - Uf / L):6.2f}%"
            )
            rows.append(
                dict(
                    part="gain",
                    case=f"AERIQ H={H}",
                    c=0.3 * 0.0112 * H + 0.7 * 0.188 * H,
                    rho=rho,
                    single_lower=L,
                    best_dual=U,
                    r1=xb[0],
                    r2=xb[1],
                    gain_best=1 - U / L,
                    gain_fixed=1 - Uf / L,
                )
            )
    keys = list(dict.fromkeys(k for r in rows for k in r))
    with open(PROOFS / "biexp_split.csv", "w", newline="") as file:
        w = csv.DictWriter(file, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)


if __name__ == "__main__":
    main()
