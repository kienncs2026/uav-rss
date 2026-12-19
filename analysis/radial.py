"""Floating-point radial-design tools for exponential-mixture shadowing kernels.
Kernel k(d) = sum_m w_m exp(-lam_m d), d horizontal distance normalized by altitude H.
Single exponential with kappa = ell/H: w=[1], lam=[1/kappa].
"""

import numpy as np
from scipy.integrate import quad
from scipy.optimize import minimize, minimize_scalar


def kern(d, w, lam):
    d = np.asarray(d, float)
    return sum(wi * np.exp(-li * d) for wi, li in zip(w, lam))


def C(x, y, w, lam):
    f = lambda t: kern(np.sqrt(max(x * x + y * y - 2 * x * y * np.cos(t), 0.0)), w, lam) * np.cos(t)
    return quad(f, 0, np.pi, limit=400, epsabs=1e-13, epsrel=1e-12)[0] / np.pi


def g(x):
    return x / (1 + x * x)


def single_lower(w, lam, eta):
    """min over x>0 of (C(x,x)+eta)/g(x)^2 : lower bound for every single-circle design (Thm 2)."""
    h = lambda lx: (C(np.exp(lx), np.exp(lx), w, lam) + eta) / g(np.exp(lx)) ** 2
    grid = np.linspace(np.log(0.05), np.log(20), 161)
    vals = [h(v) for v in grid]
    i = int(np.argmin(vals))
    r = minimize_scalar(h, bracket=(grid[max(i - 1, 0)], grid[i], grid[min(i + 1, 160)]), tol=1e-10)
    return r.fun, float(np.exp(r.x))


def dual(x1, x2, w, lam, rho, n=12, m=1):
    """GLS normalized SPEB of two aligned regular n-gons, m packets per waypoint."""
    th = 2 * np.pi * np.arange(n) / n

    def B(x, y):
        D = np.sqrt(np.maximum(x * x + y * y - 2 * x * y * np.cos(th), 0))
        return np.mean(np.cos(th) * kern(D, w, lam))

    T = np.array([[B(x1, x1) + rho / (n * m), B(x1, x2)], [B(x1, x2), B(x2, x2) + rho / (n * m)]])
    gv = np.array([g(x1), g(x2)])
    return 1.0 / (gv @ np.linalg.solve(T, gv))


def best_dual(w, lam, rho, n=12, m=1, start=(1.0, 2.0)):
    f = lambda v: dual(np.exp(min(v)), np.exp(max(v)), w, lam, rho, n, m)
    best = None
    for s in [start, (0.6, 1.6), (0.8, 2.5), (1.0, 3.0), (0.5, 1.2), (1.2, 4.0)]:
        r = minimize(
            f, np.log(s), method="Nelder-Mead", options=dict(xatol=1e-7, fatol=1e-12, maxiter=4000)
        )
        if best is None or r.fun < best.fun:
            best = r
    x = np.exp(np.sort(best.x))
    return best.fun, tuple(x)
