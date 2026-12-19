"""Unknown-slope marginal likelihood and location posterior for a uniform slope prior."""

import numpy as np
from scipy.special import log_ndtr, logsumexp, roots_legendre, softmax

from src.channel.model import Channel, mean, shadow
from src.geometry.radial import ELL, H

C = Channel(dc=ELL)
LO = 1.4
HI = 3.0


def precision(q):
    cov = shadow(q, C) + np.eye(len(q)) * C.w**2
    P = np.linalg.inv(cov)
    a = P.sum(1)
    return P - np.outer(a, a) / a.sum(), cov


def log_integral(z, v):
    # Return log of mean exp(alpha*z-alpha^2*v/2) for a uniform alpha on [LO,HI].
    # Reflect positive tails before subtracting two CDFs in log space.
    good = v > 1.0e-13
    w = np.where(good, v, 1.0)
    t = z / np.sqrt(w)
    a = LO * np.sqrt(w) - t
    b = HI * np.sqrt(w) - t
    right = log_ndtr(np.where(a > 0, -a, b))
    left = log_ndtr(np.where(a > 0, -b, a))
    ans = (
        0.5 * t * t
        + 0.5 * np.log(2 * np.pi / w)
        - np.log(HI - LO)
        + right
        + np.log(-np.expm1(left - right))
    )
    return np.where(good, ans, 0.0)


def features(q, sd, n=61, span=4.0):
    p = np.linspace(-span, span, n)
    u = np.stack(np.meshgrid(p, p), axis=-1).reshape(-1, 2) * sd
    lp = -0.5 * (u * u).sum(1) / sd**2
    h = mean(q, u[:, None, :], H, C) / C.alpha
    h -= h.mean(axis=1, keepdims=True)
    B = h @ precision(q)[0]
    return u, lp, B, np.maximum((h * B).sum(1), 0.0)


def estimate(feat, y, alpha, ref=False):
    u, lp, B, v = feat
    estimates = []
    for x in np.array_split(y, max(1, len(y) // 64)):
        z = (x - x.mean(1, keepdims=True)) @ B.T
        if ref:
            # Independent quadrature on a subset of the grid.
            nodes, w = roots_legendre(64)
            l = (nodes * (HI - LO) + HI + LO) / 2
            ix = np.arange(0, len(u), 59)
            k = z[:3, ix, None] * l - 0.5 * v[ix, None] * l * l + np.log(0.5 * w)
            assert np.max(abs(logsumexp(k, axis=-1) - log_integral(z[:3, ix], v[ix]))) < 1.0e-8
        scores = [z * a - 0.5 * v * a * a for a in [alpha, 2.2]]
        scores.append(log_integral(z, v))
        estimates.append(np.stack([softmax(s + lp, axis=1) @ u for s in scores], axis=1))
    return np.concatenate(estimates)
