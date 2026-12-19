"""RSS model, local design score, numerical gradients and nonlinear estimator."""

import csv
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.distance import cdist


def save_csv(name, rows):
    with open(name, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def dump(name, obj):
    Path(name).write_text(
        json.dumps(obj, indent=2, allow_nan=False, default=lambda x: x.tolist()), encoding="utf-8"
    )


@dataclass(frozen=True)
class Channel:
    alpha: float = 2.2
    s: float = 3.0  # standard deviation of static field [dB]
    w: float = 2.0  # independent noise [dB]
    dc: float = 30.0  # e-folding length [m]

    @property
    def A(self):
        return 10 * self.alpha / np.log(10)


def shadow(q, c):
    return c.s**2 * np.exp(-cdist(q, q) / c.dc)


def mean(q, u, h, c):
    return -0.5 * c.A * np.log(((q - u) ** 2).sum(axis=-1) + np.asarray(h) ** 2)


def gradients(q, u, h, c):
    d = q - u
    return c.A * d / (((d**2).sum(axis=-1) + np.asarray(h) ** 2)[..., None])


def ring(n, r):
    t = 2 * np.pi * np.arange(n) / n
    return r * np.stack([np.cos(t), np.sin(t)], 1)


def ring_speb(n, r, m, h, c):
    theta = np.arange(n) * 2 * np.pi / n
    eig = c.w**2 / m + c.s**2 * (np.exp(-2 * r * np.sin(theta / 2) / c.dc) @ np.cos(theta))
    return 4 * eig * (r * r + h * h) ** 2 / (n * c.A**2 * r * r)


def position_information(X, P):
    """Profile out one completely unknown constant RSS offset."""
    a = P @ np.ones(len(P))
    return X.T @ (P - np.outer(a, a) / a.sum()) @ X


def score(q, m, centres, h, c, prior, spread=0.0, derivative=False):
    """K users, N stops. Return per-user mean of local position traces.
    Unknown RSS intercept. At least one assigned packet per user is required.
    Derivatives include both mean geometry and differentiable covariance terms.
    """
    k, n = m.shape
    U = np.asarray(centres)[:, None, :]
    if spread:
        U = U + ring(4, spread * np.sqrt(2))[None, :, :]
    d = q - U[:, :, None, :]  # K x scenario x N x 2
    d2 = (d * d).sum(-1) + h * h
    X = np.concatenate([c.A * d / d2[..., None], np.ones(d.shape[:-1] + (1,))], axis=-1)
    S = shadow(q, c)
    D = (m / c.w**2)[:, :, None] * np.eye(n)
    P = np.linalg.solve(np.eye(n) + D @ S, D)  # well defined for zero counts
    Z = P[:, None] @ X
    J = X.swapaxes(-1, -2) @ Z + np.diag([1 / prior**2] * 2 + [0.0])
    B = np.linalg.inv(J)[..., :2]
    vals = (B[..., 0, 0] + B[..., 1, 1]).mean(1)
    if not derivative:
        return vals
    Y = Z @ B
    gm = -np.sum(((X - S @ Z) @ B) ** 2, axis=-1).mean(1) / c.w**2
    V = Y @ B[..., :2, :].swapaxes(-1, -2)
    gq = (
        -2 * c.A * (V / d2[..., None] - 2 * d * (V * d).sum(-1, keepdims=True) / d2[..., None] ** 2)
    )
    diff = q[:, None, :] - q[None, :, :]
    ds = -S[..., None] * diff / (c.dc * np.maximum(cdist(q, q), 1e-12)[..., None])
    gq = gq.mean(1) + 2 * np.einsum("kij,ija->kia", (Y @ Y.swapaxes(-1, -2)).mean(1), ds)
    return vals, gm, gq


def conditional_gain(X, R, x, r, v, prior):
    """Exact one-packet decrease, with intercept in state. X has 3 columns."""
    W = np.linalg.solve(R, X)
    J = np.diag([1 / prior**2] * 2 + [0.0]) + X.T @ W
    g = x - r @ W
    a = np.linalg.solve(J, g)
    return (a[:2] @ a[:2]) / (v - r @ np.linalg.solve(R, r) + g @ a)


def estimate(q, h, y, R, mu, prior, c):
    """MAP for position, flat intercept. Profile intercept by GLS projection."""
    L = np.linalg.inv(np.linalg.cholesky(R))
    a = L @ np.ones(len(y))
    W = L - np.outer(a, a @ L) / (a @ a)

    def residual(u):
        return np.r_[W @ (mean(q, u, h, c) - y), (u - mu) / prior]

    def jac(u):
        return np.vstack((W @ gradients(q, u, h, c), np.eye(2) / prior))

    res = least_squares(residual, mu, jac=jac, method="lm", max_nfev=120)
    if not res.success:
        res = least_squares(residual, res.x, jac=jac, method="trf", max_nfev=500)
    if not res.success:
        raise ArithmeticError(res.message)
    return res.x
