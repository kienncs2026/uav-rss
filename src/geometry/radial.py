"""Known-slope geometry, local information and nonlinear grid inference."""

import numpy as np
from scipy.optimize import minimize_scalar
from scipy.spatial.distance import cdist
from scipy.special import roots_legendre, softmax

H = 8.0
ELL = 4.0
S = 3.0
W = 2.0
A = 22 / np.log(10.0)
M = 28


def polygon(n, r):
    t = 2 * np.pi * np.arange(n) / n
    return r * np.column_stack((np.cos(t), np.sin(t)))


def tour():
    return np.vstack((polygon(12, H), polygon(12, 2 * H)[::-1]))


def budget(q):
    d = np.linalg.norm(np.diff(np.vstack(([0.0, 0.0], q, [0.0, 0.0])), axis=0), axis=1).sum()
    t = d / 6
    return d, t + 2.5 * len(q), 145 * t + 165 * 2.5 * len(q)


def covariance(q, ell):
    return S**2 * np.exp(-cdist(q, q) / ell) + np.eye(len(q)) * W**2


def Qmat(q, ell):
    P = np.linalg.inv(covariance(q, ell))
    a = P.sum(0)
    return P - np.outer(a, a) / a.sum()


def position(q, u, Q):
    d = q - u[..., None, :]
    G = A * d / ((d * d).sum(-1) + H * H)[..., None]
    J = G.swapaxes(-1, -2) @ Q @ G
    return np.trace(np.linalg.inv(J), axis1=-2, axis2=-1)


def norm(F):
    return F * A**2 / (4 * H**2 * S**2)


def ring_score(n, x, ell):
    theta = 2 * np.pi * np.arange(n) / n
    c = np.mean(np.cos(theta) * np.exp(-2 * x * H / ell * np.sin(theta / 2)))
    return (c + W**2 / (n * S**2)) * (1 + x * x) ** 2 / x**2


def best(n, ell):
    opt = minimize_scalar(
        lambda z: ring_score(n, z, ell),
        bounds=(0.05, 4.0),
        method="bounded",
        options={"xatol": 1.0e-11},
    )
    q = polygon(n, H * opt.x)
    assert abs(norm(position(q, np.zeros(2), Qmat(q, ell))) - opt.fun) < 1.0e-10
    return q


# This numerical sweep is descriptive. Only exact.py certifies the displayed parameter cases.
nodes, weights = roots_legendre(220)
cosine = np.cos((nodes + 1) * np.pi / 2)


def c1(x, y, ratio):
    d = np.sqrt((x - y) ** 2 + 2 * x * y * (1 - cosine))
    return 0.5 * (weights @ (cosine * np.exp(-d / ratio)))


def lower(ratio):
    eta = W**2 / (M * S**2)

    def f(x):
        return (c1(x, x, ratio) + eta) * (1 + x * x) ** 2 / x**2

    o = minimize_scalar(f, bounds=(0.04, 5.0), method="bounded")
    return o.x, o.fun


def rss(q, u):
    return -0.5 * A * np.log(((q - u[..., None, :]) ** 2).sum(-1) + H**2)


def grid_est(q, sd, y, n=61, width=4.0):
    p = np.linspace(-width, width, n)
    v = np.stack(np.meshgrid(p, p), axis=-1).reshape(-1, 2)
    u = v * sd
    lp = -0.5 * (v * v).sum(1)
    f = rss(q, u)
    B = f @ Qmat(q, ELL)
    intercept = lp - 0.5 * (f * B).sum(1)
    return np.vstack(
        [softmax(w @ B.T + intercept, axis=1) @ u for w in np.array_split(y, max(1, len(y) // 96))]
    )
