"""Unknown-intercept contrast models, posterior grid and finite-separation risk."""

from dataclasses import replace

import numpy as np
from scipy.special import softmax

from src.channel.model import gradients, mean, shadow


def projection(P):
    a = P.sum(axis=-1)
    return P - a[..., None] * a[..., None, :] / a.sum(axis=-1)[..., None, None]


def grid(mu, sd, n):
    x = np.linspace(-4, 4, n)
    v = np.stack(np.meshgrid(x, x), -1).reshape(-1, 2)
    return mu + v * sd, -0.5 * (v * v).sum(1)


def posterior(q, h, y, R, mu, sd, c, n=61):
    u, lp = grid(mu, sd, n)
    P = projection(np.linalg.inv(R))
    f = mean(q, u[:, None, :], h, c)
    A = f @ P
    y = np.atleast_2d(y)
    logw = lp - 0.5 * (A * f).sum(1) + y @ A.T
    prob = softmax(logw, axis=1)
    msemean = prob @ u
    maxima = u[logw.argmax(1)]
    best = logw.max(1) - 0.5 * ((y @ P) * y).sum(1)
    return msemean, maxima, best


def quadrature(mu, sd):
    a = np.array([-np.sqrt(3.0), 0, np.sqrt(3.0)])
    g = np.stack(np.meshgrid(a, a), -1).reshape(9, 2)
    w = np.array([1.0, 4.0, 1.0]) / 6
    return np.asarray(mu)[..., None, :] + g * sd, np.outer(w, w).ravel()


def features(q, h, mu, sd, c):
    u, w = quadrature(mu, sd)
    f = mean(q, u[..., None, :], h, c)
    G = gradients(q, u[..., None, :], h, c)
    a, b = np.triu_indices(len(w), 1)
    df = f[..., a, :] - f[..., b, :]
    mass = ((u[..., a, :] - u[..., b, :]) ** 2).sum(-1) * np.sqrt(w[a] * w[b]) / 2
    return u, w, G, df, mass / mass.sum(axis=-1, keepdims=True)


def evaluate(P, feat, sd):
    u, w, G, df, weights = feat
    Q = projection(P)
    J = G.swapaxes(-1, -2) @ Q[..., None, :, :] @ G + np.eye(2) / sd**2
    loc = (J[..., 0, 0] + J[..., 1, 1]) / (J[..., 0, 0] * J[..., 1, 1] - J[..., 0, 1] ** 2)
    D = ((df @ Q) * df).sum(-1)
    return loc @ w / (2 * sd**2), (np.exp(-D / 8) * weights).sum(-1)


def greedy(q, h, mu, sd, c, count, method):
    """Global, local or mixed selection. All candidates come from recorded coordinates."""
    f = features(q, h, mu, sd, c)
    models = [replace(c, dc=c.dc * t) for t in (0.5, 1.0, 2.0)] if method == "Robust" else [c]
    R = np.array([shadow(q, b) + np.eye(len(q)) * c.w**2 for b in models])
    a, b = {"Local9": (1, 0), "Global": (0, 1), "Mixed": (0.5, 0.5), "Robust": (0.5, 0.5)}[method]
    # First site is uninformative on its own. Use an identical initialization for all four policies.
    ids = [np.argmax((gradients(q, mu, h, c) ** 2).sum(1))]
    while len(ids) < count:
        left = np.setdiff1d(np.arange(len(q)), ids)
        z = np.c_[np.broadcast_to(ids, (len(left), len(ids))), left]
        v = []
        for r in R:
            P = np.linalg.inv(r[z[:, :, None], z[:, None, :]])
            u, w, G, df, mass = f
            ff = u, w, G[:, z, :].transpose(1, 0, 2, 3), df[:, z].transpose(1, 0, 2), mass
            loc, pair = evaluate(P, ff, sd)
            v.append(a * loc + b * pair)
        ids.append(left[np.argmin(np.max(v, axis=0))])
    return np.array(ids)
