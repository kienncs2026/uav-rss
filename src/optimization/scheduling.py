"""Finite tour search and contrast-based sequential scheduling with repeated visits."""

from dataclasses import replace
from time import perf_counter

import numpy as np
from scipy.spatial.distance import cdist
from scipy.special import expit, log_expit, softmax

from src.bayesian.inference import evaluate, features, grid
from src.channel.model import Channel, gradients, mean, ring, shadow

H = 24.0
V = 6.0
TAU = 1.0
SETTLE = 1.0
PER = 12
MAX = 16
C = Channel()


def power(v):
    a = v * v / (2 * 4.03**2)
    return (
        79.86 * (1 + 3 * v * v / 120**2)
        + 88.63 * np.sqrt(np.sqrt(1 + a * a) - a)
        + 0.5 * 0.6 * 1.225 * 0.05 * 0.503 * v**3
    )


def cost(q, budget):
    t = np.linalg.norm(q - np.roll(q, 1, axis=0), axis=1).sum() / V
    h = SETTLE * len(q) + TAU * budget
    return t + h, power(V) * t + power(0) * h


def layouts(k, kind, seed):
    rng = np.random.default_rng(seed)
    if kind == "uniform":
        return rng.uniform(-42, 42, (k, 2))
    if kind == "cluster":
        return np.where(np.arange(k)[:, None] % 2 == 0, [-21.0, -9.0], [22.0, 11.0]) + rng.normal(
            0, 4, (k, 2)
        )
    x = rng.uniform(-52, 52, (160, 2))
    s = [0]
    while len(s) < k:
        s.append(int(np.argmax(cdist(x, x[s]).min(1))))
    return x[s]


def routes(mu, n, k):
    u = mu.mean(0)
    x = mu - u
    vec = np.linalg.eigh(x.T @ x)[1][:, ::-1] if k > 1 else np.eye(2)
    routes = []
    for radius, axis in [
        (32, 1.0),
        (16, 1.0),
        (24, 1.0),
        (42, 1.0),
        (56, 1.0),
        (36, 0.55),
        (52, 0.55),
        (64, 0.6),
    ]:
        q = (ring(n, radius) * [1, axis]) @ vec.T + u
        t, e = cost(q, k * PER)
        if t <= 86 + k * PER and e <= (78 + k * PER) * power(0):
            routes.append(q)
    assert len(routes) > 2
    return routes


def logit(q, u, c=C):
    d2 = ((q - u[..., None, :]) ** 2).sum(-1) + H**2
    return c.A / 2.5 * np.log(85 / np.sqrt(d2))


def loss(L, B, name):
    if name in ["Local9", "Fisher4", "Liu", "Coverage"]:
        return L
    if name == "Global":
        return B
    return 0.5 * (L + B)


def models(method):
    return [0.5, 1.0, 2.0] if method == "Robust" else [1.0]


def design_data(q, mu, sd, method):
    feat = features(q, H, mu, sd, C)
    if method == "Fisher4":
        u = mu[:, None, :] + ring(4, sd * np.sqrt(2))
        feat = u, np.ones(4) / 4, gradients(q, u[:, :, None, :], H, C), feat[3], feat[4]
    if method == "Liu":
        feat = (
            mu[:, None, :],
            np.ones(1),
            gradients(q, mu[:, None, None, :], H, C),
            feat[3],
            feat[4],
        )
    S = np.array([shadow(q, replace(C, dc=C.dc * b)) for b in models(method)])
    return feat, S, C.w**2 / expit(logit(q, mu))


def rank(q, mu, sd, method):
    f, S, v = design_data(q, mu, sd, method)
    if method == "Coverage":
        u, w = f[:2]
        return (((q - u[:, :, None, :]) ** 2).sum(-1).min(-1) @ w).max()
    r = S[:, None] + np.eye(len(q)) * v[:, None, :] * len(q) / PER
    L, B = evaluate(np.linalg.inv(r), f, sd)
    return loss(L, B, method).max()


def schedule(q, mu, sd, method, total=None, cap=MAX, check=False):
    # First packet anchors the contrasts. Future receiver errors are independent,
    # even if the same site is chosen repeatedly. T stores conditional covariance
    # excluding the fresh receiver error. Z stores conditional mean features.
    f, S, v = design_data(q, mu, sd, method)
    _, w, G, df, mass = f
    k, n = v.shape
    total = k * PER if total is None else total
    assert 3 * k <= total <= cap * k
    x = np.concatenate([G.transpose(0, 2, 1, 3).reshape(k, n, -1), df.transpose(0, 2, 1)], 2)
    j = np.argmax((gradients(q, mu[:, None], H, C) ** 2).sum(-1) / v, axis=-1)
    rows = np.arange(k)
    s = S[:, j, :]
    T = (
        S[:, None]
        - s[:, :, :, None]
        - s[:, :, None, :]
        + (S[:, j, j] + v[rows, j])[:, :, None, None]
    )
    Z = np.broadcast_to(x - x[rows, j, None, :], (len(S),) + x.shape).copy()
    IX = np.arange(len(S))[:, None]
    J = np.broadcast_to(np.eye(2) / sd**2, (len(S), k, 1, len(w), 2, 2)).copy()
    D = np.zeros((len(S), k, 1, 36))
    seq = [j]
    costs = [np.ones(k)]
    for b in range(1, cap):
        var = T.diagonal(axis1=-2, axis2=-1) + v
        W = Z / np.sqrt(var)[..., None]
        g = W[..., : 2 * len(w)].reshape(len(S), k, n, len(w), 2)
        JJ = J + g[..., None] * g[..., None, :]
        L = (
            ((JJ[..., 0, 0] + JJ[..., 1, 1]) / (JJ[..., 0, 0] * JJ[..., 1, 1] - JJ[..., 0, 1] ** 2))
            @ w
            / (2 * sd**2)
        )
        DD = D + W[..., 2 * len(w) :] ** 2
        B = (np.exp(-DD / 8) * mass[:, None, :]).sum(-1)
        y = loss(L, B, method).max(0)
        j = y.argmin(1)
        seq.append(j)
        costs.append(y[rows, j])
        J = JJ[IX, rows, j][:, :, None]
        D = DD[IX, rows, j][:, :, None]
        a = T[IX, rows, j, :][:, :, :, None]
        gain = a / var[IX, rows, j, None, None]
        T = T - gain * a.swapaxes(-1, -2)
        Z = Z - gain * Z[IX, rows, j, :][:, :, None, :]
    costs = np.array(costs).T
    assert (np.diff(costs, axis=1) < 1e-8).all()
    used = np.full(k, 3)
    for _ in range(total - 3 * k):
        idx = np.argmax(np.where(used < cap, costs[rows, used - 1], -1.0))
        used[idx] += 1
    m = np.zeros((k, n), int)
    for a, t in enumerate(used):
        m[a] = np.bincount(np.array(seq)[:t, a], minlength=n)
    val = costs[rows, used - 1]
    if check:
        d = np.eye(n) * (m / v)[:, :, None]
        P = np.linalg.solve(np.eye(n) + d @ S[:, None], np.broadcast_to(d, (len(S), k, n, n)))
        assert np.max(abs(loss(*evaluate(P, f, sd), method).max(0) - val)) < 1.0e-8
    return m, float(val.max())


def plan(bank, mu, sd, method, check=False):
    t = perf_counter()
    j = 0 if method == "Liu" else int(np.argmin([rank(q, mu, sd, method) for q in bank]))
    q = bank[j]
    m, y = schedule(q, mu, sd, method, check=check)
    return q, m, y, j, perf_counter() - t


def balanced(k, n):
    m = np.full((k, n), PER // n, dtype=int)
    for i in range(k):
        m[i, (np.floor(np.arange(PER % n) * n / (PER % n)).astype(int) + i) % n] += 1
    return m


def infer_batch(q, mu, sd, m, received, y, c, n):
    # Conditional on the realized counts, including their binomial likelihood.
    # With zero or one successful site, RSS adds no contrast information.
    v = received / c.w**2
    D = v[:, :, None] * np.eye(len(q))
    P = np.linalg.solve(np.eye(len(q)) + D @ shadow(q, c), D)
    a = P.sum(-1)
    Q = P - a[:, :, None] * a[:, None, :] / np.maximum(a.sum(-1), 1.0e-15)[:, None, None]
    u, lp = grid(mu, sd, n)
    f = mean(q, u[:, None, :], H, c)
    phi = (f[:, :, None] * f[:, None, :]).reshape(len(u), -1)
    ratios = logit(q, u, c)
    ll = lp + log_expit(-ratios) @ m + received @ ratios.T
    ll += ((Q @ y[:, :, None]).squeeze(-1) @ f.T) - 0.5 * Q.reshape(len(Q), -1) @ phi.T
    return softmax(ll, axis=1) @ u


def simulate(plans, mu, sd, truth_l, seed, trials=64, grid_n=33):
    rng = np.random.default_rng(seed)
    k = len(mu)
    n = len(plans[0][0])
    union, inv = np.unique(np.concatenate([p[0] for p in plans]), axis=0, return_inverse=True)
    indices = inv.reshape(len(plans), n)
    true_c = replace(C, dc=truth_l)
    # Same primary random draws at shared sites and across the three length settings.
    ch = np.linalg.cholesky(shadow(union, true_c) + np.eye(len(union)) * 1.0e-11)
    errs = np.zeros((len(plans), k, trials))
    delivery = np.zeros((len(plans), k))
    for i, ctr in enumerate(mu):
        x = ctr + sd * rng.normal(size=(trials, 2))
        field = mean(union, x[:, None, :], H, C) + rng.normal(size=(trials, len(union))) @ ch.T
        prob = expit(logit(union, x))
        mask = rng.random((trials, len(union), MAX)) < prob[..., None]
        z = rng.normal(size=mask.shape) * C.w
        for h, ((q, m, *_), ids) in enumerate(zip(plans, indices)):
            ok = mask[:, ids, :] & (np.arange(MAX) < m[i, :, None])
            rec = ok.sum(-1)
            y = field[:, ids] + (ok * z[:, ids]).sum(-1) / np.maximum(rec, 1)
            pred = infer_batch(q, ctr, sd, m[i], rec, y, C, grid_n)
            errs[h, i] = np.linalg.norm(pred - x, axis=1)
            delivery[h, i] = rec.mean(0).sum() / m[i].sum()
    return errs, delivery
