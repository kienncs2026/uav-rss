"""Fixed-budget split proposals. Reuse the integer scheduler and posterior of the multi-device experiment."""

import time
from functools import lru_cache

import numpy as np
from scipy.special import expit, roots_legendre
from src.bayesian.inference import evaluate
from src.channel.model import Channel, dump, mean, ring, save_csv, shadow
from src.optimization import scheduling as m
from src.paths import MULTI as OUT

SD = 12.0
H = m.H
LEVELS = (12, 30)
LOADS = (2, 4, 8, 16)
KINDS = ("cluster", "uniform", "sparse")
METHODS = ("circle", "bank", "equal", "random", "split")
TRIALS = 128
REPS = 6
N = 8
ANGLES = 8
ROUNDS = 2
R = np.arange(12, 101) / 40
G = R / (1 + R**2)
DIRECTION = ring(ANGLES, 1.0)


def angular(x, y, kappa, n=120):
    t, w = roots_legendre(n)
    z = np.cos((t + 1) * np.pi / 2)
    dist = np.sqrt(((x - y) ** 2)[..., None] + (2 * x * y)[..., None] * (1 - z))
    return np.exp(-dist / kappa) @ (z * w / 2)


@lru_cache(None)
def reference(length, count, order=120):
    eta = (2 / 3) ** 2 / count
    diag = angular(R, R, length / H, order)
    i = int(np.argmin((diag + eta) / G**2))
    cross = angular(R, R[i], length / H, order)
    F = (diag[i] + eta) * G / G[i] - cross
    gaps = np.abs(F) - eta
    gaps[i] = 0.0
    j = int(np.argmax(gaps))
    return i, j, float(gaps[j]), float(F[j])


def priced(q):
    n = len(q)
    flight = np.linalg.norm(q - np.roll(q, 1, axis=0), axis=1).sum() / m.V
    return flight + n <= 86 + 1e-9 and m.power(m.V) * flight / m.power(0) + n <= 78 + 1e-9


def insert(q, v):
    prev = np.roll(q, 1, axis=0)
    d = (
        np.linalg.norm(q - v, axis=1)
        + np.linalg.norm(prev - v, axis=1)
        - np.linalg.norm(q - prev, axis=1)
    )
    return np.insert(q, int(d.argmin()), v, axis=0)


def edit(q, a, b, prune):
    if prune:
        # Replace the nearest distinct pair, then choose the cheapest available insertion edges.
        cost = np.linalg.norm(q - a, axis=1)[:, None] + np.linalg.norm(q - b, axis=1)[None, :]
        np.fill_diagonal(cost, np.inf)
        ij = np.unravel_index(np.argmin(cost), cost.shape)
        q = np.delete(q, ij, axis=0)
    return insert(insert(q, a), b)


def per_user(q, t, mu):
    f, S, v = m.design_data(q, mu, SD, "Mixed")
    D = np.eye(len(q)) * (t / v)[:, :, None]
    P = np.linalg.solve(np.eye(len(q)) + D @ S[0], D)
    return sum(evaluate(P, f, SD)) / 2


def assign(q, mu):
    t, y = m.schedule(q, mu, SD, "Mixed")
    return q, t, y


def improve(start, mu, ell, name, seed, prune_only=False):
    curr = start
    rng = np.random.default_rng(seed)
    trace = []
    for r in range(ROUNDS):
        q, counts, score = curr
        costs = per_user(q, counts, mu)
        assert abs(costs.max() - score) < 1.0e-8
        target = int(costs.argmax())
        b = int(counts[target].sum())
        i, j, gap, F = reference(ell, b)
        if name == "equal":
            j = i
        elif name == "random":
            j = int(rng.choice(np.delete(np.arange(len(R)), i)))
        elif gap <= 1.0e-10:
            break
        best = curr
        bestid = -1
        tested = 0
        for a in range(ANGLES):
            x = mu[target] + H * R[i] * DIRECTION[a]
            y = mu[target] + H * R[j] * DIRECTION[(a + ANGLES // 4) % ANGLES]
            for p in (1,) if prune_only else (0, 1):
                cand = edit(q, x, y, p)
                if not priced(cand):
                    continue
                tested += 1
                trial = assign(cand, mu)
                if trial[2] < best[2] - 1.0e-10:
                    best = trial
                    bestid = 2 * a + p
        trace.append(
            dict(
                step=r + 1,
                user=target,
                count=b,
                r=R[i],
                y=R[j],
                max_excess=gap,
                sign=int(np.sign(F)),
                feasible=tested,
                edit=bestid,
                before=score,
                after=best[2],
            )
        )
        curr = best
        if bestid < 0:
            break
    return curr, trace


def design(mu, ell, seed, prune_only=False):
    # m.C is the module's design and inference channel. The probability law uses alpha only.
    m.C = Channel(dc=ell)
    family = m.routes(mu, N, len(mu))
    assert len(family) == 8
    start = time.perf_counter()
    circles = [assign(q, mu) for q in family[:5]]
    first = min(circles, key=lambda z: z[2])
    tstart = time.perf_counter() - start
    other = [assign(q, mu) for q in family[5:]]
    plans = [first, min(circles + other, key=lambda z: z[2])]
    logs = [[], []]
    times = [tstart, time.perf_counter() - start]
    for policy in METHODS[2:]:
        t = time.perf_counter()
        best, log = improve(first, mu, ell, policy, seed, prune_only)
        times.append(time.perf_counter() - t + tstart)
        plans.append(best)
        logs.append(log)
    for q, x, y in plans:
        assert (
            priced(q) and x.sum() == 12 * len(mu) and x.sum(1).max() <= 16 and x.sum(1).min() >= 3
        )
        assert abs(per_user(q, x, mu).max() - y) < 1.0e-8
    return plans, logs, times


def test(plans, mu, seed, trials=TRIALS, n=33):
    rng = np.random.default_rng(seed)
    union, inv = np.unique(np.vstack([p[0] for p in plans]), axis=0, return_inverse=True)
    ids = np.split(inv.ravel(), np.cumsum([len(p[0]) for p in plans])[:-1])
    ch = np.linalg.cholesky(shadow(union, m.C) + np.eye(len(union)) * 1.0e-11)
    err = np.zeros((len(plans), len(mu), trials))
    for i, ctr in enumerate(mu):
        u = ctr + SD * rng.normal(size=(trials, 2))
        field = mean(union, u[:, None, :], H, m.C) + rng.normal(size=(trials, len(union))) @ ch.T
        ok = rng.random((trials, len(union), 16)) < expit(m.logit(union, u))[..., None]
        noise = rng.normal(size=ok.shape) * m.C.w
        for j, ((q, x, _), ix) in enumerate(zip(plans, ids)):
            hit = ok[:, ix, :] & (np.arange(16) < x[i, :, None])
            rec = hit.sum(-1)
            y = field[:, ix] + (hit * noise[:, ix]).sum(-1) / np.maximum(rec, 1)
            pred = m.infer_batch(q, ctr, SD, x[i], rec, y, m.C, n)
            err[j, i] = ((pred - u) ** 2).sum(1)
    return err


def run_cell(k, layout, rep, ell, prune_only=False):
    seed = 625000 + 1000 * k + 100 * KINDS.index(layout) + rep
    mu = m.layouts(k, layout, seed)
    plans, trace, times = design(mu, ell, seed + 70000 + ell, prune_only)
    err = test(plans, mu, seed + 80000 + ell)
    rows = []
    designs = []
    for ix, (name, (q, t, y), log, elapsed) in enumerate(zip(METHODS, plans, trace, times)):
        st, en = m.cost(q, 12 * k)
        z = dict(
            k=k,
            layout=layout,
            rep=rep,
            ell=ell,
            seed=seed,
            method=name,
            score=y,
            n=len(q),
            tried=len(log) * (1 if prune_only else 2) * ANGLES,
            feasible=sum(a["feasible"] for a in log),
            accepted=sum(a["edit"] >= 0 for a in log),
            replaced=sum(a["edit"] >= 0 and a["edit"] % 2 == 1 for a in log),
            time=st,
            energy=en,
            run_ms=elapsed * 1000,
            mse=err[ix].mean(),
            worst=err[ix].mean(1).max(),
        )
        rows.append(z)
        designs.append(dict(**z, mu=mu, q=q, m=t, trace=log))
    return rows, designs, err


def main():
    started = time.perf_counter()
    rows = []
    designs = []
    raw = {}
    for k in LOADS:
        for rep in range(REPS):
            for layout in KINDS:
                for ell in LEVELS:
                    x, d, e = run_cell(k, layout, rep, ell)
                    rows += x
                    designs += d
                    raw[f"k{k}_{layout}_{rep}_{ell}"] = e
            print(k, rep, round(time.perf_counter() - started, 1), flush=True)
        save_csv(OUT / "missions.csv", rows)
        dump(OUT / "designs.json", designs)
        np.savez_compressed(OUT / "errors.npz", **raw)


if __name__ == "__main__":
    main()
