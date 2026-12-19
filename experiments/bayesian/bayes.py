"""Four fixed-budget designs for an unknown log-distance slope. No use of test draws in search."""

import json
import sys
import time

import numpy as np
from scipy.spatial.distance import pdist
from scipy.special import ndtri, softmax
from scipy.stats import qmc
from src.bayesian.path_loss import HI, LO, C, features, log_integral, precision
from src.channel.model import dump, mean, ring, save_csv
from src.geometry.radial import H
from src.paths import BAYES as OUT

N = 24
CAP = 6 * min(92 - 60, (14200 - 165 * 60) / 145)
SD = (2, 4, 8)
FAMILIES = ("circle", "one", "two", "free")
NSEARCH = 96
NTRAIN = 512
NVAL = 1024
NTEST = 4096


def length(q):
    return (
        np.linalg.norm(q[0])
        + np.linalg.norm(q[-1])
        + np.linalg.norm(np.diff(q, axis=0), axis=1).sum()
    )


def path(a, r):
    if a == "circle":
        return ring(24, r[0])
    if a == "two":
        return np.vstack((ring(12, r[0]), ring(12, r[1])[::-1]))
    if a == "one":
        # Keep 23 vertices of a regular 24-gon. Pick the shortest path over cyclic
        # breaks of these 23 vertices and insertion anywhere, including depot legs.
        q = ring(24, r[0])[:23]
        b = r[1] * np.array([np.cos(r[2]), np.sin(r[2])])
        ids = (np.arange(23)[None, :] + np.arange(23)[:, None]) % 23
        p = np.zeros((23, 25, 2))
        p[:, 1:-1] = q[ids]
        legs = np.linalg.norm(np.diff(p, axis=1), axis=2)
        fromb = np.linalg.norm(p - b, axis=2)
        score = legs.sum(1)[:, None] - legs + fromb[:, :-1] + fromb[:, 1:]
        j, i = np.unravel_index(np.argmin(score), score.shape)
        return np.insert(q[ids[j]], i, b, axis=0)
    return np.asarray(r).reshape(24, 2)


def admissible(q):
    return (
        length(q) <= CAP + 1.0e-10
        and np.linalg.norm(q, axis=1).max() <= 24 + 1.0e-10
        and pdist(q).min() > 1.0e-6
    )


def draws(seed, sd, n):
    # Quasi-random points for search only. The test sample is ordinary iid Monte Carlo.
    x = qmc.Sobol(3 + N, scramble=True, seed=seed).random_base2(int(np.log2(n)))
    return ndtri(x[:, :2]) * sd, LO + (HI - LO) * x[:, 2], ndtri(x[:, 3:])


def estimate(q, y, sd, n, span, oracle=None):
    u, lp, B, v = features(q, sd, n, span)
    preds = []
    for ix in np.array_split(np.arange(len(y)), int(np.ceil(len(y) / 96))):
        z = (y[ix] - y[ix].mean(axis=1, keepdims=True)) @ B.T
        l = log_integral(z, v)
        a = softmax(l + lp, axis=1) @ u
        if oracle is not None:
            b = oracle[ix, None]
            c = softmax(z * b - 0.5 * v * b * b + lp, axis=1) @ u
            preds.append(np.stack([a, c], axis=1))
        else:
            preds.append(a)
    return np.concatenate(preds)


def score(q, sample, sd, n):
    truth, alpha, noise = sample
    y = mean(q, truth[:, None, :], H, C) * (alpha / C.alpha)[:, None]
    y += noise @ np.linalg.cholesky(precision(q)[1]).T
    pred = estimate(q, y, sd, n, 4.0)
    return float(np.sqrt(np.mean(np.sum((pred - truth) ** 2, axis=1))))


def choices(family, sd):
    # One initial batch and one adaptive batch, same number of feasible scores.
    rng = np.random.default_rng(302104 + 100 * sd + FAMILIES.index(family))
    train = draws(614000 + sd, sd, NTRAIN)
    val = draws(715000 + sd, sd, NVAL)
    cand = []
    seen = set()

    def evaluate(x):
        q = path(family, x)
        if family in ("one", "two") and abs(x[1] - x[0]) < 1.0e-6:
            return
        if not admissible(q):
            return
        h = q.round(7).tobytes()
        if h in seen:
            return
        seen.add(h)
        L = length(q)
        cand.append(
            dict(
                sd=sd,
                family=family,
                id=len(cand),
                q=q,
                params=x,
                length=L,
                seconds=60 + L / 6,
                joules=9900 + 145 * L / 6,
                train=score(q, train, sd, 25),
                validation=None,
            )
        )

    if family == "circle":
        for x in np.linspace(4.0, CAP / length(ring(24, 1.0)), NSEARCH):
            evaluate([x])
    if family == "one":
        for r in [9.0, 12.0, 16.0, 20.0]:
            for h in [1.0, 7.0, 16.0, 23.0]:
                evaluate([r, h, -np.pi / 12])
    if family == "two":
        for x in [
            (5.0, 10.0),
            (8.0, 16.0),
            (5.0, 19.0),
            (9.5, 16.0),
            (6.0, 14.0),
            (6.0, 17.0),
            (4.0, 21.0),
        ]:
            evaluate(list(x))
    if family == "free":
        # Seeds are fixed before training. No fitted route from any other family enters.
        for r in [7.0, 10.0, 13.0, 16.0, 19.0, 22.0]:
            evaluate(ring(24, r).ravel())
        for x in [(4.0, 11.0), (8.0, 16.0), (6.0, 18.0), (5.0, 19.0), (9.0, 13.0), (10.0, 15.0)]:
            evaluate(path("two", x).ravel())
    for _ in range(20000):
        i = len(cand)
        if i == NSEARCH:
            break
        if family in ("one", "two"):
            if i < 56:
                x = [rng.uniform(4, 22), rng.uniform(0.1, 24)]
                if family == "one":
                    x += [rng.uniform(-np.pi, np.pi)]
            else:
                x = np.array(sorted(cand, key=lambda c: c["train"])[int(rng.integers(5))]["params"])
                x = x + rng.normal(size=len(x)) * np.array([2.4, 3.6, 0.7][: len(x)]) * (
                    1 - (i - 56) / 50
                )
                if not (4 <= x[0] <= 23 and 0 < x[1] <= 24):
                    continue
            if family == "two":
                x = sorted(x)
            evaluate(x)
        elif family == "free":
            if i < 24:
                a = np.linspace(0, rng.uniform(2, 3.5) * np.pi, N)
                rad = np.linspace(rng.uniform(2, 10), rng.uniform(12, 22), N)
                q = rad[:, None] * np.column_stack([np.cos(a), np.sin(a)])
            else:
                top = sorted(cand, key=lambda c: c["train"])[:4]
                q = top[int(rng.integers(4))]["q"].copy()
                step = 1.75 * (1 - (i - 24) / 86)
                q += step * (rng.normal(size=q.shape) + rng.normal(size=(1, 2)) * 0.55)
            q *= min(1, CAP / length(q), 24 / np.linalg.norm(q, axis=1).max())
            evaluate(q.ravel())
    assert len(cand) == NSEARCH
    short = sorted(cand, key=lambda c: c["train"])[:4]
    for z in short:
        z["validation"] = score(z["q"], val, sd, 41)
    pick = min(short, key=lambda z: z["validation"])
    print(
        sd,
        family,
        pick["id"],
        round(pick["length"], 2),
        np.round(pick["params"][:3], 3),
        round(pick["validation"], 4),
        flush=True,
    )
    return cand, pick


def design():
    t = time.perf_counter()
    allc = []
    winners = []
    for sd in SD:
        for a in FAMILIES:
            c, pick = choices(a, sd)
            allc += c
            winners.append(pick)
        dump(OUT / "candidates.json", allc)
        dump(OUT / "winners.json", winners)
        print("Search seconds", round(time.perf_counter() - t, 1), flush=True)


def test():
    winners = json.loads((OUT / "winners.json").read_text())
    summary = []
    comparisons = []
    raw = {}
    refine = []
    for sd in SD:
        s = [r for r in winners if r["sd"] == sd]
        assert [r["family"] for r in s] == list(FAMILIES)
        q = np.array([r["q"] for r in s])
        union, inv = np.unique(q.reshape(-1, 2), axis=0, return_inverse=True)
        rng = np.random.default_rng(816000 + sd)
        truth = rng.normal(size=(NTEST, 2)) * sd
        alpha = rng.uniform(LO, HI, NTEST)
        # Identical observations at shared sites, field covariance on the full union.
        eps = rng.normal(size=(NTEST, len(union))) @ np.linalg.cholesky(precision(union)[1]).T
        y = -40 + mean(union, truth[:, None, :], H, C) * (alpha / C.alpha)[:, None] + eps
        err = []
        for j, idx in enumerate(inv.reshape(4, N)):
            Y = y[:, idx]
            pred = estimate(q[j], Y, sd, 61, 4.0, alpha)
            error = np.sum((pred - truth[:, None, :]) ** 2, axis=2)
            fine = estimate(q[j], Y[:128], sd, 151, 5.0, alpha[:128])
            ref = np.sqrt(np.mean(np.sum((fine - truth[:128, None, :]) ** 2, axis=2), axis=0))
            change = abs(np.sqrt(error[:128].mean(0)) - ref)
            refine.append(dict(sd=sd, family=FAMILIES[j], marginal=change[0], oracle=change[1]))
            rm = np.sqrt(error.mean(0))
            z = s[j]
            summary.append(
                dict(
                    sd=sd,
                    family=z["family"],
                    id=z["id"],
                    length=z["length"],
                    joules=z["joules"],
                    seconds=z["seconds"],
                    train=z["train"],
                    validation=z["validation"],
                    rmse=rm[0],
                    oracle=rm[1],
                )
            )
            print("test", sd, FAMILIES[j], np.round(rm, 5), change, flush=True)
            err.append(error)
        err = np.array(err)
        raw["s" + str(sd)] = err
        # Resample the same test indices for every method in this width.
        rng = np.random.default_rng(917000 + sd)
        roots = np.sqrt(err.mean(1))
        boot = []
        for _ in range(50):
            ix = rng.integers(0, NTEST, (100, NTEST))
            boot.append(np.sqrt(err[:, ix, :].mean(axis=2)))
        boot = np.concatenate(boot, axis=1)
        for a, b in [(1, 0), (2, 0), (2, 1), (3, 0), (3, 1), (3, 2)]:
            margins = [roots[a, j] - roots[b, j] for j in (0, 1)]
            vals = boot[a] - boot[b]
            for metric, point, data in [
                ("integrated", margins[0], vals[:, 0]),
                ("oracle", margins[1], vals[:, 1]),
                ("interaction", margins[0] - margins[1], vals[:, 0] - vals[:, 1]),
            ]:
                lo, hi = np.percentile(data, [2.5, 97.5])
                low9, high9 = np.percentile(data, [100 / 120, 100 - 100 / 120])
                comparisons.append(
                    dict(
                        sd=sd,
                        a=FAMILIES[a],
                        b=FAMILIES[b],
                        metric=metric,
                        diff=point,
                        lo=lo,
                        hi=hi,
                        lo_family=low9,
                        hi_family=high9,
                    )
                )
        save_csv(OUT / "accuracy.csv", summary)
        save_csv(OUT / "comparisons.csv", comparisons)
        save_csv(OUT / "grid.csv", refine)
        np.savez_compressed(OUT / "bayes_errors.npz", **raw)


if __name__ == "__main__":
    if len(sys.argv) == 1 or "design" in sys.argv:
        design()
    if len(sys.argv) == 1 or "test" in sys.argv:
        test()
