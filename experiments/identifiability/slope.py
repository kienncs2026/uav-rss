"""Unknown log-distance slope. Exact bounded-prior marginalization on a finite position grid."""

from dataclasses import replace

import numpy as np
from src.bayesian.path_loss import (
    C,
    estimate,
    features,
    precision,
)
from src.channel.model import gradients, mean, ring, save_csv
from src.geometry.radial import H
from src.paths import IDENTIFICATION as OUT
from src.paths import RADIAL

TRIALS = 2048
ALPHAS = (1.8, 2.2, 2.6)


def designs():
    import csv

    with (RADIAL / "feasibility.csv").open() as f:
        radius = float(next(csv.DictReader(f))["rmin_m"])
    q = ring(24, radius)
    off = q.copy()
    off[-1] *= 16.0 / radius
    return dict(ring=q, off=off, pair=np.vstack([ring(12, 8.0), ring(12, 16.0)[::-1]]))


def rank_check(sites):
    rows = []
    for key, q in sites.items():
        D, cov = precision(q)
        for distance in [0.0, 0.25, 1.0, 2.0, 4.0, 8.0, 12.0, 16.0]:
            ranks = []
            bounds = []
            gain = []
            distance_known = []
            for u in ring(72, distance):
                h = mean(q, u, H, C) / C.alpha
                g = gradients(q, u, H, C)
                X = np.column_stack((g, np.ones(len(q)), h))
                J = X.T @ np.linalg.solve(cov, X)
                r = np.linalg.matrix_rank(X, tol=1.0e-10)
                ranks.append(r)
                jfix = g.T @ D @ g
                sk = np.trace(np.linalg.inv(jfix))
                distance_known.append(np.sqrt(sk))
                if r == 4:
                    b = h - h.mean()
                    joint = jfix - np.outer(g.T @ D @ b, b @ D @ g) / (b @ D @ b)
                    V = np.linalg.inv(J)
                    np.testing.assert_allclose(
                        np.linalg.inv(joint), V[:2, :2], atol=1.0e-5, rtol=1.0e-5
                    )
                    bounds.append(np.sqrt(np.trace(V[:2, :2])))
                    gain.append(np.sqrt(V[3, 3]))
                elif key != "ring" or distance != 0:
                    raise AssertionError((key, distance, r))
            rows.append(
                dict(
                    design=key,
                    offset=distance,
                    min_rank=min(ranks),
                    max_rank=max(ranks),
                    known_root=np.median(distance_known),
                    unknown_root=np.median(bounds) if bounds else "",
                    alpha_sd_bound=np.median(gain) if gain else "",
                )
            )
            if distance == 0:
                print(rows[-1], flush=True)
    save_csv(OUT / "identification.csv", rows)


def main():
    sites = designs()
    rank_check(sites)
    union, idx = np.unique(np.vstack(list(sites.values())), axis=0, return_inverse=True)
    ix = idx.reshape(3, 24)
    rows = []
    raw = {}
    refine = []
    for sd in (4.0, 8.0):
        rng = np.random.default_rng(73000 + int(sd))
        u = rng.normal(size=(TRIALS, 2)) * sd
        eps = rng.normal(size=(TRIALS, len(union))) @ np.linalg.cholesky(precision(union)[1]).T
        boot = rng.integers(0, TRIALS, size=(3000, TRIALS), dtype=np.int32)
        for alpha in ALPHAS:
            y = -40.0 + mean(union, u[:, None, :], H, replace(C, alpha=alpha)) + eps
            for k, (key, q) in enumerate(sites.items()):
                obs = y[:, ix[k]]
                pred = estimate(features(q, sd), obs, alpha, True)
                e = np.sum((pred - u[:, None, :]) ** 2, axis=-1)
                raw[f"{key}_{int(sd)}_{int(round(alpha * 10))}"] = e
                truth, fixed, unknown = np.sqrt(e.mean(0))
                diff = np.sqrt(e[:, 2][boot].mean(1)) - np.sqrt(e[:, 1][boot].mean(1))
                low, high = np.percentile(diff, [2.5, 97.5])
                rows.append(
                    dict(
                        design=key,
                        sd=sd,
                        true_alpha=alpha,
                        oracle=truth,
                        fixed=fixed,
                        marginal=unknown,
                        diff=unknown - fixed,
                        lo=low,
                        hi=high,
                    )
                )
                z = estimate(features(q, sd, 151, 5.0), obs[:128], alpha)
                err = np.sqrt(np.mean(np.sum((z - u[:128, None, :]) ** 2, axis=-1), axis=0))
                refine.append(
                    dict(
                        sd=sd,
                        design=key,
                        alpha=alpha,
                        max_abs_rmse_change=max(abs(err - np.sqrt(e[:128].mean(0)))),
                    )
                )
                print(sd, alpha, key, np.round([truth, fixed, unknown, low, high], 4), flush=True)
    save_csv(OUT / "slope.csv", rows)
    save_csv(OUT / "slope_refine.csv", refine)
    np.savez_compressed(OUT / "slope_errors.npz", **raw)


if __name__ == "__main__":
    main()
