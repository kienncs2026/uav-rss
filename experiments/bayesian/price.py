"""Posterior cost of withholding the true slope, directly from paired posterior means."""

import json

import numpy as np
from src.bayesian.path_loss import HI, LO, C, precision
from src.channel.model import mean, save_csv
from src.geometry.radial import H
from src.paths import BAYES as OUT

from experiments.bayesian.bayes import FAMILIES, NTEST, SD, estimate


def main():
    winners = json.loads((OUT / "winners.json").read_text())
    main = np.load(OUT / "bayes_errors.npz")
    rows = []
    contrasts = []
    raw = {}
    for sd in SD:
        selected = [w for w in winners if w["sd"] == sd]
        qs = np.array([r["q"] for r in selected])
        union, inv = np.unique(qs.reshape(-1, 2), axis=0, return_inverse=True)
        rng = np.random.default_rng(816000 + sd)
        truth = rng.normal(size=(NTEST, 2)) * sd
        alpha = rng.uniform(LO, HI, NTEST)
        eps = rng.normal(size=(NTEST, len(union))) @ np.linalg.cholesky(precision(union)[1]).T
        y = -40 + mean(union, truth[:, None, :], H, C) * (alpha / C.alpha)[:, None] + eps
        pred = np.array(
            [estimate(q, y[:, ix], sd, 61, 4.0, alpha) for q, ix in zip(qs, inv.reshape(4, 24))]
        )
        e = ((pred - truth[None, :, None, :]) ** 2).sum(-1)
        np.testing.assert_allclose(e, main["s" + str(sd)], rtol=1e-9, atol=1e-9)
        loss = ((pred[:, :, 0] - pred[:, :, 1]) ** 2).sum(-1)
        resid = e[:, :, 0] - e[:, :, 1] - loss
        raw["means" + str(sd)] = pred
        raw["truth" + str(sd)] = truth
        raw["alpha" + str(sd)] = alpha
        raw["price" + str(sd)] = loss
        rng = np.random.default_rng(917000 + sd)
        stats = []
        for _ in range(50):
            ix = rng.integers(0, NTEST, (100, NTEST))
            stats.append(loss[:, ix].mean(2))
        b = np.hstack(stats)
        for j, a in enumerate(FAMILIES):
            lo, hi = np.percentile(b[j], [2.5, 97.5])
            rows.append(
                dict(
                    sd=sd,
                    family=a,
                    price=loss[j].mean(),
                    lo=lo,
                    hi=hi,
                    orthogonality_residual=resid[j].mean(),
                    se=resid[j].std(ddof=1) / np.sqrt(NTEST),
                )
            )
            print(sd, a, *(round(v, 5) for v in list(rows[-1].values())[2:]), flush=True)
        for i, j in [(1, 0), (2, 1), (3, 2)]:
            lo, hi = np.percentile(b[i] - b[j], [2.5, 97.5])
            contrasts.append(
                dict(
                    sd=sd,
                    a=FAMILIES[i],
                    b=FAMILIES[j],
                    diff=(loss[i] - loss[j]).mean(),
                    lo=lo,
                    hi=hi,
                )
            )
        save_csv(OUT / "price.csv", rows)
        save_csv(OUT / "price_diffs.csv", contrasts)
        np.savez_compressed(OUT / "posterior.npz", **raw)


if __name__ == "__main__":
    main()
