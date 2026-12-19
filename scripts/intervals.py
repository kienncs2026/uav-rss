"""Paired simultaneous intervals for Table S-I. Each family has four widths."""

import csv

import numpy as np
from src.paths import RADIAL


def intervals():
    """Recalculate E1 with the same RNG stream in batches of 100 paired draws."""
    with (RADIAL / "matched.csv").open(newline="") as file:
        protocol = list(csv.DictReader(file))
    rng = np.random.default_rng(20261219)
    rows = []
    with np.load(RADIAL / "paired_errors.npz", allow_pickle=False) as draws:
        for design in ("fixed", "two"):
            boots, estimates = [], []
            for s in (1, 2, 4, 8):
                one, two = draws[f"s{s}_one"], draws[f"s{s}_{design}"]
                assert len(one) == len(two) == 4096 and np.min(one) >= 0 and np.min(two) >= 0
                estimates.append(np.sqrt(two.mean()) - np.sqrt(one.mean()))
                z = []
                for _ in range(100):
                    ii = rng.integers(0, len(one), size=(100, len(one)), dtype=np.int64)
                    z.append(np.sqrt(two[ii].mean(axis=1)) - np.sqrt(one[ii].mean(axis=1)))
                boots.append(np.concatenate(z))
            samples, est = np.array(boots), np.array(estimates)
            sd = samples.std(axis=1)
            q = np.quantile(np.max(np.abs(samples - est[:, None]) / sd[:, None], axis=0), 0.95)
            for i, s in enumerate((1, 2, 4, 8)):
                pw = np.quantile(samples[i], [0.025, 0.975])
                adj = np.quantile(samples[i], [0.00625, 0.99375])
                lo, hi = est[i] - q * sd[i], est[i] + q * sd[i]
                p = protocol[i]
                assert int(p["sd"]) == s and abs(float(p[design + "_delta"]) - est[i]) < 1e-12
                rows.append(
                    dict(
                        compared_to_selected_single=design,
                        sigma_m=s,
                        delta_RMSE_m=est[i],
                        simultaneous_low=lo,
                        simultaneous_high=hi,
                        max_t_q=q,
                        pointwise_10000_low=pw[0],
                        pointwise_10000_high=pw[1],
                        figure_pointwise_3000_low=p[design + "_lo"],
                        figure_pointwise_3000_high=p[design + "_hi"],
                        bonferroni_low=adj[0],
                        bonferroni_high=adj[1],
                    )
                )
    return rows
