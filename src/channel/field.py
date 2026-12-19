"""Calibration on earlier days only. Replay uses logged packets, never synthesized RSS."""

import csv
import io
import zipfile
from collections import defaultdict

import numpy as np
from scipy.optimize import least_squares

from src.channel.model import Channel
from src.paths import DATA

ARCHIVE = DATA / "dataset.zip"

DATES = {
    "2024-04-11": "grid",
    "2025-02-19": "fit",
    "2025-02-20": "test",
    "2025-04-01": "fit",
    "2025-04-02": "test",
}


def load():
    with zipfile.ZipFile(ARCHIVE) as z:
        for name in sorted(z.namelist()):
            if not name.endswith("/data.csv"):
                continue
            test = name.split("/")[1]
            with z.open(name.replace("data.csv", "target_position.csv")) as f:
                target = np.loadtxt(f, delimiter=",", skiprows=1)
            runs = defaultdict(list)
            for row in list(csv.reader(io.TextIOWrapper(z.open(name), encoding="utf-8-sig")))[1:]:
                runs[(row[0][:10], row[-1])].append(row[1:10])
            for (date, run), rows in runs.items():
                data = np.array(rows, float)
                assert np.all(np.isfinite(data)) and np.all(data[:, 5] > 0)
                t, y, snr, lon, lat, height, alt, speed, depth = data.T
                # Local tangent-plane approximation relative to the first UAV packet
                origin = np.array([lon[0], lat[0]])
                scale = 6371000 * np.pi / 180 * np.array([np.cos(np.deg2rad(lat[0])), 1.0])
                q = (np.c_[lon, lat] - origin) * scale
                yield (date, test, run), (q, height + depth, y, (target - origin) * scale, t)


def fit(items, rng):
    # Per-run demeaning = separate nuisance intercepts. One shared slope per training date.
    def logdist(q, h, y, u, t):
        return -5 * np.log10(((q - u) ** 2).sum(1) + h * h)

    xx = [logdist(*a) for a in items]
    dx = np.concatenate([x - x.mean() for x in xx])
    dy = np.concatenate([a[2] - a[2].mean() for a in items])
    alpha = (dx @ dy) / (dx @ dx)
    if alpha <= 0:
        raise ValueError("Non-positive fitted exponent")
    edges = np.r_[0.0, 0.25, 0.5, 1.0, 2.0, np.arange(4, 22, 2), np.arange(25, 105, 5)]
    lags, vals = [], []
    for x, (q, h, y, u, t) in zip(xx, items):
        residual = y - alpha * x
        a = rng.integers(0, len(q) - 1, 60000)
        b = rng.integers(0, len(q), len(a))
        b[:30000] = np.minimum(
            len(q) - 1, a[:30000] + np.ceil(np.exp(rng.uniform(0, np.log(40), 30000))).astype(int)
        )
        ok = a != b
        lags.append(np.linalg.norm(q[a] - q[b], axis=1)[ok])
        vals.append(0.5 * ((residual[a] - residual[b]) ** 2)[ok])
    lag, val = np.concatenate(lags), np.concatenate(vals)
    bins = []
    for lo, hi in zip(edges[:-1], edges[1:]):
        ok = (lag >= lo) & (lag < hi)
        if ok.sum() >= 80:
            bins.append([lag[ok].mean(), val[ok].mean(), int(ok.sum())])
    x, y, _ = np.array(bins).T

    def loss(p):
        w2, s2, dc = p
        return w2 + s2 * (1 - np.exp(-x / dc)) - y

    res = least_squares(loss, [2.0, 9.0, 12.0], bounds=([0.01, 0.01, 0.25], [400.0, 400.0, 300.0]))
    assert res.success
    w2, s2, dc = res.x
    return Channel(alpha, np.sqrt(s2), np.sqrt(w2), dc), bins, res.active_mask
