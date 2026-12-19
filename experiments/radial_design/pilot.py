"""Recover the earlier 2,048-draw pilot at sigma=8, separate from Tables IV and V."""

import numpy as np
from src.channel.model import save_csv
from src.geometry.radial import (
    ELL,
    Qmat,
    best,
    covariance,
    grid_est,
    polygon,
    position,
    rss,
    tour,
)
from src.paths import RADIAL


def main():
    # Ordering and the union are important for reproducing the original Cholesky draws.
    routes = {"single24": best(24, ELL), "single28": best(28, ELL), "double24": tour()}
    union, idx = np.unique(np.vstack(list(routes.values())), axis=0, return_inverse=True)
    rng = np.random.default_rng(30008)
    u = rng.normal(size=(2048, 2)) * 8
    v = rng.normal(size=(2048, len(union)))
    y = -40.0 + rss(union, u) + v @ np.linalg.cholesky(covariance(union, ELL)).T
    errors = {}
    rows = []
    for (name, q), ix in zip(routes.items(), np.split(idx.ravel(), [24, 52]), strict=True):
        pred = grid_est(q, 8, y[:, ix])
        errors[name] = np.sum((pred - u) ** 2, axis=1)
        rmse = np.sqrt(errors[name].mean())
        rows.append(dict(route=name, sd=8, seed=30008, ell=ELL, trials=len(u), rmse=rmse))
        print(name, rmse)
    save_csv(RADIAL / "pilot.csv", rows)
    np.savez_compressed(RADIAL / "pilot.npz", **errors)
    q = polygon(24, 21.5)
    speb = [position(z, np.zeros(2), Qmat(z, ELL)) for z in (q, routes["double24"])]
    save_csv(
        RADIAL / "local_contrast.csv",
        [dict(single=speb[0], dual=speb[1], reduction=1 - speb[1] / speb[0])],
    )
    print("Local SPEB", speb)


if __name__ == "__main__":
    main()
