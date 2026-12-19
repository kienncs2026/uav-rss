"""Noiseless contrast ambiguity floor. The power offset is unrestricted."""

import csv

import numpy as np
from scipy.integrate import quad
from src.geometry.radial import H, polygon, rss
from src.paths import RADIAL as HERE

from experiments.radial_design.study import save


def floor(r, sd):
    # t=sqrt(B)exp(-z). Pair the two radial densities in log-radius.
    B = H**2 + r * r
    v = B / (2 * sd**2)

    def integrand(z):
        a = np.log(2 * v) - 2 * z - v * np.exp(-2 * z)
        b = np.log(2 * v) + 2 * z - v * np.exp(2 * z)
        return 4 * B * np.exp(min(a, b)) / (1.0 + np.exp(-abs(a - b))) * np.sinh(z) ** 2

    # Split the integral to resolve the very narrow peak for small sd.
    s = min(1.0, 1 / v)
    limits = sorted(set([0.0, s / 2, s, 2 * s, 4 * s, 8 * s, 15.0]))
    value = sum(
        quad(integrand, left, right, epsabs=1e-80, epsrel=1.0e-9)[0]
        for left, right in zip(limits, limits[1:])
    )
    return np.sqrt(value)


def main():
    with (HERE / "matched.csv").open() as f:
        data = list(csv.DictReader(f))
    with (HERE / "feasibility.csv").open() as f:
        rloc = float(
            next(row for row in csv.DictReader(f) if row["design"] == "single28")["rmin_m"]
        )
    rec = []
    for row in data:
        sd = int(row["sd"])
        for name, r in [("local28", rloc), ("selected", float(row["one_inner"]))]:
            B = H**2 + r * r
            u = np.array([5.0, -2.0])
            partner = u * B / (u @ u)
            q = polygon(28 if name == "local28" else int(row["one_n"]), r)
            d = rss(q, partner) - rss(q, u)
            assert np.ptp(d) < 1e-10
            sr = floor(r, sd)
            rec.append(dict(sd=sd, design=name, radius=r, fold_radius=B**0.5, root_floor_m=sr))
            print(sd, name, r, sr)
    save("ambiguity.csv", rec)


if __name__ == "__main__":
    main()
