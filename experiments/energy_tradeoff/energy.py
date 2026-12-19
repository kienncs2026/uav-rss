"""Fixed energy, common packet and time expenditure. Independent test errors on the union of selected sites."""

import json
import sys

import numpy as np
from src.bayesian.path_loss import HI, LO, C, precision
from src.channel.model import dump, mean, save_csv
from src.channel.model import ring as make_ring
from src.geometry.radial import H
from src.paths import ENERGY as OUT

from experiments.bayesian import bayes as b
from experiments.bayesian.bayes import FAMILIES, SD, N

ENERGIES = (12000, 12400, 12800, 13200, 13600, 14000, 14200)
T = 2048


def rescale(q, E):
    L = (E - 9900.0) * 6 / 145
    z = q * L / b.length(q)
    if b.admissible(z):
        assert abs((9900 + 145 * b.length(z) / 6) - E) < 1.0e-7
        return z


def designs(method, E, seed):
    rng = np.random.default_rng(seed)
    if method == "circle":
        yield rescale(b.path("circle", [1.0]), E)
        return
    if method == "two":
        for ratio in np.linspace(0.1, 0.94, 32):
            yield rescale(b.path("two", [ratio, 1.0]), E)
        return
    if method == "one":
        # Explore both sides of the retained circle. Always retain 32 feasible shapes.
        n = 0
        for r in (0.02, 0.15, 0.3, 0.45, 0.6, 0.75, 0.9, 1.15, 1.06, 0.98):
            for ang in np.arange(4) * np.pi / 3:
                q = rescale(b.path("one", [1.0, r, ang - np.pi / 12]), E)
                if q is not None:
                    yield q
                    n += 1
                    if n == 32:
                        return
        return
    # Free has the same candidate count as the noncircular searches, including
    # fixed structured seeds. Each perturbation can move every horizontal coordinate.
    seeds = [b.path("two", [r, 1.0]) for r in [0.15, 0.3, 0.45, 0.6, 0.75]] + [make_ring(24, 1.0)]
    for q in seeds:
        yield rescale(q, E)
    n = len(seeds)
    while n < 32:
        q = seeds[rng.integers(len(seeds))].copy()
        q += rng.uniform(0.025, 0.17) * rng.normal(size=(N, 2))
        x = rescale(q, E)
        if x is not None:
            yield x
            n += 1


def train(sd):
    a = b.draws(828000 + sd, sd, 256)
    c = b.draws(829000 + sd, sd, 512)
    rows = []
    picks = []
    for E in ENERGIES:
        for j, method in enumerate(FAMILIES):
            group = []
            for i, q in enumerate(designs(method, E, 840000 + E + j)):
                assert q is not None and b.admissible(q)
                z = dict(
                    sd=sd,
                    energy=E,
                    method=method,
                    id=i,
                    q=q,
                    L=b.length(q),
                    time=60 + b.length(q) / 6,
                    train=b.score(q, a, sd, 25),
                    val=None,
                )
                group.append(z)
            assert len(group) == (1 if j == 0 else 32)
            chosen = sorted(group, key=lambda r: r["train"])[:3]
            for r in chosen:
                r["val"] = b.score(r["q"], c, sd, 41)
            w = min(chosen, key=lambda r: r["val"])
            picks.append(w)
            rows += group
        print("trained", sd, E, flush=True)
    dump(OUT / f"search{sd}.json", rows)
    dump(OUT / f"picks{sd}.json", picks)


def test(sd):
    w = json.loads((OUT / f"picks{sd}.json").read_text())
    # Use one realization of the field across both routes and energy levels per truth.
    union, ix = np.unique(np.vstack([np.array(z["q"]) for z in w]), axis=0, return_inverse=True)
    gen = np.random.default_rng(930000 + sd)
    truth = gen.normal(size=(T, 2)) * sd
    alpha = gen.uniform(LO, HI, T)
    noise = gen.normal(size=(T, len(union))) @ np.linalg.cholesky(precision(union)[1]).T
    y = -40 + mean(union, truth[:, None, :], H, C) * (alpha / C.alpha)[:, None] + noise
    errs = []
    grid = []
    for z, indices in zip(w, ix.reshape(len(w), 24)):
        q = np.array(z["q"])
        pred = b.estimate(q, y[:, indices], sd, 41, 4.0)
        e = ((pred - truth) ** 2).sum(1)
        refine = b.estimate(q, y[:96, indices], sd, 101, 5.0)
        delta = np.sqrt(((refine - truth[:96]) ** 2).sum(1).mean()) - np.sqrt(e[:96].mean())
        grid.append(delta)
        errs.append(e)
        if z["method"] == "free":
            print(
                "tested",
                sd,
                z["energy"],
                [round(np.sqrt(v.mean()), 3) for v in errs[-4:]],
                flush=True,
            )
    np.savez_compressed(
        OUT / f"energy{sd}.npz", errors=np.array(errs).reshape(len(ENERGIES), 4, T), grid=grid
    )


def aggregate():
    out = []
    pairs = []
    front = []
    allboot = []
    allpts = []
    deltas = []
    for sd in SD:
        w = json.loads((OUT / f"picks{sd}.json").read_text())
        r = np.load(OUT / f"energy{sd}.npz")
        e = r["errors"]
        roots = np.sqrt(e.mean(axis=-1))
        deltas.extend(r["grid"])
        best = np.full(4, np.inf)
        # Paired across all seven energies within a width, independent across widths.
        rng = np.random.default_rng(245700 + sd)
        counts = rng.multinomial(T, np.full(T, 1 / T), size=5000)
        trial = np.sqrt((e @ counts.T) / T)
        diff = trial[:, 2] - trial[:, 1]
        allboot.extend(diff)
        allpts.extend(roots[:, 2] - roots[:, 1])
        for i, E in enumerate(ENERGIES):
            for j, method in enumerate(FAMILIES):
                a = w[4 * i + j]
                z = dict(
                    sd=sd,
                    energy=E,
                    method=method,
                    route=a["id"],
                    length=a["L"],
                    seconds=a["time"],
                    rmse=roots[i, j],
                    nondominated=int(roots[i, j] < best[j]),
                    grid=r["grid"][i * 4 + j],
                )
                out.append(z)
                if z["nondominated"]:
                    best[j] = roots[i, j]
                    front.append(z)
            lo, hi = np.percentile(diff[i], [2.5, 97.5])
            pairs.append(dict(sd=sd, energy=E, difference=roots[i, 2] - roots[i, 1], lo=lo, hi=hi))
    arr = np.asarray(allboot)
    pts = np.asarray(allpts)
    se = arr.std(1, ddof=1)
    critical = np.quantile(np.max(np.abs((arr - pts[:, None]) / se[:, None]), axis=0), 0.95)
    for p, s in zip(pairs, se):
        p.update(
            se=s,
            critical=critical,
            lower=p["difference"] - critical * s,
            upper=p["difference"] + critical * s,
        )
        print(p["sd"], p["energy"], *(round(p[k], 5) for k in ("difference", "lower", "upper")))
    print("max grid diff", max(abs(np.array(deltas))), "critical", critical, flush=True)
    save_csv(OUT / "energy.csv", out)
    save_csv(OUT / "energy_pairs.csv", pairs)
    save_csv(OUT / "pareto.csv", front)


if __name__ == "__main__":
    for sd in SD:
        if len(sys.argv) == 1 or "train" in sys.argv:
            train(sd)
        if len(sys.argv) == 1 or "test" in sys.argv:
            test(sd)
    if len(sys.argv) == 1 or "summary" in sys.argv:
        aggregate()
