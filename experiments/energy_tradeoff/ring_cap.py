"""20 packets. A fixed pair against equal expenditure and a circle chosen under the ceiling.
Only a one-dimensional radius grid is searched. All new test trials are independent of the earlier decagon comparison.
"""

import csv
import sys

import numpy as np
from scipy.spatial.distance import cdist
from scipy.special import ndtri
from scipy.stats import qmc
from src.bayesian.path_loss import HI, LO
from src.channel.model import ring as make_ring
from src.channel.model import save_csv
from src.paths import ENERGY as OUT

from experiments.bayesian import bayes as b
from experiments.bayesian.bayes import SD
from experiments.energy_tradeoff.decagons import direct, geometry

NVAL = 1024
NTEST = 4096
NBOOT = 12000
COLUMNS = ("pair", "exact", "cap")


def sample(seed, sd, n, dimension, validation):
    if validation:
        v = qmc.Sobol(3 + dimension, scramble=True, seed=seed).random_base2(int(np.log2(n)))
        return ndtri(v[:, :2]) * sd, LO + (HI - LO) * v[:, 2], ndtri(v[:, 3:])
    rng = np.random.default_rng(seed)
    return rng.normal(0, sd, (n, 2)), rng.uniform(LO, HI, n), rng.normal(size=(n, dimension))


def design(sd):
    _, _, last, L = geometry()
    val = sample(1301000 + sd, sd, NVAL, 20, True)
    scores = []
    for radius in [*np.arange(1.0, 21.0), last]:
        q = make_ring(20, radius)
        distance = b.length(q)
        assert distance <= L + 1e-9 and np.isclose(distance, (2 + 38 * np.sin(np.pi / 20)) * radius)
        rm = b.score(q, val, sd, 41)
        scores.append(
            dict(
                sd=sd,
                radius=radius,
                seconds=50 + distance / 6,
                joules=8250 + 145 * distance / 6,
                validation=rm,
                seed=1301000 + sd,
                n=NVAL,
            )
        )
    return scores


def test(sd, selected):
    pair, exact, match, L = geometry()
    cap = make_ring(20, selected["radius"])
    routes = np.array([pair, exact, cap])
    union, inv = np.unique(routes.reshape(-1, 2), axis=0, return_inverse=True)
    u, alpha, z = sample(1302000 + sd, sd, NTEST, len(union), False)
    K = 9 * np.exp(-cdist(union, union) / 4) + 4 * np.eye(len(union))
    power = (
        -40
        - 5 * alpha[:, None] * np.log10(64 + cdist(u, union, "sqeuclidean"))
        + z @ np.linalg.cholesky(K).T
    )
    obs = power[:, inv.reshape(-1)].reshape(NTEST, 3, 20)
    esti = []
    gr = []
    quad = []
    for i, q in enumerate(routes):
        y = obs[:, i]
        pred = b.estimate(q, y, sd, 41, 4.0)
        ix = np.array([0, 1, 511, 1023, 2047, 4095])
        quad.append(float(np.max(abs(direct(q, y[ix], sd) - pred[ix]))))
        refined = b.estimate(q, y[:96], sd, 101, 5.0)
        rm = lambda x: np.sqrt(((x - u[:96]) ** 2).sum(1).mean())
        gr.append(abs(rm(pred[:96]) - rm(refined)))
        esti.append(pred)
    esti = np.stack(esti)
    assert max(quad) < 1.0e-6 and max(gr) < 0.005
    err = np.sum((esti - u[None, :, :]) ** 2, axis=2)
    assert err.shape == (3, NTEST) and np.isfinite(err).all()
    return dict(
        routes=routes,
        truth=u,
        alpha=alpha,
        power=obs,
        posterior=esti,
        errors=err,
        grid=gr,
        quad=quad,
    )


def describe(sd, values):
    se = values["errors"]
    roots = np.sqrt(se.mean(axis=1))
    rng = np.random.default_rng(1303000 + sd)
    draws = []
    for _ in range(NBOOT // 200):
        rank = rng.integers(0, NTEST, (200, NTEST))
        a = np.sqrt(se[:, rank].mean(axis=2))
        draws.append(a[:1] - a[1:])
    q = np.quantile(np.hstack(draws), [0.05 / 12, 1 - 0.05 / 12], axis=1)
    rows = []
    for j, method in enumerate(COLUMNS[1:], 1):
        route = values["routes"][j]
        length = b.length(route)
        rows.append(
            dict(
                sd=sd,
                method=method,
                n=NTEST,
                radius=np.linalg.norm(route[0]),
                joules=8250 + 145 * length / 6,
                seconds=50 + length / 6,
                pair=roots[0],
                circle=roots[j],
                delta=roots[0] - roots[j],
                lo=q[0, j - 1],
                hi=q[1, j - 1],
                test_seed=1302000 + sd,
                bootstrap_seed=1303000 + sd,
                nboot=NBOOT,
                grid=max(values["grid"]),
                quad=max(values["quad"]),
            )
        )
    return rows


def check_csv(name, rows, write):
    dest = OUT / name
    if write:
        save_csv(dest, rows)
    with dest.open(encoding="utf8") as f:
        archive = list(csv.DictReader(f))
    assert len(archive) == len(rows)
    for a, b0 in zip(archive, rows):
        assert a.keys() == b0.keys()
        for k in a:
            if k == "method":
                assert a[k] == b0[k]
            else:
                np.testing.assert_allclose(float(a[k]), b0[k], atol=1e-7, rtol=1e-8)


def main(write=False):
    if not __debug__:
        raise RuntimeError("Enable assertions")
    searches = []
    picks = {}
    contrasts = []
    # Freeze the three radii before simulating any test response.
    for sd in SD:
        values = design(sd)
        searches.extend(values)
        picks[sd] = min(values, key=lambda z: z["validation"])
        print("selected", picks[sd], flush=True)
    check_csv("cap20_validation.csv", searches, write)
    for sd in SD:
        path = OUT / f"cap20_{sd}.npz"
        a = test(sd, picks[sd])
        if write:
            np.savez_compressed(path, **a)
        with np.load(path, allow_pickle=False) as archive:
            assert set(archive.files) == set(a)
            for k, v in a.items():
                np.testing.assert_allclose(archive[k], v, rtol=1.0e-8, atol=1e-7)
        for row in describe(sd, a):
            contrasts.append(row)
            print(
                row["sd"],
                row["method"],
                *(
                    f"{k}={row[k]:.9g}"
                    for k in [
                        "radius",
                        "joules",
                        "pair",
                        "circle",
                        "delta",
                        "lo",
                        "hi",
                        "grid",
                        "quad",
                    ]
                ),
                flush=True,
            )
    check_csv("cap20_summary.csv", contrasts, write)


if __name__ == "__main__":
    main("--write" in sys.argv)
