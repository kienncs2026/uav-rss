"""Select one- and two-radius routes by training RMSE using equal candidate counts."""

import csv

import numpy as np
from src.geometry.radial import budget, grid_est, polygon, tour
from src.paths import RADIAL as HERE

from experiments.radial_design.retune import TEST, TRAIN, loss, sample


def route(n, a, b):
    if a == b:
        return polygon(n, a)
    return np.vstack((polygon(n // 2, a), polygon(n // 2, b)[::-1]))


def admissible(n, a, b):
    _, t, e = budget(route(n, a, b))
    return t <= 92 and e <= 14200


def pools():
    # Set both pools without using observations or testing outcomes.
    radii = [k / 2 for k in range(10, 53)]
    single, double = [], []
    for n, seed in [(24, (8.0, 16.0)), (28, (5.0, 10.0))]:
        one = [(n, a, a) for a in radii if admissible(n, a, a)]
        single.extend(one)
        candidates = [(a, b) for a in radii for b in radii if a < b and admissible(n, a, b)]
        selected = [seed]
        assert seed in candidates
        # Maximum of the minimum Euclidean distances. First pair breaks ties.
        while len(selected) < len(one):

            def closest(ab):
                a, b = ab
                return min((a - x) ** 2 + (b - y) ** 2 for x, y in selected)

            new = max(candidates, key=closest)
            assert new not in selected
            selected.append(new)
        double.extend((n, a, b) for a, b in selected)
    assert len(single) == len(double) == 53
    return {"one": single, "two": double}


def write(name, rows):
    with (HERE / name).open("w", newline="", encoding="utf8") as fp:
        writer = csv.DictWriter(fp, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    choices = pools()
    results, records, raw, refinement = [], [], {}, []
    for sd in [1, 2, 4, 8]:
        rng = np.random.default_rng(50000 + sd)
        u = sd * rng.standard_normal((TRAIN, 2))
        z = rng.standard_normal((TRAIN, 28))
        winners = {}
        row = dict(sd=sd, train=TRAIN, test=TEST, test_seed=91000 + sd)
        for family, candidates in choices.items():
            values = []
            for n, a, b in candidates:
                q = route(n, a, b)
                distance, t, e = budget(q)
                risk = np.sqrt(np.mean(loss(q, u, sd, sample(q, u, z[:, :n]))))
                values.append(risk)
                records.append(
                    dict(
                        sd=sd,
                        family=family,
                        n=n,
                        inner=a,
                        outer=b,
                        time=t,
                        joules=e,
                        distance=distance,
                        train_rmse=risk,
                    )
                )
            i = int(np.argmin(values))
            n, a, b = candidates[i]
            q = winners[family] = route(n, a, b)
            _, t, e = budget(q)
            row.update(
                {
                    family + "_" + k: v
                    for k, v in dict(
                        n=n, inner=a, outer=b, time=t, joules=e, train_rmse=values[i]
                    ).items()
                }
            )
        winners["fixed"] = tour()
        union, inv = np.unique(np.vstack(list(winners.values())), axis=0, return_inverse=True)
        rng = np.random.default_rng(row["test_seed"])
        truth = sd * rng.standard_normal((TEST, 2))
        y = sample(union, truth, rng.standard_normal((TEST, len(union))))[:, inv.ravel()]
        boot = rng.integers(0, TEST, size=(3000, TEST), dtype=np.int32)
        index = 0
        for family, q in winners.items():
            obs = y[:, index : index + len(q)]
            index += len(q)
            err = loss(q, truth, sd, obs)
            fine = grid_est(q, sd, obs[:128], 151, 5.0)
            ref_rmse = np.sqrt(np.mean(np.sum((fine - truth[:128]) ** 2, axis=1)))
            refinement.append(
                dict(
                    sd=sd,
                    design=family,
                    cases=128,
                    rmse_change=ref_rmse - np.sqrt(err[:128].mean()),
                )
            )
            raw[f"s{sd}_{family}"] = err
            value = row[family + "_rmse"] = np.sqrt(err.mean())
            b = np.sqrt(err[boot].mean(axis=1))
            if family == "one":
                ref = b
            else:
                row[family + "_delta"] = value - row["one_rmse"]
                row[family + "_lo"], row[family + "_hi"] = np.percentile(b - ref, [2.5, 97.5])
        print(
            sd,
            row["one_n"],
            row["one_inner"],
            row["two_n"],
            row["two_inner"],
            row["two_outer"],
            [
                round(float(row[k]), 4)
                for k in (
                    "one_rmse",
                    "two_rmse",
                    "fixed_rmse",
                    "two_lo",
                    "two_hi",
                    "fixed_lo",
                    "fixed_hi",
                )
            ],
            flush=True,
        )
        results.append(row)
    write("candidate_scores.csv", records)
    write("matched.csv", results)
    write("refinement.csv", refinement)
    np.savez_compressed(HERE / "paired_errors.npz", **raw)


if __name__ == "__main__":
    main()
