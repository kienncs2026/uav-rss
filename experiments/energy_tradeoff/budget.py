"""Choose any lower expenditure by validation alone. Paired simultaneous intervals (42 contrasts)."""

import json

import numpy as np
from src.channel.model import save_csv
from src.paths import ENERGY as OUT

from experiments.bayesian.bayes import FAMILIES, SD
from experiments.energy_tradeoff.energy import ENERGIES, T


def compute():
    rows = []
    blocks = []
    for sd in SD:
        rng = np.random.default_rng(245700 + sd)
        counts = rng.multinomial(T, np.full(T, 1 / T), size=5000)
        v = np.array([z["val"] for z in json.loads((OUT / f"picks{sd}.json").read_text())]).reshape(
            -1, 4
        )
        e = np.load(OUT / f"energy{sd}.npz")["errors"]
        rmse = np.sqrt(e.mean(-1))
        boots = np.sqrt((e @ counts.T) / T)
        for idx, E in enumerate(ENERGIES):
            for policy, j in [("Exact", np.full(4, idx)), ("Cap", np.argmin(v[: idx + 1], axis=0))]:
                z = dict(sd=sd, policy=policy, limit=E)
                for k, name in enumerate(FAMILIES):
                    z[name + "_J"] = ENERGIES[j[k]]
                    z[name] = rmse[j[k], k]
                z["diff"] = z["two"] - z["one"]
                blocks.append(boots[j[2], 2] - boots[j[1], 1])
                rows.append(z)
    arr = np.asarray(blocks)
    theta = np.array([z["diff"] for z in rows])
    se = arr.std(axis=1, ddof=1)
    crit = np.quantile(np.max(np.abs((arr - theta[:, None]) / se[:, None]), axis=0), 0.95)
    for z, s in zip(rows, se):
        z.update(se=s, critical=crit, lo=z["diff"] - crit * s, hi=z["diff"] + crit * s)
        print(
            z["sd"],
            z["policy"],
            z["limit"],
            z["one_J"],
            z["two_J"],
            *(round(z[k], 4) for k in ["one", "two", "diff", "lo", "hi"]),
        )
    print("critical", crit)
    save_csv(OUT / "budget.csv", rows)


if __name__ == "__main__":
    compute()
