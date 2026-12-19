"""Recheck the flight, scheduling and error records. Paired resampling unit is the layout."""

import json
from collections import Counter

import numpy as np
from src.channel.model import Channel, save_csv
from src.optimization import scheduling

from experiments.multi_device import mission as e


def summarize():
    out = []
    for label, reps, prefix in (("edit", 6, ""),):
        records = json.loads((e.OUT / (prefix + "designs.json")).read_text())
        assert len(records) == reps * 12 * 2 * 5
        data = np.load(e.OUT / (prefix + "errors.npz"))
        assert len(data.files) == reps * 12 * 2
        layouts = {}
        for rec in records:
            k, c, r, l, a = [rec[key] for key in ["k", "layout", "rep", "ell", "method"]]
            ix = f"k{k}_{c}_{r}_{l}"
            L = layouts.setdefault(ix, {})
            assert a not in L
            L[a] = rec
            err = data[ix][e.METHODS.index(a)]
            assert err.shape == (k, e.TRIALS) and np.isfinite(err).all()
            np.testing.assert_allclose(
                [err.mean(), err.mean(1).max()], [rec["mse"], rec["worst"]], atol=1e-10
            )
            scheduling.C = Channel(dc=l)
            q, t, mu = map(np.asarray, [rec["q"], rec["m"], rec["mu"]])
            assert e.priced(q) and t.min() >= 0 and (t == np.floor(t)).all()
            assert t.sum() == 12 * k and np.all((t.sum(1) >= 3) & (t.sum(1) <= 16))
            assert abs(e.per_user(q, t, mu).max() - rec["score"]) < 1e-8
            assert len(q) == 8 + 2 * (rec["accepted"] - rec["replaced"])
            if prefix:
                assert len(q) == 8
            value = L["circle"]["score"]
            for z in rec["trace"]:
                assert (
                    value == z["before"]
                    and z["after"] <= value
                    and (z["edit"] < 0) == (z["after"] == value)
                )
                value = z["after"]
                if a == "split":
                    i, j, gap, F = e.reference(l, z["count"], 240)
                    assert (
                        z["r"] == e.R[i] and z["y"] == e.R[j] and abs(gap - z["max_excess"]) < 1e-9
                    )
            if a != "bank":
                assert value == rec["score"]
        inds = np.random.default_rng(16221 + reps).integers(reps, size=(5000, 12, reps))
        inds = (inds + np.arange(12)[None, :, None] * reps).reshape(5000, -1)
        for l in e.LEVELS:
            groups = [
                layouts[f"k{k}_{c}_{r}_{l}"]
                for k in e.LOADS
                for c in e.KINDS
                for r in (range(6, 9) if prefix else range(6))
            ]

            def metric(a, col):
                return np.array([g[a][col] for g in groups])

            boots = {a: np.sqrt(metric(a, "mse")[inds].mean(1)) for a in e.METHODS}

            def rmse(a):
                return np.sqrt(metric(a, "mse").mean())

            print(label, l, Counter(z["y"] for g in groups for z in g["split"]["trace"]))
            for a in e.METHODS:
                lo, hi = np.percentile(boots["split"] - boots[a], [2.5, 97.5])
                d = rmse("split") - rmse(a)
                row = dict(
                    experiment=label,
                    ell=l,
                    method=a,
                    cells=len(groups),
                    rmse=rmse(a),
                    worst=np.sqrt(metric(a, "worst").mean()),
                    diff=d,
                    lo=lo,
                    hi=hi,
                )
                for c in [
                    "score",
                    "n",
                    "accepted",
                    "replaced",
                    "tried",
                    "feasible",
                    "time",
                    "energy",
                    "run_ms",
                ]:
                    row[c] = metric(a, c).mean()
                print(
                    a,
                    *(
                        round(row[c], 4)
                        for c in [
                            "rmse",
                            "worst",
                            "diff",
                            "lo",
                            "hi",
                            "score",
                            "n",
                            "accepted",
                            "replaced",
                            "tried",
                            "feasible",
                        ]
                    ),
                )
                out.append(row)
    save_csv(e.OUT / "summary.csv", out)


if __name__ == "__main__":
    summarize()
