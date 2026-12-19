"""Replay the supplied rational witnesses without using reported gain values as proof.
The core uses standard-library arithmetic. The full replay uses NumPy to propose tangent sites.
The final inequalities use Fractions and interval arithmetic, not floats.
"""

import argparse
import csv
import json
import math
from concurrent.futures import ProcessPoolExecutor
from fractions import Fraction as Q
from functools import lru_cache

from src.paths import PAPER as DATA

from analysis.exact import case, decagons, matrix, tangent
from analysis.exact_ext import tangent_mix, upper_dual


def rows(name):
    with (DATA / name).open(newline="") as f:
        return list(csv.DictReader(f))


def report(name, **kw):
    print(json.dumps({"check": name, **kw}), flush=True)


def core():
    p = case(Q(4, 9), Q(1, 63), Q(69, 50), Q(134, 1000))
    assert Q(p["single_lower_rational"]) > Q("0.5210357")
    assert Q(p["linear_estimator_upper"]["high"]) < Q("0.4511808")
    d = decagons()
    f = case(Q(1, 4), Q(0), Q(14949, 10000), Q(84, 1000))
    report(
        "P4",
        single_lower=p["single_lower"],
        dual_upper=float(Q(p["linear_estimator_upper"]["high"])),
        gain_percent=p["min_percent_advantage"],
        decagon_upper=float(Q(d["proof"]["linear_estimator_upper"]["high"])),
        free_averaging_gain_percent=f["min_percent_advantage"],
    )
    cs = rows("prop5_cells.csv")
    assert len(cs) == 160
    minima = {Q(0): Q(1), Q(1, 2): Q(1)}
    a, b = Q(9, 8), Q(35, 32)
    for i, r in enumerate(cs):
        l, h, rho, x = map(Q, (r["left"], r["right"], r["rho"], r["x"]))
        assert l == Q(80 + i // 2, 200) and h == l + Q(1, 200) and rho == Q(i % 2, 2)
        L, _ = tangent(x, rho / 28, l)
        # Combine the noise terms before rounding to reproduce the archived
        # outward enclosures exactly. Accumulating them separately is looser.
        field = a * a * matrix(1, 1, l) + 2 * a * b * matrix(1, 2, l) + b * b * matrix(2, 2, l)
        U = field + (a * a + b * b) * rho / 12
        assert L > 0
        gap = 1 - (h / l) ** 3 * U.h / L
        assert (L, U.h, gap) == tuple(
            Q(r[k]) for k in ("lower_at_left", "upper_at_left", "guaranteed_fraction")
        ), i
        assert gap > Q("0.0668")
        minima[rho] = min(minima[rho], gap)
    assert minima[Q(0)] > Q("0.13")
    report(
        "P5",
        endpoint_checks=len(cs),
        min_gain_at_zero=float(minima[Q(0)]),
        min_gain_at_half=float(minima[Q(1, 2)]),
    )
    # exact four-contact and intermediate-value counterexample after Theorem 4
    for x in (Q(0), Q(11, 16)):
        w = Q(33, 16) - x / 2
        wp = Q(9, 4) - x
        assert wp == Q(64, 121) * w * w
    W = lambda x, u: 1 + (x - u) ** 2
    dif = lambda x: W(x, Q(1, 2)) - Q(64, 121) * W(x, Q(1, 4)) ** 2
    assert dif(Q(0)) == Q(79, 121) and dif(Q(1)) == -Q(5, 121)
    report("Theorem 4 counterexample", endpoints=["79/121", "-5/121"])


def audit():
    ranges = rows("table1_summary.csv")
    for r in ranges:
        cells = rows("table1_cells_" + r["row"] + ".csv")
        assert len(cells) == int(r["cells"])
        assert Q(cells[0]["left"]) == Q(r["kappa_low"]) and Q(cells[-1]["right"]) == Q(
            r["kappa_high"]
        )
        assert all(Q(a["right"]) == Q(b["left"]) for a, b in zip(cells, cells[1:]))
        assert all(
            Q(c["right"]) > Q(c["left"]) and Q(c["right"]) <= Q(c["left"]) * (1 + Q(c["eps"]))
            for c in cells
        )
        assert all(
            Q(c["rho_max"]) == Q(r["rho_max"])
            and Q(c["x1"]) == Q(r["r1_over_H"])
            and Q(c["x2"]) == Q(r["r2_over_H"])
            for c in cells
        )
        v = min(float(c["verified_reduction"]) for c in cells)
        assert v > float(r["target"]) and math.isclose(
            v, float(r["smallest_verified_reduction"]), rel_tol=1e-12
        )
        report("Table I CSV continuity", row=r["row"], cells=len(cells), reported_min=v)
    # coverage of the ENTIRE fitted kappa interval at the fitted rho, not the rectangular hull
    for r in rows("tableS6_calibration_sets.csv"):
        a, b = Q(r["kappa_low"]), Q(r["kappa_high"])
        rho = Q(r["rho"])
        cover = sorted(
            (Q(s["kappa_low"]), Q(s["kappa_high"])) for s in ranges if Q(s["rho_max"]) >= rho
        )
        z = a
        for l, h in cover:
            if l <= z <= h:
                z = max(z, h)
        assert z >= b, r
        report(
            "calibration range coverage",
            data_set=r["data_set"],
            rho=float(rho),
            kappa=[float(a), float(b)],
        )
    r = rows("tableS7_runs_median_altitude.csv")
    assert len(r) == 65 and all(float(x["time_s"]) > 92 or float(x["energy_J"]) > 14200 for x in r)
    report("recorded altitude mission limits", runs=len(r), feasible=0)
    s = {float(r["sigma_m"]): r for r in rows("table4_known_exponent.csv")}
    for c in rows("fig1c_tableS1_rmse_differences.csv"):
        t = s[float(c["sigma_m"])]
        v = float(
            t["fixed_dual_rmse_m"] if c["dual_circle"].startswith("fixed") else t["dual_rmse_m"]
        ) - float(t["single_rmse_m"])
        assert abs(v - float(c["delta_rmse_m"])) < 1e-12
    report("Table IV to Fig.1(c)", contrasts=8)


@lru_cache(maxsize=1)
def nodes():
    import numpy as np

    x, w = np.polynomial.legendre.leggauss(112)
    angles = np.pi * (x + 1) / 2
    return 2 * np.sin(angles / 2), 0.5 * w * np.cos(angles)


def propose(weights, rates, rho):
    """Find a nearby tangent in floating point. The last digit is immaterial to validity."""
    import numpy as np

    chord, angular = nodes()
    z = np.outer(np.array(rates, float), chord)
    terms = np.outer(np.array(weights, float), angular)

    def derivative(x):
        p = x * x / (1 + x * x)
        f = terms * np.exp(-x * z)
        return -0.5 * x * (z * f).sum() - (f.sum() + float(rho) / 28) * (1 - 2 * p)

    lo, hi = 0.05, 20.0
    assert derivative(lo) < 0 < derivative(hi)
    for _ in range(38):
        x = (lo + hi) / 2
        if derivative(x) > 0:
            hi = x
        else:
            lo = x
    return Q(round((lo + hi) * 0.5 * 10**7), 10**7)


def verify_partition(tag):
    """Certify both noise endpoints, checking the entire partition without gaps."""
    mixed = tag == "biexp"
    if mixed:
        cells = rows("biexp_cells.csv")
        start, end, cap, x, y, goal = map(Q, ["50/141", "50/47", "1/2", "4/5", "9/5", "1/100"])
    else:
        cells = rows(f"table1_cells_{tag}.csv")
        params = next(r for r in rows("table1_summary.csv") if r["row"] == tag)
        start, end, cap, x, y, goal = (
            Q(params[key])
            for key in ("kappa_low", "kappa_high", "rho_max", "r1_over_H", "r2_over_H", "target")
        )
    cursor = start
    floors = []
    records = []
    for i, row in enumerate(cells, 1):
        eps = Q(row["eps"])
        left = Q(row["l" if mixed else "left"])
        right = left * (1 + eps) if mixed else Q(row["right"])
        assert left == cursor and left < right <= left * (1 + eps)
        cursor = right
        if mixed:
            assert math.isclose(
                float(row["H_high"]), float(Q(1) / Q("0.188") / left), rel_tol=1e-13
            )
            assert math.isclose(
                float(row["H_low"]), float(Q(1) / Q("0.188") / right), rel_tol=1e-13
            )
            weights, rates = [Q(3, 10), Q(7, 10)], [Q(112, 1880) / left, 1 / left]
        else:
            assert row["row"] == tag and [Q(row[k]) for k in ("rho_max", "x1", "x2")] == [cap, x, y]
            weights, rates = [Q(1)], [1 / left]
        a, b = Q(row["a1"]), Q(row["a2"])
        assert x * a / (1 + x * x) + y * b / (1 + y * y) != 0
        entry = dict(row=tag, cell=i)
        for key, rho in (("zero", Q(0)), ("cap", cap)):
            site = propose(weights, rates, rho)
            lower = tangent_mix(site, rho / 28, weights, rates)
            upper = upper_dual(x, y, a, b, rho, weights, rates)
            assert lower > 0 and upper > 0
            gain = 1 - (1 + eps) ** 3 * upper / lower
            assert gain > goal, (tag, i, key, float(gain))
            floor = int(gain * 10**12 // 1)
            floors.append(floor)
            entry[f"site_{key}"] = str(site)
            entry[f"floor_1e12_{key}"] = floor
        records.append(entry)
    assert cursor == end
    return dict(
        row=tag,
        partition="refined" if tag in ("R4", "R6") else "original",
        cells=len(cells),
        endpoint_checks=len(floors),
        guaranteed_floor=f"{min(floors) / 1e12:.12f}",
    ), records


def output_csv(target, values):
    with target.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(values[0]))
        writer.writeheader()
        writer.writerows(values)


def full(jobs):
    tags = ["R1", "R2", "R3", "R4", "R5", "R6", "biexp"]
    with ProcessPoolExecutor(max_workers=jobs) as pool:
        blocks = list(pool.map(verify_partition, tags))
    summary = [rec for rec, _ in blocks]
    assert sum(r["endpoint_checks"] for r in summary[:-1]) == 2090
    assert summary[-1]["endpoint_checks"] == 174
    for result in summary:
        report("rational replay", **result)
    output_csv(DATA / "table1_rational_replay.csv", summary)
    output_csv(DATA / "replay_sites.csv", [r for _, group in blocks for r in group])


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Assertions must be enabled.")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--full", action="store_true")
    parser.add_argument("--jobs", type=int, default=3, choices=range(1, 9))
    args = parser.parse_args()
    core()
    audit()
    if args.full:
        full(args.jobs)
    print("PASS", flush=True)
