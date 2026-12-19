"""Numerical checks for claims in running text, independently of the TeX row checks."""

import csv
import json
from fractions import Fraction as Q
from pathlib import Path

import numpy as np
from analysis.accel_energy import mission
from src.channel.model import save_csv
from src.paths import PAPER, PROOFS, RESULTS


def records(name):
    with (RESULTS / name).open(encoding="utf8", newline="") as f:
        return list(csv.DictReader(f))


def data(name):
    return records("data/" + name + ".csv")


def check(destination=None):
    checks = []

    def verify(where, measure, observed, expected, test):
        if not test:
            raise AssertionError((where, measure, observed, expected))
        checks.append(
            dict(section=where, quantity=measure, rerun=observed, criterion=expected, status="PASS")
        )

    def rounded(where, label, x, value):
        places = len(value.split(".", 1)[1]) if "." in value else 0
        verify(where, label, float(x), value, f"{float(x):.{places}f}" == value)

    def under(where, label, x, cap):
        verify(where, label, float(x), f"< {cap}", float(x) < cap)

    def above(where, label, x, floor):
        verify(where, label, float(x), f"> {floor}", float(x) > floor)

    def greatest(rows, key):
        return max(abs(float(z[key])) for z in rows)

    cert = json.loads((PROOFS / "certificate.json").read_text())
    for key, percent in [("finite_budget", 13.4), ("decagons", 5.79), ("unlimited_single", 8.4)]:
        item = cert[key]
        item = item.get("proof", item)
        gain = 100 * (
            1 - Q(item["linear_estimator_upper"]["high"]) / Q(item["single_lower_rational"])
        )
        above("IV-C", key + " gain (%)", gain, percent)
    for rho, bound in [("0", 0.13007), ("1/2", 0.06681)]:
        gaps = [Q(r["guaranteed_fraction"]) for r in data("prop5_cells") if r["rho"] == rho]
        assert len(gaps) == 80 and min(gaps) == gaps[0]
        above("S-I", f"Prop.5 gain at rho={rho}", min(gaps), bound)
    for k, percent, fit in [
        ("exponential kappa=1/2", "0.1214", "2.6e-07"),
        ("AERIQ at H=8 m", "0.0864", "1.8e-07"),
    ]:
        vals = [float(r["rel_err"]) for r in data("biexp_split") if r["case"] == k]
        rounded("S-VII", k + " fit error (%)", vals[0] * 100, percent)
        verify("S-VII", k + " small h error", vals[-1], fit, f"{vals[-1]:.1e}" == fit)
    above(
        "IV-C",
        "minimum mixture gain",
        min(float(r["verified_reduction"]) for r in data("biexp_cells")),
        0.01,
    )
    for r in data("table1_summary"):
        above(
            "IV-C", r["row"] + " minimum gain", r["smallest_verified_reduction"], float(r["target"])
        )
    for k in ("Exponential", "Gaussian"):
        peak = greatest([r for r in data("fig2_kkt") if r["kernel"] == k], "F_over_eta")
        verify(
            "IV-A",
            k + " sampled KKT maximum",
            peak,
            "above 1" if k == "Exponential" else "at most 1",
            (peak > 1) == (k == "Exponential"),
        )
    levels = data("tableS6_calibration_sets")
    assert len(levels) == 5
    above("IV-C", "minimum kappa", min(float(r["kappa_low"]) for r in levels), 0.2989)
    under("IV-C", "maximum kappa", greatest(levels, "kappa_high"), 6.1015)
    rounded("IV-C", "upper vertical separation (m)", greatest(levels, "H_high_m"), "46.6")
    rounded("S-VII", "AFAR 3 fitted rho", levels[-1]["rho"], "0.16978")
    flights = data("tableS7_runs_median_altitude")
    assert len(flights) == 65
    rounded(
        "IV-C",
        "outside Prop.5 at median",
        sum(not 0.4 <= float(r["kappa_median"]) <= 0.8 for r in flights),
        "56",
    )
    rounded("S-VII", "feasible at median", sum(r["feasible"] == "True" for r in flights), "0")
    rounded(
        "IV-E",
        "24-site settling limit (s)",
        1.5 + (14200 - cert["energy_J"]["approx"]) / (165 * 24),
        "1.5566",
    )
    # Check the energy alone at all grid points, even if time already fails.
    v = np.arange(2, 15.01, 0.25)[:, None]
    a = np.arange(5, 401)[None, :] / 10
    assert v.size * a.size == 20988
    for model in ("constant", "rotary"):
        for settling in ("added", "overlapped"):
            _, energy, _ = mission(12, v, a, model, settling)
            above(
                "IV-D",
                model + " " + settling + " 24-site minimum energy (J)",
                np.min(energy),
                14200,
            )
    loc = records("radial_design/local_contrast.csv")[0]
    rounded("V-D", "local SPEB reduction (%)", 100 * float(loc["reduction"]), "43.7")
    rounded("V-D", "single local SPEB", loc["single"], "20.23")
    rounded("V-D", "fixed dual local SPEB", loc["dual"], "11.39")
    rounded(
        "V-D", "local 28-site pilot RMSE", records("radial_design/pilot.csv")[1]["rmse"], "6.115"
    )
    for r, val in zip(records("radial_design/ambiguity.csv")[-2:], ["3.56", "0.755"], strict=True):
        rounded("V-A", r["design"] + " ambiguity bound", r["root_floor_m"], val)
    ident = records("identifiability/identification.csv")
    rounded("V-C", "root bound at 0.25 m", ident[1]["unknown_root"], "307.18")
    tail = records("identifiability/pole.csv")[-1]
    rounded("V-C", "pole coefficient", tail["theory"], "76.768")
    under("S-II", "pole error", tail["max_relative_error"], 2e-7)
    under(
        "S-II",
        "irregular grid error",
        greatest(records("identifiability/irregular.csv"), "relative_error"),
        1e-6,
    )
    under(
        "S-II",
        "unknown exponent grid difference",
        greatest(records("identifiability/slope_refine.csv"), "max_abs_rmse_change"),
        0.001,
    )
    under(
        "V-C", "absolute change across 18 cases", greatest(data("table3_all_cases"), "diff"), 0.011
    )
    under(
        "S-II",
        "Table IV grid difference",
        greatest(records("radial_design/refinement.csv"), "rmse_change"),
        0.004,
    )
    under(
        "S-II",
        "Table V grid difference",
        greatest(data("bayes_grid_check"), "grid_delta_rmse"),
        0.001,
    )
    assert all(r["gh21_same_choice"] == "True" for r in data("bayes_routes"))
    contrasts = data("fig1c_tableS1_rmse_differences")
    shift = max(
        abs(float(r["pointwise_3000_" + j]) - float(r["pointwise_10000_" + j]))
        for r in contrasts
        for j in ["low", "high"]
    )
    under("S-II", "maximum endpoint shift 3000 vs 10000", shift, 0.004)
    for i, val in [(0, "2.508"), (4, "2.490")]:
        rounded(
            "S-II",
            "critical value " + contrasts[i]["dual_circle"],
            contrasts[i]["critical_value_max_t"],
            val,
        )
    independent = data("bayes_contrasts")
    assert len(independent) == 16
    rounded("S-II", "16-contrast critical value", independent[0]["critical"], "2.861")
    rounded("S-II", "nested single at sigma 8", independent[-4]["delta_2048"], "-1.393")
    with np.load(PAPER / "bayes_trial_errors.npz", allow_pickle=False) as z:
        for s in [1, 2, 4, 8]:
            E = z[f"sigma{s}"]
            assert E.shape == (4096, 6) and np.isfinite(E).all() and (E >= 0).all()
            rms = np.sqrt(E.mean(0))
            for row, (i, j) in zip(
                [r for r in independent if int(r["sigma"]) == s],
                [(1, 0), (4, 3), (4, 1), (5, 2)],
                strict=True,
            ):
                assert abs(float(row["delta"]) - rms[i] + rms[j]) < 1e-11
            seeds = np.sqrt(E.reshape(4, 1024, 6).mean(1))
        for i, val in enumerate(["5.866", "4.523", "4.359"]):
            rounded("V-E", ["SPEB", "BCRB", "RMSE"][i] + " single sigma 8", rms[i], val)
        for i, j, lo, hi in [(1, 0, "-1.494", "-1.270"), (4, 1, "-0.049", "0.016")]:
            d = seeds[:, i] - seeds[:, j]
            rounded("S-II", f"minimum seed delta {i}-{j}", d.min(), lo)
            rounded("S-II", f"maximum seed delta {i}-{j}", d.max(), hi)
    under(
        "S-III",
        "integrated and oracle grid differences",
        max(greatest(records("bayesian/grid.csv"), k) for k in ["marginal", "oracle"]),
        0.002,
    )
    under("S-IV", "energy grid difference", greatest(records("energy/energy.csv"), "grid"), 0.0004)
    budget = data("tableS3_energy_matched_all_levels")
    assert len(budget) == 42
    rounded("S-IV", "42-contrast critical value", budget[0]["critical_value"], "3.1173")
    for slope, pattern in [("2", "000----"), ("4", "+000---"), ("8", "+++++00")]:
        for rule in ("Equal", "At most"):
            subset = [r for r in budget if r["rule"] == rule and r["sigma_m"] == slope]
            observed = "".join(
                "-"
                if float(r["simultaneous_high"]) < 0
                else "+"
                if float(r["simultaneous_low"]) > 0
                else "0"
                for r in subset
            )
            verify("S-IV", slope + " m " + rule, observed, pattern, observed == pattern)
    twenty = data("figS2_twenty_packets")
    for r, value in zip(
        twenty, ["-0.194", "-0.048", "-0.296", "-0.133", "0.056", "0.056"], strict=True
    ):
        rounded("S-IV", r["sigma_m"] + " m, 20 packets " + r["rule"], r["diff_m"], value)
    for r in data("multi_contrasts"):
        if r["method"] not in ["equal", "random"]:
            continue
        assert int(r["cells"]) == 72 and float(r["lo"]) < 0 < float(r["hi"])
        if r["method"] == "equal":
            for key, val in zip(
                ["diff", "lo", "hi"],
                ["0.039", "-0.020", "0.095"] if r["ell"] == "12" else ["0.006", "-0.043", "0.054"],
                strict=True,
            ):
                rounded("S-V", "ell " + r["ell"] + " split vs same " + key, r[key], val)
    if destination:
        save_csv(Path(destination) / "claims.csv", checks)
    print(f"Passed {len(checks)} numerical checks of reported claims.")
    return checks


if __name__ == "__main__":
    check(RESULTS)
