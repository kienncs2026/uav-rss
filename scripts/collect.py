"""Build the data tables from the outputs of this run exclusively."""

import csv
import json
import shutil
from fractions import Fraction as Q
from pathlib import Path

from analysis.kappa_cells import BOXES
from src.paths import DATA
from src.paths import PAPER as OUT
from src.paths import PROOFS as EXT
from src.paths import RESULTS as RES

from scripts.intervals import intervals


def read(p):
    with open(p, newline="") as f:
        return list(csv.DictReader(f))


def copy(src, dst):
    if Path(src).resolve() != Path(dst).resolve():
        shutil.copy(src, dst)


def write(name, rows, fields=None):
    fields = fields or list(rows[0].keys())
    with open(OUT / name, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)
    print(f"{name}: {len(rows)} rows")


FAMILY = {
    "circle": "Single circle",
    "one": "Perturbed circle",
    "two": "Dual circle",
    "free": "Unconstrained",
}

# Fig. 1(a): dual-circle waypoints in flight order, launch point at the origin
route = [r for r in read(RES / "radial_design/routes.csv") if r["design"] == "double24"]
rows = [dict(order=0, circle="launch", x_m=0.0, y_m=0.0)]
rows += [
    dict(
        order=int(r["order"]),
        circle="inner" if int(r["order"]) <= 12 else "outer",
        x_m=float(r["x"]),
        y_m=float(r["y"]),
    )
    for r in route
]
rows.append(dict(order=len(route) + 1, circle="launch", x_m=0.0, y_m=0.0))
write("fig1a_dual_circle_waypoints.csv", rows)

# Fig. 1(b): normalized SPEB versus kappa
rows = [
    dict(
        kappa=float(r["ell_over_h"]),
        relaxed_single_radius_over_H=float(r["relaxed_radius"]),
        single_circle_lower_bound=float(r["single_lower_numerical"]),
        dual_circle_24=float(r["double24"]),
        reduction_percent=float(r["reduction_percent"]),
    )
    for r in read(RES / "radial_design/sensitivity.csv")
]
write("fig1b_speb_vs_kappa.csv", rows)

# Table IV and Fig. 1(c): selected trajectories and RMSE differences
matched = read(RES / "radial_design/matched.csv")
write(
    "table4_known_exponent.csv",
    [
        dict(
            sigma_m=int(r["sd"]),
            single_N=int(r["one_n"]),
            single_r_m=float(r["one_inner"]),
            single_rmse_m=float(r["one_rmse"]),
            single_energy_J=float(r["one_joules"]),
            dual_N=int(r["two_n"]),
            dual_r1_m=float(r["two_inner"]),
            dual_r2_m=float(r["two_outer"]),
            dual_rmse_m=float(r["two_rmse"]),
            dual_energy_J=float(r["two_joules"]),
            fixed_dual_rmse_m=float(r["fixed_rmse"]),
            train_draws=int(r["train"]),
            test_draws=int(r["test"]),
            test_seed=int(r["test_seed"]),
        )
        for r in matched
    ],
)
sim = intervals()
rows = []
for r in sim:
    rows.append(
        dict(
            dual_circle="fixed (8, 16) m"
            if r["compared_to_selected_single"] == "fixed"
            else "selected",
            sigma_m=int(r["sigma_m"]),
            delta_rmse_m=float(r["delta_RMSE_m"]),
            pointwise_3000_low=float(r["figure_pointwise_3000_low"]),
            pointwise_3000_high=float(r["figure_pointwise_3000_high"]),
            pointwise_10000_low=float(r["pointwise_10000_low"]),
            pointwise_10000_high=float(r["pointwise_10000_high"]),
            simultaneous_low=float(r["simultaneous_low"]),
            simultaneous_high=float(r["simultaneous_high"]),
            critical_value_max_t=float(r["max_t_q"]),
        )
    )
write("fig1c_tableS1_rmse_differences.csv", rows)

# Table III: unknown path loss exponent
ident = {
    r["design"]: r
    for r in read(RES / "identifiability/identification.csv")
    if float(r["offset"]) == 0.0
}
slope = {
    r["design"]: r
    for r in read(RES / "identifiability/slope.csv")
    if float(r["sd"]) == 8.0 and float(r["true_alpha"]) == 1.8
}
names = {"ring": "Single circle", "off": "Perturbed circle", "pair": "Dual circle"}
write(
    "table3_unknown_exponent.csv",
    [
        dict(
            design=names[d],
            rank=int(ident[d]["max_rank"]),
            root_speb_known_m=float(ident[d]["known_root"]),
            root_speb_joint_m=(float(ident[d]["unknown_root"]) if ident[d]["unknown_root"] else ""),
            alpha_root_bound=(
                float(ident[d]["alpha_sd_bound"]) if ident[d]["alpha_sd_bound"] else ""
            ),
            rmse_fixed_2p2_m=float(slope[d]["fixed"]),
            rmse_integrated_m=float(slope[d]["marginal"]),
        )
        for d in ("ring", "off", "pair")
    ],
)
write("table3_all_cases.csv", read(RES / "identifiability/slope.csv"))

# Supplement Fig. S1 and Table S-II
win = json.loads((RES / "bayesian/winners.json").read_text())
rows = []
for w in win:
    if w["sd"] == 8 and w["family"] in ("one", "two"):
        for k, (x, y) in enumerate(w["q"], 1):
            rows.append(dict(family=FAMILY[w["family"]], order=k, x_m=x, y_m=y))
write("figS1ab_designs_sigma8.csv", rows)
comp = read(RES / "bayesian/comparisons.csv")
write(
    "figS1c_dual_minus_perturbed.csv",
    [
        dict(
            sigma_m=int(r["sd"]),
            diff_m=float(r["diff"]),
            bonferroni_low=float(r["lo_family"]),
            bonferroni_high=float(r["hi_family"]),
            pointwise_low=float(r["lo"]),
            pointwise_high=float(r["hi"]),
        )
        for r in comp
        if r["a"] == "two" and r["b"] == "one" and r["metric"] == "integrated"
    ],
)
write("figS1_all_comparisons.csv", comp)
price = {(r["sd"], r["family"]): r for r in read(RES / "bayesian/price.csv")}
write(
    "tableS2_unknown_exponent_designs.csv",
    [
        dict(
            sigma_m=int(r["sd"]),
            design=FAMILY[r["family"]],
            energy_J=float(r["joules"]),
            length_m=float(r["length"]),
            rmse_integrated_m=float(r["rmse"]),
            rmse_oracle_m=float(r["oracle"]),
            excess_bayes_risk_m2=float(price[r["sd"], r["family"]]["price"]),
            excess_low=float(price[r["sd"], r["family"]]["lo"]),
            excess_high=float(price[r["sd"], r["family"]]["hi"]),
        )
        for r in read(RES / "bayesian/accuracy.csv")
    ],
)

# Supplement Fig. S2 and Table S-III
write(
    "figS2_rmse_vs_energy.csv",
    [
        dict(
            sigma_m=int(r["sd"]),
            energy_J=float(r["energy"]),
            family=FAMILY[r["method"]],
            route=int(r["route"]),
            length_m=float(r["length"]),
            time_s=float(r["seconds"]),
            rmse_m=float(r["rmse"]),
            nondominated=int(r["nondominated"]),
        )
        for r in read(RES / "energy/energy.csv")
    ],
)
write(
    "figS2_twenty_packets.csv",
    [
        dict(
            sigma_m=int(r["sd"]),
            rule="Equal" if r["method"] == "exact" else "At most",
            polygon_radius_m=float(r["radius"]),
            polygon_energy_J=float(r["joules"]),
            dual_rmse_m=float(r["pair"]),
            polygon_rmse_m=float(r["circle"]),
            diff_m=float(r["delta"]),
            bonferroni_low=float(r["lo"]),
            bonferroni_high=float(r["hi"]),
        )
        for r in read(RES / "energy/cap20_summary.csv")
    ],
)
write(
    "tableS3_energy_matched_all_levels.csv",
    [
        dict(
            sigma_m=int(r["sd"]),
            rule="Equal" if r["policy"] == "Exact" else "At most",
            limit_J=int(r["limit"]),
            perturbed_energy_J=float(r["one_J"]),
            dual_energy_J=float(r["two_J"]),
            perturbed_rmse_m=float(r["one"]),
            dual_rmse_m=float(r["two"]),
            diff_m=float(r["diff"]),
            simultaneous_low=float(r["lo"]),
            simultaneous_high=float(r["hi"]),
            critical_value=float(r["critical"]),
        )
        for r in read(RES / "energy/budget.csv")
    ],
)

# Supplement Tables S-IV and S-V (corrected acceleration model)
for src, dst in (
    ("accel_missions.csv", "tableS4_accel_missions.csv"),
    ("accel_thresholds.csv", "tableS5_accel_thresholds.csv"),
):
    copy(EXT / src, OUT / dst)


# Retain exact fractional endpoints and weights. The independent rational
# replay uses its own tangent proposals and reports a separate set of floors.
summary = []
for tag, box in BOXES.items():
    cells = read(EXT / f"kappa_cells_{tag}.csv")
    for row in cells:
        assert row["right"] != "FAILED" and row["row"] == tag
        row["verified_reduction"] = row.pop("certified_gain")
    assert Q(cells[0]["left"]) == Q(str(box["k0"])) and Q(cells[-1]["right"]) == Q(str(box["k1"]))
    write(f"table1_cells_{tag}.csv", cells)
    summary.append(
        dict(
            row=tag,
            kappa_low=f"{box['k0']:g}",
            kappa_high=f"{box['k1']:g}",
            rho_max=str(box["rho"]),
            r1_over_H=str(box["x"][0]),
            r2_over_H=str(box["x"][1]),
            cells=len(cells),
            target=box["target"] / 1000,
            smallest_verified_reduction=min(float(z["verified_reduction"]) for z in cells),
        )
    )
write("table1_summary.csv", summary)
cells = read(EXT / "biexp_cells.csv")
for row in cells:
    row["verified_reduction"] = row.pop("certified_gain")
write("biexp_cells.csv", cells)
copy(EXT / "biexp_split.csv", OUT / "biexp_split.csv")
copy(DATA / "prop5_cells.csv", OUT / "prop5_cells.csv")
write(
    "multi_contrasts.csv",
    [
        {k: r[k] for k in ("ell", "method", "cells", "rmse", "diff", "lo", "hi")}
        for r in read(RES / "multi_device/summary.csv")
        if r["experiment"] == "edit"
    ],
)
