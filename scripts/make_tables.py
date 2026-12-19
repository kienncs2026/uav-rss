"""Regenerate all five main and seven supplementary tables from this run."""

import csv
import json
from fractions import Fraction

from src.paths import PROOFS
from src.paths import RESULTS as ROOT

DATA = ROOT / "data"
OUT = ROOT / "tables"
OUT.mkdir(parents=True, exist_ok=True)


def read(name):
    with open(DATA / name, newline="") as f:
        return list(csv.DictReader(f))


def save(name, lines):
    (OUT / name).write_text("\n".join(lines) + "\n", encoding="ascii")
    print(f"{name}: {len(lines)} lines")


def row(*cells):
    return " & ".join(str(c) for c in cells) + r"\\"


def num(x, d):
    v = float(x)
    s = f"{v:.{d}f}"
    return f"${s}$" if v < 0 else s


def signed(x, d=3):
    return f"${float(x):.{d}f}$"


def interval(lo, hi, d=3):
    return f"$[{float(lo):.{d}f},{float(hi):.{d}f}]$"


# Table I: kappa rows (smallest verified reduction stated against the row target, rounded down)
lines = []
for r in read("table1_summary.csv"):
    target = float(r["target"])
    smallest = float(r["smallest_verified_reduction"])
    assert smallest > target, r
    rho = Fraction(r["rho_max"])
    rho_s = {
        Fraction(1, 2): "0.5",
        Fraction(1, 5): "0.2",
        Fraction(17, 100): "0.17",
        Fraction(1, 40): "0.025",
    }[rho]
    lines.append(
        row(
            f"{float(r['kappa_low']):.2f}--{float(r['kappa_high']):.2f}",
            rho_s,
            f"({float(Fraction(r['r1_over_H'])):.2f}, {float(Fraction(r['r2_over_H'])):.2f})",
            r["cells"],
            rf"$>{100 * target:.1f}\%$",
        )
    )
save("table1_rows.tex", lines)

# Table III: unknown path loss exponent
lines = []
for r in read("table3_unknown_exponent.csv"):
    joint = f"{float(r['root_speb_joint_m']):.3f}" if r["root_speb_joint_m"] else "---"
    lines.append(
        row(
            r["design"],
            r["rank"],
            f"{float(r['root_speb_known_m']):.3f}",
            joint,
            f"{float(r['rmse_fixed_2p2_m']):.3f}",
            f"{float(r['rmse_integrated_m']):.3f}",
        )
    )
save("table3_rows.tex", lines)

# Table IV: known path loss exponent
lines = []
for r in read("table4_known_exponent.csv"):
    r1, r2 = float(r["dual_r1_m"]), float(r["dual_r2_m"])
    pair = "$(%s,%s)$" % (f"{r1:g}", f"{r2:g}")
    lines.append(
        row(
            r["sigma_m"] + " ",
            r["single_N"],
            f"{float(r['single_r_m']):.1f}",
            f"{float(r['single_rmse_m']):.3f}",
            r["dual_N"],
            pair,
            f"{float(r['dual_rmse_m']):.3f}",
            f"{float(r['fixed_dual_rmse_m']):.3f}",
        )
    )
save("table4_rows.tex", lines)

# Supplement Table S-I: RMSE differences with pointwise and simultaneous intervals
lines = []
for fam, label in (("fixed (8, 16) m", "Fixed dual circle"), ("selected", "Selected dual circle")):
    for r in read("fig1c_tableS1_rmse_differences.csv"):
        if r["dual_circle"] != fam:
            continue
        lines.append(
            row(
                r["sigma_m"],
                label,
                signed(r["delta_rmse_m"]),
                interval(r["pointwise_10000_low"], r["pointwise_10000_high"]),
                interval(r["simultaneous_low"], r["simultaneous_high"]),
            )
        )
save("tableS1_rows.tex", lines)

# Supplement Table S-II: designs with an unknown exponent
lines = []
for r in read("tableS2_unknown_exponent_designs.csv"):
    lines.append(
        row(
            r["sigma_m"],
            r["design"],
            f"{float(r['energy_J']) / 1000:.2f}",
            f"{float(r['rmse_integrated_m']):.3f}",
            f"{float(r['rmse_oracle_m']):.3f}",
            f"{float(r['excess_bayes_risk_m2']):.3f}",
        )
    )
save("tableS2_rows.tex", lines)

# Supplement Table S-III: energy-matched contrasts at the 14.2-kJ limit
lines = []
for r in read("tableS3_energy_matched_all_levels.csv"):
    if int(r["limit_J"]) != 14200:
        continue
    lines.append(
        row(
            r["sigma_m"],
            r["rule"],
            f"{float(r['perturbed_energy_J']) / 1000:.1f}",
            f"{float(r['dual_energy_J']) / 1000:.1f}",
            signed(r["diff_m"]),
            interval(r["simultaneous_low"], r["simultaneous_high"]),
        )
    )
save("tableS3_rows.tex", lines)

# Supplement Table S-IV: acceleration and braking costs at 6 m/s
lines = []
prev = None
MODEL = {"constant": "Const.", "rotary": "Rotor"}
CONV = {"constant speed": "--", "added": "Add.", "overlapped": "Ovl."}
for r in read("tableS4_accel_missions.csv"):
    if r["a_max"] == "1.0":
        continue
    key = (r["n"], r["model"])
    if prev is not None and key != prev:
        lines.append(r"\midrule")
    prev = key
    a = "const." if r["convention"] == "constant speed" else f"{float(r['a_max']):g}"
    lines.append(
        row(
            r["n"],
            MODEL[r["model"]],
            CONV[r["convention"]],
            a,
            f"{float(r['time_s']):.1f}",
            f"{float(r['energy_J']) / 1000:.2f}",
            f"{float(r['kinetic_J']):.0f}",
        )
    )
save("tableS4_rows.tex", lines)

# Supplement Table S-V: smallest grid acceleration limits (20 waypoints)
lines = []
for r in read("tableS5_accel_thresholds.csv"):
    if r["n"] != "10":
        continue
    lines.append(
        row(
            MODEL[r["model"]],
            CONV[r["convention"]],
            f"{float(r['a_min_any_speed']):.1f}",
            r["speeds_at_a_min"].replace("-", "--"),
            f"{float(r['a_min_at_6_m_s']):.1f}",
        )
    )
assert all(
    int(r["feasible_grid_points"]) == 0
    for r in read("tableS5_accel_thresholds.csv")
    if r["n"] == "12"
)
save("tableS5_rows.tex", lines)

# Supplement Table S-VI: calibration data sets
lines = []
for r in read("tableS6_calibration_sets.csv"):
    ds = r["data_set"].split(" ")[0] if r["campaign"] == "LoRa" else r["data_set"]
    name = f"{r['campaign']} {ds}"
    lines.append(
        row(
            name,
            f"{float(r['ell_m']):.1f}",
            f"{float(r['H_low_m']):.1f}--{float(r['H_high_m']):.1f}",
            f"{float(r['kappa_low']):.3f}--{float(r['kappa_high']):.3f}",
            f"{float(r['rho']):.3f}",
        )
    )
save("tableS6_rows.tex", lines)

# Supplement Table S-VII: constant-speed cost at the median altitude of each run
lines = []
runs = read("tableS7_runs_median_altitude.csv")
order = []
for r in runs:
    if r["data_set"] not in order:
        order.append(r["data_set"])


def median(v):
    v = sorted(v)
    n = len(v)
    return v[n // 2] if n % 2 else 0.5 * (v[n // 2 - 1] + v[n // 2])


for ds in order:
    g = [r for r in runs if r["data_set"] == ds]
    lines.append(
        row(
            ds,
            len(g),
            f"{median([float(r['H_median_m']) for r in g]):.1f}",
            f"{median([float(r['time_s']) for r in g]):.1f}",
            f"{median([float(r['energy_J']) for r in g]) / 1000:.2f}",
            f"{sum(r['feasible'] == 'True' for r in g)}/{len(g)}",
        )
    )
save("tableS7_rows.tex", lines)

# Table II. The printed improvements are conservative guarantees at the
# requested precision. Verify them against the rational lower/upper bounds.
cert = json.loads((PROOFS / "certificate.json").read_text())
estimates = [cert["decagons"]["proof"], cert["finite_budget"]]
claims = [Fraction("5.79"), Fraction("13.4")]
for estimate, claim in zip(estimates, claims, strict=True):
    lower = Fraction(estimate["single_lower_rational"])
    upper = Fraction(estimate["linear_estimator_upper"]["high"])
    assert 100 * (1 - upper / lower) > claim
missions = read("tableS4_accel_missions.csv")
thresholds = read("tableS5_accel_thresholds.csv")
costs = []
for size in [20, 24]:
    (record,) = [
        r
        for r in missions
        if int(r["waypoints"]) == size
        and r["model"] == "constant"
        and r["convention"] == "constant speed"
    ]
    time = float(record["time_s"])
    energy = float(record["energy_J"])
    hover = 2.5 * size
    length = (time - hover) * 6
    vmin = max(length / (92 - hover), 145 * length / (14200 - 165 * hover))
    feasible = any(
        int(r["feasible_grid_points"]) for r in thresholds if int(r["waypoints"]) == size
    )
    costs.append(
        (
            time,
            energy / 1000,
            vmin,
            92 - time,
            (14200 - energy) / 1000,
            "Exist" if feasible else "None",
        )
    )
lines = [row("Certified local reduction", r"$>5.79\%$", r"$>13.4\%$")]
for i, (key, spec) in enumerate(
    [
        ("Mission time (s) at 6~m/s", (2, 2)),
        ("Mission energy (kJ) at 6~m/s", (3, 3)),
        ("Constant-speed minimum $V$ (m/s)", (3, 3)),
        ("Time margin (s)", (2, 2)),
        ("Energy margin (kJ)", (2, 3)),
    ]
):
    lines.append(row(key, *[num(item[i], prec) for item, prec in zip(costs, spec, strict=True)]))
lines.append(row("Feasible grid settings", *[item[-1] for item in costs]))
save("table2_rows.tex", lines)

# Table V prints 12 of the 16 contrasts in the common simultaneous family.
contrasts = read("bayes_contrasts.csv")
assert len(contrasts) == 16
lines = []
for sigma in (1, 2, 4, 8):
    idx = {r["contrast"]: r for r in contrasts if int(r["sigma"]) == sigma}
    assert len(idx) == 4
    group = [idx[k] for k in ("bayes-local single", "bayes-local dual", "dual-single bayes")]
    lines.append(
        row(sigma, *["$0$" if float(x["delta"]) == 0 else signed(x["delta"]) for x in group])
    )
    lines.append(
        row(
            " ",
            *[
                "$[0,0]$" if float(x["lo"]) == float(x["hi"]) == 0 else interval(x["lo"], x["hi"])
                for x in group
            ],
        )
    )
save("table5_rows.tex", lines)
