"""Refit the LoRa and AFAR channel models, then price each 24-site geometry.

LoRa uses height plus burial depth. The AFAR extract already subtracts the
1.5 m antenna offset. No flight is synthesized or treated as a new experiment.
"""

from dataclasses import asdict

import numpy as np
from analysis.kappa_cells import BOXES
from analysis.radial import best_dual, dual, single_lower
from src.channel import field
from src.channel.model import dump, save_csv
from src.paths import DATA, FIELD, PAPER


def partitions():
    lora = list(field.load())
    assert sum(len(a[0]) for _, a in lora) == 142039
    rng = np.random.default_rng(20261215)
    fits = {}
    for day, role in field.DATES.items():
        if role == "test":
            continue
        train = [a for (date, _, _), a in lora if date == day]
        # The grid fit consumes the initial portion of the original random stream.
        fit, bins, bounds = field.fit(train, rng)
        fits[day] = dict(**asdict(fit), active_bounds=bounds.tolist(), bins=bins)
        if role == "grid":
            continue
        test = {"2025-02-19": "2025-02-20", "2025-04-01": "2025-04-02"}[day]
        runs = [(f"{d}/{site}/{run}", a[1]) for (d, site, run), a in lora if d in (day, test)]
        yield "LoRa", f"{day} (+{test})", fit, runs
    dump(FIELD / "lora_fits.json", fits)
    with np.load(DATA / "afar_analysis.npz", allow_pickle=False) as z:
        records = [
            (int(loc), int(team), tuple(z[f"{team}_{loc}_{k}"] for k in "qhyut"))
            for team, loc in z["pairs"]
        ]
    assert len(records) == 14 and sum(len(a[0]) for _, _, a in records) == 263520
    heldout = []
    for loc in (1, 2, 3):
        train = [a for site, _, a in records if site != loc]
        fit, bins, bounds = field.fit(train, np.random.default_rng(71662 + loc))
        heldout.append(
            dict(
                location=loc, training=len(train), **asdict(fit), bounds=bounds.tolist(), bins=bins
            )
        )
        runs = [(f"{loc}/{team}", a[1]) for site, team, a in records if site == loc]
        yield "AFAR", f"location {loc}", fit, runs
    dump(FIELD / "afar_fits.json", heldout)


def mission(height, kappa, rho):
    paths = []
    for name, box in BOXES.items():
        if box["k0"] <= kappa <= box["k1"] and rho <= float(box["rho"]):
            x, y = map(float, box["x"])
            paths.append(((2 * y + 22 * (x + y) * np.sin(np.pi / 12)) * height, name))
    distance, name = min(paths)
    return name, distance, 60 + distance / 6, 9900 + 145 * distance / 6


def main():
    fits, medians, ratios = [], [], []
    for campaign, group, fit, runs in partitions():
        label = group.split(" (")[0]
        ell, s, w = fit.dc, fit.s, fit.w
        rho = (w / s) ** 2
        low = min(h.min() for _, h in runs)
        high = max(h.max() for _, h in runs)
        assert low > 0 and np.isfinite(high)
        print(campaign, group, len(runs), fit, "rho", rho)
        fits.append(
            dict(
                campaign=campaign,
                data_set=group,
                flights=len(runs),
                ell_m=ell,
                s_dB=s,
                w_dB=w,
                H_low_m=low,
                H_high_m=high,
                rho=rho,
                kappa_low=ell / high,
                kappa_high=ell / low,
            )
        )
        for key, h in runs:
            h05, med, h95 = np.quantile(h, [0.05, 0.5, 0.95])
            k = ell / med
            row, length, t, e = mission(med, k, rho)
            medians.append(
                dict(
                    data_set=campaign + " " + label,
                    run=key,
                    observations=len(h),
                    H_min_m=h.min(),
                    H_q05_m=h05,
                    H_median_m=med,
                    H_q95_m=h95,
                    H_max_m=h.max(),
                    kappa_median=k,
                    rho=rho,
                    table1_row=row,
                    length_m=length,
                    time_s=t,
                    energy_J=e,
                    feasible=t <= 92 and e <= 14200,
                )
            )
        # Historical diagnostic uses midranges, distinct from the actual medians in S-VII.
        mid = np.array([(h.min() + h.max()) / 2 for _, h in runs])
        for tag, H in [("H_max", mid.max()), ("H_med", np.median(mid)), ("H_min", mid.min())]:
            k = ell / H
            lower, _ = single_lower([1], [1 / k], rho / 28)
            fixed = dual(1, 2, [1], [1 / k], rho)
            best, x = best_dual([1], [1 / k], rho)
            ratios.append(
                dict(
                    source=campaign,
                    partition=label,
                    ell=round(ell, 2),
                    s=round(s, 2),
                    w=round(w, 2),
                    rho=round(rho, 4),
                    altitude=tag,
                    H=round(H, 2),
                    kappa=round(k, 3),
                    in_box=(0.4 <= k <= 0.8 and rho <= 0.5),
                    single_lower=lower,
                    fixed_dual=fixed,
                    gain_fixed=1 - fixed / lower,
                    best_r1=x[0],
                    best_r2=x[1],
                    best_dual=best,
                    gain_best=1 - best / lower,
                )
            )
    assert len(medians) == 65 and len(fits) == 5
    save_csv(PAPER / "tableS6_calibration_sets.csv", fits)
    save_csv(PAPER / "tableS7_runs_median_altitude.csv", medians)
    save_csv(PAPER / "measured_ratios.csv", ratios)
    print("Feasible at measured medians", sum(r["feasible"] for r in medians), "/", len(medians))


if __name__ == "__main__":
    main()
