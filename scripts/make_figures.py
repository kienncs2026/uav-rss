"""Redraw Fig. 1 and Supplement Figs. S1-S2 from data/*.csv with matplotlib.

    python -m scripts.make_figures [output_dir]

The manuscript draws the same data as TikZ (fig01.tex, fig02.tex, fig03.tex). These PDFs
are editable reproductions for checking and reuse; each panel reads only the CSV named beside it.
"""

import csv
import sys
from pathlib import Path

import matplotlib
from src.paths import RESULTS as ROOT

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

DATA = ROOT / "data"
OUT = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "figures"
OUT.mkdir(parents=True, exist_ok=True)

# Validated categorical order (lightness band, chroma, CVD and normal-vision separation pass on white)
TEAL, RUST, BLUE, OCHRE = "#00918A", "#AD3C10", "#2355A1", "#8F6A00"
INK, GRID = "#13191F", "#D8DFE2"
plt.rcParams.update(
    {
        "font.family": "serif",
        "font.size": 9,
        "axes.edgecolor": INK,
        "axes.labelcolor": INK,
        "xtick.color": INK,
        "ytick.color": INK,
        "axes.grid": True,
        "grid.color": GRID,
        "grid.linewidth": 0.5,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "legend.frameon": False,
        "pdf.fonttype": 42,
    }
)


def read(name):
    with open(DATA / name, newline="") as f:
        return list(csv.DictReader(f))


def col(rows, key):
    return [float(r[key]) for r in rows]


def fig1():
    fig, ax = plt.subplots(1, 3, figsize=(7.16, 2.45), constrained_layout=True)
    # (a) fig1a_dual_circle_waypoints.csv
    w = read("fig1a_dual_circle_waypoints.csv")
    ax[0].plot(col(w, "x_m"), col(w, "y_m"), color=INK, lw=0.9)
    for circ, c, m in (("inner", TEAL, "o"), ("outer", RUST, "o")):
        p = [r for r in w if r["circle"] == circ]
        ax[0].scatter(
            col(p, "x_m"),
            col(p, "y_m"),
            s=22,
            color=c,
            edgecolor="white",
            lw=0.6,
            zorder=3,
            label=f"{circ.capitalize()} circle",
        )
    ax[0].scatter([0], [0], marker="s", s=24, color=INK, zorder=4, label="Launch point")
    ax[0].set(
        xlim=(-18, 18),
        ylim=(-18, 18),
        xlabel="East (m)",
        ylabel="North (m)",
        aspect="equal",
        xticks=[-16, -8, 0, 8, 16],
        yticks=[-16, -8, 0, 8, 16],
    )
    ax[0].set_title("(a) Dual-circle trajectory", fontsize=9)
    # (b) fig1b_speb_vs_kappa.csv
    s = [r for r in read("fig1b_speb_vs_kappa.csv") if float(r["kappa"]) <= 1.5]
    k = col(s, "kappa")
    ax[1].plot(
        k, col(s, "single_circle_lower_bound"), color=RUST, lw=2, label="Relaxed bound (num.)"
    )
    ax[1].plot(
        k, col(s, "dual_circle_24"), color=TEAL, lw=2, ls="--", label="Dual circle, 24 packets"
    )
    half = next(r for r in s if float(r["kappa"]) == 0.5)
    ax[1].scatter(
        [0.5, 0.5],
        [float(half["single_circle_lower_bound"]), float(half["dual_circle_24"])],
        color=[RUST, TEAL],
        s=26,
        zorder=3,
        edgecolor="white",
        lw=0.6,
    )
    ax[1].set(
        xlim=(0, 1.5),
        ylim=(0.1, 0.82),
        xlabel="Decorrelation distance / altitude",
        ylabel="Normalized SPEB",
    )
    ax[1].legend(loc="upper left", fontsize=7.5, handlelength=1.6)
    ax[1].set_title("(b) SPEB at nominal position", fontsize=9)
    # (c) fig1c_tableS1_rmse_differences.csv (pointwise intervals, 3,000 resamples)
    d = read("fig1c_tableS1_rmse_differences.csv")
    sig = [1, 2, 4, 8]
    for fam, off, c, m, lab in (
        ("fixed (8, 16) m", -0.15, RUST, "s", "Fixed dual circle"),
        ("selected", 0.15, TEAL, "o", "Selected dual circle"),
    ):
        rows = {int(r["sigma_m"]): r for r in d if r["dual_circle"] == fam}
        x = [i + 1 + off for i in range(4)]
        y = [float(rows[v]["delta_rmse_m"]) for v in sig]
        lo = [y[i] - float(rows[v]["pointwise_3000_low"]) for i, v in enumerate(sig)]
        hi = [float(rows[v]["pointwise_3000_high"]) - y[i] for i, v in enumerate(sig)]
        ax[2].errorbar(x, y, yerr=[lo, hi], fmt=m, color=c, ms=5, capsize=3, lw=1.1, label=lab)
    ax[2].axhline(0, color=INK, lw=0.8)
    ax[2].set(
        xticks=[1, 2, 3, 4],
        xticklabels=[str(v) for v in sig],
        xlim=(0.5, 4.5),
        ylim=(-0.22, 0.23),
        xlabel="Prior std. dev. per axis (m)",
        ylabel="RMSE difference (m)",
    )
    ax[2].legend(loc="upper left", fontsize=7.5)
    ax[2].set_title("(c) Posterior RMSE", fontsize=9)
    fig.savefig(OUT / "fig1.pdf")
    fig.savefig(OUT / "fig1.png", dpi=200)
    plt.close(fig)


def figS1():
    fig, ax = plt.subplots(1, 3, figsize=(7.16, 2.45), constrained_layout=True)
    w = read("figS1ab_designs_sigma8.csv")
    for i, fam in enumerate(("Perturbed circle", "Dual circle")):
        p = [r for r in w if r["family"] == fam]
        x, y = [0.0] + col(p, "x_m") + [0.0], [0.0] + col(p, "y_m") + [0.0]
        ax[i].plot(x, y, color=INK, lw=0.8)
        inner = [(a, b) for a, b in zip(col(p, "x_m"), col(p, "y_m")) if a * a + b * b < 100]
        outer = [(a, b) for a, b in zip(col(p, "x_m"), col(p, "y_m")) if a * a + b * b >= 100]
        for pts, c in ((outer, TEAL), (inner, RUST)):
            if pts:
                ax[i].scatter(*zip(*pts), s=18, color=c, edgecolor="white", lw=0.5, zorder=3)
        ax[i].scatter([0], [0], marker="s", s=20, color=INK, zorder=4)
        ax[i].set(
            xlim=(-24, 24), ylim=(-24, 24), aspect="equal", xlabel="East (m)", ylabel="North (m)"
        )
        ax[i].set_title(f"({'ab'[i]}) {fam}, $\\sigma$ = 8 m", fontsize=9)
    c = read("figS1c_dual_minus_perturbed.csv")
    for j, r in enumerate(sorted(c, key=lambda z: -int(z["sigma_m"]))):
        y = j + 0.5
        dv = float(r["diff_m"])
        ax[2].errorbar(
            [dv],
            [y],
            xerr=[[dv - float(r["bonferroni_low"])], [float(r["bonferroni_high"]) - dv]],
            fmt="o",
            color=BLUE,
            capsize=3,
            ms=5,
        )
        ax[2].annotate(f"{dv:.3f}", (dv, y + 0.28), ha="center", fontsize=7.5, color=INK)
    ax[2].axvline(0, color=INK, lw=0.8)
    ax[2].set(
        ylim=(0, 3),
        yticks=[0.5, 1.5, 2.5],
        yticklabels=["8", "4", "2"],
        xlim=(-0.21, 0.125),
        xlabel="RMSE difference (m)",
        ylabel="Prior std. dev. (m)",
    )
    ax[2].set_title("(c) Dual minus perturbed", fontsize=9)
    fig.savefig(OUT / "figS1.pdf")
    fig.savefig(OUT / "figS1.png", dpi=200)
    plt.close(fig)


def figS2():
    e = read("figS2_rmse_vs_energy.csv")
    t20 = {int(r["sigma_m"]): r for r in read("figS2_twenty_packets.csv") if r["rule"] == "Equal"}
    fams = [
        ("Single circle", TEAL, "o", "-"),
        ("Perturbed circle", RUST, "s", "--"),
        ("Dual circle", BLUE, "^", "-."),
        ("Unconstrained", OCHRE, "D", ":"),
    ]
    fig, ax = plt.subplots(1, 3, figsize=(7.16, 2.6), constrained_layout=True)
    for j, (sd, yl) in enumerate(((2, (2.15, 2.415)), (4, (3.12, 3.66)), (8, (4.25, 6.36)))):
        for name, c, m, ls in fams:
            g = sorted(
                [r for r in e if int(r["sigma_m"]) == sd and r["family"] == name],
                key=lambda r: float(r["energy_J"]),
            )
            x = [float(r["energy_J"]) / 1000 for r in g]
            y = col(g, "rmse_m")
            front = [(a, b) for a, b, r in zip(x, y, g) if r["nondominated"] == "1"]
            if len(front) > 1:
                ax[j].plot(*zip(*front), color=c, lw=1.1, ls=ls)
            for a, b, r in zip(x, y, g):
                ax[j].scatter(
                    [a],
                    [b],
                    marker=m,
                    s=18,
                    color=c if r["nondominated"] == "1" else "white",
                    edgecolor=c,
                    lw=0.8,
                    zorder=3,
                    label=name if (a == x[0] and j == 0) else None,
                )
        z = t20[sd]
        ax[j].scatter(
            [float(z["polygon_energy_J"]) / 1000],
            [float(z["dual_rmse_m"])],
            marker="D",
            s=30,
            color=INK,
            edgecolor="white",
            zorder=4,
            label="20 packets" if j == 0 else None,
        )
        ax[j].set(
            xlim=(11.94, 14.26),
            ylim=yl,
            xticks=[12, 12.8, 13.6, 14.2],
            xlabel="Energy spent (kJ)",
            ylabel="RMSE (m)",
        )
        ax[j].set_title(f"({'abc'[j]}) $\\sigma$ = {sd} m", fontsize=9)
    fig.legend(loc="outside upper center", ncol=5, fontsize=7.5)
    fig.savefig(OUT / "figS2.pdf")
    fig.savefig(OUT / "figS2.png", dpi=200)
    plt.close(fig)


if __name__ == "__main__":
    fig1()
    figS1()
    figS2()
    print("wrote", sorted(p.name for p in OUT.iterdir()))
