"""Recompute and render article figures 2 to 5. Numerical quadratures are illustrative."""

import matplotlib
import numpy as np
import pandas as pd
from src.paths import RESULTS as P

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.ticker import NullFormatter, NullLocator
from numpy.polynomial.legendre import leggauss
from scipy.integrate import quad
from scipy.optimize import minimize_scalar

DATA = P / "data"
OUT = P / "figures"
OUT.mkdir(exist_ok=True)
plt.rcParams.update(
    {
        "font.family": "serif",
        "font.serif": ["Times New Roman", "Liberation Serif", "DejaVu Serif"],
        "mathtext.fontset": "stix",
        "font.size": 9,
        "axes.labelsize": 9,
        "legend.fontsize": 8,
        "xtick.labelsize": 8,
        "ytick.labelsize": 8,
        "pdf.fonttype": 42,
        "svg.fonttype": "path",
        "axes.spines.top": False,
        "axes.spines.right": False,
    }
)
colors = ["#245D83", "#BA572C", "#32796A", "#735B91", "#333333"]
markers = ["o", "s", "^", "D", "v"]
styles = ["-", "--", "-.", ":", "-"]


def base():
    return plt.subplots(1, 2, figsize=(7.12, 2.95), layout="constrained")


def grid(a):
    a.grid(alpha=0.22, linewidth=0.55)
    a.set_axisbelow(True)


def save(f, name, pdf):
    f.savefig(OUT / (name + ".pdf"))
    f.savefig(OUT / (name + ".svg"))
    f.savefig(OUT / (name + ".png"), dpi=240)
    pdf.savefig(f)
    plt.close(f)


with PdfPages(OUT / "panels.pdf") as pdf:
    f, ax = base()
    kappas = np.geomspace(0.06, 6, 180)
    rows = []
    for i, N in enumerate([3, 4, 6, 12, 28]):
        t = 2 * np.pi * np.arange(N) / N
        c = np.cos(t)
        chord = 2 * np.sin(t / 2)
        ys = []
        for k in kappas:
            fun = lambda r: (
                (4 / 9 + np.dot(c, np.exp(-chord * r / k))) * (1 + r * r) ** 2 / r**2 / N
            )
            r = minimize_scalar(fun, bounds=(0.3, 4), method="bounded", options={"xatol": 1e-11}).x
            ys.append(r)
            rows.append((N, k, r, fun(r)))
        ax[0].plot(kappas, ys, color=colors[i], linestyle=styles[i], label=f"$N={N}$", lw=1.35)
    ax[0].axhline(1, color=".35", lw=0.8, ls="--")
    ax[0].set(
        xscale="log",
        xlabel=r"$\kappa=\ell/H$",
        ylabel=r"Optimal radius $r^*/H$",
        title="(a) Regular polygons",
    )
    ax[0].legend(ncol=2, loc="best")
    grid(ax[0])
    pd.DataFrame(rows, columns=["N", "kappa", "r_opt_over_H", "Phi"]).to_csv(
        DATA / "fig2_radius.csv", index=False
    )
    z, w = leggauss(360)
    c = np.cos(np.pi * (z + 1) / 2)
    w = w / 2

    def C(x, y, k, kernel):
        d = np.sqrt(np.maximum(0, (x - y) ** 2 + 2 * x * y * (1 - c))) / k
        a = np.exp(-d) if kernel == "Exponential" else np.exp(-d * d / 2)
        return np.dot(w * c, a)

    def g(r):
        return r / (1 + r * r)

    yr = np.linspace(0.15, 3.2, 350)
    rows = []
    for i, (ker, eta) in enumerate([("Exponential", (4 / 9) / 28), ("Gaussian", 2.0)]):
        fun = lambda r: (C(r, r, 0.5, ker) + eta) / g(r) ** 2
        r = minimize_scalar(fun, bounds=(0.25, 4), method="bounded", options={"xatol": 1e-11}).x
        residual = np.array(
            [((C(r, r, 0.5, ker) + eta) * g(y) / g(r) - C(y, r, 0.5, ker)) / eta for y in yr]
        )
        ax[1].plot(
            yr,
            np.abs(residual),
            color=colors[i],
            ls=styles[i],
            lw=1.5,
            label=ker + rf", $\eta={eta:.3f}$",
        )
        ax[1].plot(r, 1, markers[i], ms=4, color=colors[i])
        rows += [(ker, eta, r, y, v) for y, v in zip(yr, residual)]
        print(ker, r, np.max(np.abs(residual)))
    ax[1].axhline(1, ls="--", color=".35", lw=1, label="KKT threshold")
    ax[1].set(
        xlabel=r"Test radius $y$ (normalized by $H$)",
        ylabel=r"$|F(y)|/\eta$",
        title="(b) Single-radius optimality test",
        ylim=(0, 5.8),
    )
    ax[1].legend(loc="upper right")
    grid(ax[1])
    pd.DataFrame(rows, columns=["kernel", "eta", "r_single_opt", "y", "F_over_eta"]).to_csv(
        DATA / "fig2_kkt.csv", index=False
    )
    save(f, "Fig2_Radial_Optimality", pdf)
    f, ax = base()
    d = pd.read_csv(DATA / "tableS4_accel_missions.csv")
    d = d[(d.model == "rotary") & (d.convention == "overlapped")]
    for i, N in enumerate([20, 24]):
        q = d[d.waypoints == N].sort_values("a_max")
        for a, col, lim, label in [
            (ax[0], "time_s", 92, "Mission time (s)"),
            (ax[1], "energy_J", 14.2, "Mission energy (kJ)"),
        ]:
            vals = q[col] / (1000 if col == "energy_J" else 1)
            a.plot(
                q.a_max,
                vals,
                color=colors[i],
                marker=markers[i],
                linestyle=styles[i],
                lw=1.5,
                label=f"{N} packets",
            )
            a.axhline(lim, color=".35", ls="--", lw=0.8) if i == 0 else None
            a.set(
                xscale="log",
                xticks=[1, 2, 4, 8],
                xticklabels=["1", "2", "4", "8"],
                xlabel=r"Max. acceleration (m/s$^2$)",
                ylabel=label,
            )
            a.xaxis.set_minor_locator(NullLocator())
            a.xaxis.set_minor_formatter(NullFormatter())
            grid(a)
    ax[0].set_title("(a) Time budget")
    ax[1].set_title("(b) Energy budget")
    ax[0].legend(loc="upper right")
    ax[1].legend(loc="upper right")
    ax[0].text(1.05, 94, "92 s", color=".35")
    ax[1].text(1.05, 14.4, "14.2 kJ", color=".35")
    save(f, "Fig3_Mission_Feasibility", pdf)
    f, ax = base()
    H = 8.0
    r = 10.684
    B = H * H + r * r
    u = 8.0
    up = B / u
    t = np.linspace(0, 2 * np.pi, 400)
    tt = np.arange(12) * 2 * np.pi / 12
    a = ax[0]
    a.plot(r * np.cos(t), r * np.sin(t), color=colors[0], lw=1.3)
    a.scatter(r * np.cos(tt), r * np.sin(tt), color=colors[0], s=15, label="Circle waypoints")
    a.plot(
        np.sqrt(B) * np.cos(t),
        np.sqrt(B) * np.sin(t),
        ls="--",
        color=".5",
        lw=0.9,
        label="Singular locus",
    )
    a.plot([0, up], [0, 0], color=".65", lw=0.7)
    a.scatter([u, up], [0, 0], c=[colors[1], colors[1]], marker="x", s=55, lw=1.8)
    a.annotate(r"$u$", (u, 0), xytext=(u - 4, 3), arrowprops={"arrowstyle": "-", "lw": 0.6})
    a.annotate(r"$I(u)$", (up, 0), xytext=(up - 2, 4), arrowprops={"arrowstyle": "-", "lw": 0.6})
    a.scatter([0], [0], c=".3", s=12)
    a.set_aspect("equal")
    a.set(
        xlabel="Ground x (m)",
        ylabel="Ground y (m)",
        title="(a) Indistinguishable locations",
        xlim=(-15, 25),
        ylim=(-15, 15),
    )
    a.legend(loc="lower right", frameon=False)

    def bound(r, sigma):
        B = H * H + r * r

        def fn(t):
            if t == 0:
                return 0.0
            t2 = B / t
            aa = np.exp(-t * t / (2 * sigma * sigma))
            bb = np.exp(-t2 * t2 / (2 * sigma * sigma)) * (B / t**2) ** 2
            return aa * bb / (aa + bb) * (t - t2) ** 2 * t / sigma**2

        return np.sqrt(quad(fn, 0, np.sqrt(B), epsabs=1e-10)[0])

    rs = np.linspace(5, 26, 160)
    rows = []
    for i, sigma in enumerate([2, 4, 8]):
        y = [bound(r, sigma) for r in rs]
        ax[1].plot(rs, y, color=colors[i], ls=styles[i], lw=1.5, label=rf"$\sigma={sigma}$ m")
        rows += [(sigma, r, b) for r, b in zip(rs, y)]
    for r in [10.684, 21.5]:
        b = bound(r, 8)
        print("ambiguity bound", r, b)
        ax[1].plot(r, b, "o", color=colors[2], ms=4)
        ax[1].annotate(
            f"{b:.3f} m" if r > 15 else f"{b:.2f} m",
            (r, b),
            xytext=(4, 5),
            textcoords="offset points",
        )
    ax[1].set(
        xlabel="Single-circle radius (m)",
        ylabel="RMSE lower bound (m)",
        title="(b) Ambiguity bound (Proposition 7)",
    )
    ax[1].legend()
    grid(ax[1])
    pd.DataFrame(rows, columns=["sigma_m", "radius_m", "ambiguity_rmse_lower_m"]).to_csv(
        DATA / "fig4_ambiguity.csv", index=False
    )
    save(f, "Fig4_RSS_Identifiability", pdf)
    f, ax = base()
    trials = np.load(DATA / "bayes_trial_errors.npz")
    sig = [1, 2, 4, 8]
    rows = []
    vals = np.array([np.sqrt(trials[f"sigma{s}"].mean(axis=0)) for s in sig])
    for i, (j, lab) in enumerate(
        [
            (0, "SPEB-selected single"),
            (1, "BCRB-selected single"),
            (2, "RMSE-selected single"),
            (4, "BCRB-selected dual"),
        ]
    ):
        ax[0].plot(
            sig,
            vals[:, j],
            color=colors[i],
            marker=markers[i],
            linestyle=styles[i],
            ms=4,
            lw=1.35,
            label=lab,
        )
    pd.DataFrame(
        vals,
        columns=[
            "single_local",
            "single_bayes",
            "single_rmse",
            "dual_local",
            "dual_bayes",
            "dual_rmse",
        ],
    ).assign(sigma=sig).to_csv(DATA / "fig5_pooled_rmse.csv", index=False)
    ax[0].set(
        xlabel=r"Prior SD $\sigma$ (m)",
        ylabel="Posterior RMSE (m)",
        xticks=sig,
        title="(a) Route selection",
    )
    ax[0].legend(loc="upper left")
    grid(ax[0])
    d = pd.read_csv(DATA / "bayes_contrasts.csv")
    for i, (name, lab) in enumerate(
        [
            ("bayes-local single", "BCRB − SPEB (single)"),
            ("dual-single bayes", "Dual − single (BCRB)"),
            ("dual-single rmse", "Dual − single (RMSE)"),
        ]
    ):
        q = d[d.contrast == name]
        y = q.delta.to_numpy()
        xy = np.arange(4) + (i - 1) * 0.16
        ax[1].errorbar(
            xy,
            y,
            yerr=np.vstack([y - q.lo, q.hi - y]),
            fmt=markers[i],
            color=colors[i],
            ms=4,
            capsize=2,
            lw=1.15,
            label=lab,
        )
    ax[1].axhline(0, color=".35", ls="--", lw=0.8)
    ax[1].set(
        xticks=np.arange(4),
        xticklabels=sig,
        xlabel=r"Prior SD $\sigma$ (m)",
        ylabel="Paired RMSE difference (m)",
        title="(b) Simultaneous 95% intervals",
    )
    ax[1].legend(loc="lower left")
    grid(ax[1])
    save(f, "Fig5_Bayesian_Selection", pdf)
