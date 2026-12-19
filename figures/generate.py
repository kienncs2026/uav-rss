"""Final-size vector plots for Fig. 1 and Figs. S1 and S2. Draw directly in TeX points."""

import csv

from src.paths import ENERGY, FIGURES

from figures import accuracy_plot, overview
from figures import plots as p


def load(name):
    with (ENERGY / (name + ".csv")).open() as f:
        return list(csv.DictReader(f))


def finish(idx, destination):
    p.out.extend([r"\end{scope}", r"\end{tikzpicture}", r"\end{document}"])
    (destination / ("fig%02d.tex" % idx)).write_text("\n".join(p.out) + "\n", encoding="ascii")


def tradeoff(destination):
    rows = load("energy")
    p.start(516, 186)
    with (ENERGY / "cap20_summary.csv").open() as f:
        mark = {int(z["sd"]): z for z in csv.DictReader(f) if z["method"] == "exact"}

    def diamond(x, y):
        pts = [(x, y + 3.9), (x + 3.9, y), (x, y - 3.9), (x - 3.9, y)]
        p.out.append(
            r"\filldraw[fill=plum,draw=white,line width=.55pt] "
            + " -- ".join(p.pt(*a) for a in pts)
            + " -- cycle;"
        )

    for i, (x, lab) in enumerate(
        zip(
            [10, 98, 200, 276],
            ["Single circle", "Perturbed circle", "Dual circle", "Unconstrained"],
        )
    ):
        p.key(x, 177, i, lab)
    diamond(368, 177)
    p.txt(377, 177, "20 packets", "west")
    for j, (sd, yr, ticks) in enumerate(
        [
            (2, (2.15, 2.415), [2.2, 2.3, 2.4]),
            (4, (3.12, 3.66), [3.2, 3.4, 3.6]),
            (8, (4.25, 6.36), [4.5, 5, 5.5, 6]),
        ]
    ):
        x = 172 * j
        p.title(x + 96, 157, "abc"[j], "Prior std. dev. %d m" % sd)
        t = p.axis(
            x + 40,
            29,
            119,
            116,
            (11.94, 14.26),
            yr,
            [12, 12.8, 13.6, 14.2],
            ticks,
            "Energy spent (kJ)",
            "RMSE (m)",
        )
        for i, method in enumerate(["circle", "one", "two", "free"]):
            g = [v for v in rows if int(v["sd"]) == sd and v["method"] == method]
            pts = [t(float(v["energy"]) / 1000, float(v["rmse"])) for v in g]
            front = [a for a, z in zip(pts, g) if int(z["nondominated"])]
            if len(front) > 1:
                p.line(front, p.C[i], 1.1, p.styles[i])
            for (xx, yy), z in zip(pts, g):
                col = p.C[i]
                keep = int(z["nondominated"])
                r = [2.55, 2.25, 2.40, 1.60][i]
                p.mark(xx, yy, r, col if keep else "white", col, 0.75)
        z = mark[sd]
        value = float(z["pair"])
        assert yr[0] < value < yr[1]
        diamond(*t(float(z["joules"]) / 1000, value))
    finish(3, destination)


if __name__ == "__main__":
    overview.generate()
    accuracy_plot.generate()
    tradeoff(FIGURES)
