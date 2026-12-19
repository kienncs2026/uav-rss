"""Generate the first IEEE vector plate from the stored calculations."""

import csv

from src.paths import FIGURES, RADIAL

from figures import plots as p


def generate(destination=FIGURES):
    with (RADIAL / "matched.csv").open() as f:
        test = list(csv.DictReader(f))
    p.start(516, 178)
    p.title(91, 170, "a", "Dual-circle trajectory")
    p.title(266, 170, "b", "SPEB at nominal position")
    p.title(442, 170, "c", "Posterior RMSE")
    a = p.axis(
        37,
        30,
        119,
        119,
        (-18, 18),
        (-18, 18),
        [-16, -8, 0, 8, 16],
        [-16, -8, 0, 8, 16],
        "East (m)",
        "North (m)",
    )
    pts = [
        a(float(r["x"]), float(r["y"])) for r in p.rows("routes.csv") if r["design"] == "double24"
    ]
    o = a(0, 0)
    p.line([o, *pts, o], "ink", 0.86)
    for j, z in enumerate(pts):
        p.mark(*z, 2.65, p.C[0 if j < 12 else 1])
    p.box(o[0] - 2.1, o[1] - 2.1, o[0] + 2.1, o[1] + 2.1, "ink")
    b = p.axis(
        207,
        30,
        127,
        102,
        (0, 1.5),
        (0.1, 0.7),
        [0, 0.5, 1, 1.5],
        [0.1, 0.3, 0.5, 0.7],
        "Decorrelation distance / altitude",
        "Normalized SPEB",
    )
    p.key(195, 153, 1, "Relaxed bound (num.)")
    p.key(195, 141, 0, "Dual circle, 24 packets")
    data = [r for r in p.rows("sensitivity.csv") if float(r["ell_over_h"]) <= 1.5]
    for col, i in [("single_lower_numerical", 1), ("double24", 0)]:
        p.curve(b, p.xy(data, "ell_over_h", col), i)
        v = next(float(r[col]) for r in data if float(r["ell_over_h"]) == 0.5)
        p.mark(*b(0.5, v), 2.8, p.C[i])
    c = p.axis(
        384,
        30,
        125,
        102,
        (0.5, 4.5),
        (-0.22, 0.23),
        [(1, 1), (2, 2), (3, 4), (4, 8)],
        [-0.2, -0.1, 0, 0.1, 0.2],
        "Prior std. dev. per axis (m)",
        "RMSE difference (m)",
    )
    p.line([c(0.5, 0), c(4.5, 0)], "ink", 0.8)

    def marker(x, y, k):
        if k == "two":
            p.mark(x, y, 2.7, "sea", "white", 0.35)
        else:
            p.box(x - 2.4, y - 2.4, x + 2.4, y + 2.4, "redwood")

    marker(385, 153, "fixed")
    marker(385, 141, "two")
    p.txt(393, 153, "Fixed dual circle", "west")
    p.txt(393, 141, "Selected dual circle", "west")
    for j, r in enumerate(test, 1):
        for tag, offset, col in [("fixed", -0.145, "redwood"), ("two", 0.145, "sea")]:
            t, l, h = [float(r[tag + "_" + k]) for k in ("delta", "lo", "hi")]
            idx = j + offset
            p.line([c(idx, l), c(idx, h)], col, 1.15)
            for v in (l, h):
                x, y = c(idx, v)
                p.line([(x - 3, y), (x + 3, y)], col, 0.9)
            marker(*c(idx, t), tag)
    p.out.extend([r"\end{scope}", r"\end{tikzpicture}", r"\end{document}"])
    dest = destination
    dest.mkdir(exist_ok=True, parents=True)
    (dest / "fig01.tex").write_text("\n".join(p.out) + "\n", encoding="ascii")


if __name__ == "__main__":
    generate()
