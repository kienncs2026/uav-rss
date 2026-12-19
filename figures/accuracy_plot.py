"""Plot selected routes and family-adjusted intervals, at native 10 TeX points."""

import csv
import json

from src.paths import BAYES as data
from src.paths import FIGURES

from figures import plots as p


def generate(destination=FIGURES):
    destination.mkdir(parents=True, exist_ok=True)
    chosen = json.loads((data / "winners.json").read_text())
    with (data / "comparisons.csv").open() as fp:
        comp = list(csv.DictReader(fp))
    p.start(516, 177)
    for left, name, cap, letter in [
        (36, "one", "Perturbed circle", "a"),
        (200, "two", "Dual circle", "b"),
    ]:
        p.title(left + 58, 167, letter, cap)
        m = p.axis(
            left,
            29,
            120,
            120,
            (-24, 24),
            (-24, 24),
            [-20, -10, 0, 10, 20],
            [-20, -10, 0, 10, 20],
            "East (m)",
            "North (m)",
        )
        q = next(r["q"] for r in chosen if r["sd"] == 8 and r["family"] == name)
        path = [m(0, 0)] + [m(x, y) for x, y in q] + [m(0, 0)]
        p.line(path, "ink", 0.78)
        for x, y in q:
            small = x * x + y * y < 10**2
            p.mark(*m(x, y), 2.4, p.C[1 if small else 0])
        x, y = m(0, 0)
        if name == "one":
            p.line([(x + 1, y + 2), (x + 10, y + 14)], "redwood", 0.65)
            p.txt(x + 8, y + 20, "0.24 m")
        else:
            p.box(x - 2, y - 2, x + 2, y + 2, "ink")
    p.title(429, 167, "c", "Dual minus perturbed")
    m = p.axis(
        365,
        29,
        140,
        120,
        (-0.21, 0.125),
        (0, 3),
        [(-0.2, "-0.2"), (-0.1, "-0.1"), 0, (0.1, "0.1")],
        [(0.5, "8"), (1.5, "4"), (2.5, "2")],
        "RMSE difference (m)",
        "Prior std. dev. (m)",
    )
    p.line([m(0, 0), m(0, 3)], "ink", 0.8)
    for i, sd in enumerate([2, 4, 8]):
        r = next(
            r
            for r in comp
            if r["a"] == "two"
            and r["b"] == "one"
            and r["metric"] == "integrated"
            and int(r["sd"]) == sd
        )
        a, b, c = [m(float(r[k]), 2.5 - i) for k in ["lo_family", "hi_family", "diff"]]
        p.line([a, b], "azure", 1.25)
        for x, y in [a, b]:
            p.line([(x, y - 3), (x, y + 3)], "azure", 0.95)
        p.mark(*c, 3.1, "azure")
        p.txt(min(c[0], m(0, 0)[0] - 18), c[1] + 11, f"{float(r['diff']):.3f}")
    p.out.extend([r"\end{scope}", r"\end{tikzpicture}", r"\end{document}"])
    (destination / "fig02.tex").write_text("\n".join(p.out) + "\n", encoding="ascii")


if __name__ == "__main__":
    generate()
