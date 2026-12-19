"""Native TikZ data graphics. Canvas units are TeX points. All labels use 10 pt Times."""

import csv
from math import log

from src.paths import RADIAL


def rows(f):
    with (RADIAL / f).open(encoding="utf8") as stream:
        return list(csv.DictReader(stream))


def xy(rr, x, y):
    return [(float(r[x]), float(r[y])) for r in rr]


preamble = r"""\documentclass[10pt,tikz,border=0pt]{standalone}
\usepackage{mathptmx}
\definecolor{sea}{HTML}{006B68}
\definecolor{redwood}{HTML}{AD3C10}
\definecolor{azure}{HTML}{2355A1}
\definecolor{plum}{HTML}{783D80}
\definecolor{ink}{HTML}{13191F}
\definecolor{gridline}{HTML}{D8DFE2}
\begin{document}
\begin{tikzpicture}[x=1pt,y=1pt,line cap=round,line join=round,
every node/.style={inner sep=0pt,outer sep=0pt,font=\normalfont\fontsize{10}{12}\selectfont,text=black}]
"""
C = ["sea", "redwood", "azure", "ink", "plum"]
styles = [
    "",
    "dash pattern=on 5pt off 2.2pt",
    "dash pattern=on 2pt off 2pt",
    "dash pattern=on 6pt off 2pt on 1pt off 2pt",
    "dash pattern=on .8pt off 2pt",
]
out = []


def start(w, h):
    out.clear()
    out.extend(
        [
            preamble,
            r"\path[use as bounding box] (0,0) rectangle (%d,%d);" % (w, h),
            r"\begin{scope}[overlay]",
        ]
    )


def pt(x, y):
    return "(%.3f,%.3f)" % (x, y)


def line(points, color="ink", width=0.65, opts=""):
    out.append(
        r"\draw[%s,line width=%.2fpt,%s] " % (color, width, opts)
        + " -- ".join(pt(x, y) for x, y in points)
        + ";"
    )


def box(x, y, a, b, col):
    out.append(r"\fill[%s] %s rectangle %s;" % (col, pt(x, y), pt(a, b)))


def mark(x, y, r, fill, edge="white", width=0.6):
    out.append(
        r"\draw[draw=%s,fill=%s,line width=%.2fpt] %s circle[radius=%.2fpt];"
        % (edge, fill, width, pt(x, y), r)
    )


def txt(x, y, v, anchor="center", angle=0):
    val = str(v)
    if val.startswith("-"):
        val = "--" + val[1:]
    out.append(r"\node[anchor=%s,rotate=%d] at %s {%s};" % (anchor, angle, pt(x, y), val))


def key(x, y, i, name):
    line([(x, y), (x + 15, y)], C[i], 1.3, styles[i])
    txt(x + 19, y, name, "west")


def axis(left, bottom, w, h, xlim, ylim, xt, yt, xlabel, ylabel, lx=False, ly=False):
    def norm(v, r, lg):
        a, b = r
        return log(v / a) / log(b / a) if lg else (v - a) / (b - a)

    def trans(x, y):
        return (left + w * norm(x, xlim, lx), bottom + h * norm(y, ylim, ly))

    for t in xt:
        v, s = t if isinstance(t, tuple) else (t, str(t))
        x = trans(v, ylim[0])[0]
        line([(x, bottom), (x, bottom + h)], "gridline", 0.42)
        txt(x, bottom - 8, s)
    for t in yt:
        v, s = t if isinstance(t, tuple) else (t, str(t))
        y = trans(xlim[0], v)[1]
        line([(left, y), (left + w, y)], "gridline", 0.42)
        txt(left - 4, y, s, "east")
    line([(left, bottom + h), (left, bottom), (left + w, bottom)])
    txt(left + w / 2, bottom - 21, xlabel)
    if ylabel:
        txt(left - 29, bottom + h / 2, ylabel, angle=90)
    return trans


def curve(t, points, i, dots=False):
    a = [t(x, y) for x, y in points]
    line(a, C[i], 1.18, styles[i])
    if dots:
        for x, y in a:
            mark(x, y, 2.25, C[i])


def title(x, y, letter, label):
    txt(x, y, r"\textbf{(" + letter + ")} " + label)
