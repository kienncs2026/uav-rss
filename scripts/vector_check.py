"""Optional comparison of clipped vector paths in the TVT panels. Requires pypdf."""

import csv
from pathlib import Path

import numpy as np
from pypdf import PdfReader


def curves(file):
    """Read clipped Matplotlib strokes in axis units. Skip glyphs and marker symbols."""
    result = []
    clip = None
    path = []
    transformed = False
    for args, op in PdfReader(file).pages[0].get_contents().operations:
        if op == b"re":
            clip = np.array(args, float)
            transformed = False
            path = []
        elif op == b"Q":
            clip = None
            path = []
        elif op == b"cm":
            transformed = True
        elif op == b"m":
            path = [np.array(args, float)]
        elif op == b"l":
            path.append(np.array(args, float))
        elif op == b"S" and clip is not None and len(path) >= 2 and not transformed:
            xy = (np.array(path) - clip[:2]) / clip[2:]
            # Data and grid paths are clipped to the active axes.
            result.append(xy)
            path = []
    return result


def distance(a, b):
    """Maximum vertex distance to the matching polyline, including its endpoints."""
    d = b[1:] - b[:-1]
    delta = a[:, None, :] - b[None, :-1, :]
    t = np.clip((delta * d).sum(2) / np.maximum((d * d).sum(1), 1e-25), 0, 1)
    return np.linalg.norm(delta - t[:, :, None] * d, axis=2).min(axis=1).max()


def compare(folder, output, save=False):
    expected = [
        "Fig2_Radial_Optimality.pdf",
        "Fig3_Mission_Feasibility.pdf",
        "Fig4_RSS_Identifiability.pdf",
        "Fig5_Bayesian_Selection.pdf",
    ]
    rows = []
    for name in expected:
        original = curves(folder / "figures" / name)
        generated = curves(output / "figures" / name)
        assert len(original) == len(generated) > 0, name
        errors = [
            max(distance(x, y), distance(y, x)) for x, y in zip(original, generated, strict=True)
        ]
        # 0.1% of the normalized axes is about 0.2 pt at the manuscript size.
        assert max(errors) < 0.001, (name, max(errors))
        rows.append(
            dict(
                panel=name,
                strokes=len(original),
                vertices=sum(map(len, original)),
                max_normalized_vertex_distance=max(errors),
                limit=0.001,
                status="PASS",
            )
        )
    if save:
        with (output / "vector_check.csv").open("w", encoding="utf8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    for row in rows:
        print(row)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("overleaf", type=Path)
    parser.add_argument(
        "--results", type=Path, default=Path(__file__).resolve().parents[1] / "results"
    )
    args = parser.parse_args()
    compare(args.overleaf, args.results)
