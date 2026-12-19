"""Regular polygons, physical feasibility, sensitivity and radial response."""

import csv
import json

import numpy as np
from src.geometry.radial import (
    ELL,
    H,
    M,
    Qmat,
    best,
    budget,
    lower,
    norm,
    polygon,
    position,
    tour,
)
from src.paths import PROOFS
from src.paths import RADIAL as HERE


def save(file, rows):
    with (HERE / file).open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def geometry():
    qr = tour()
    designs = {"single24": best(24, ELL), "single28": best(28, ELL), "double24": qr}
    details = []
    offsets = []
    cert = json.loads((PROOFS / "certificate.json").read_text())
    for name, q in designs.items():
        d, t, e = budget(q)
        assert t <= 92 and e <= 14200 and len(q) <= M
        Q = Qmat(q, ELL)
        F = position(q, np.zeros(2), Q)
        if name == "double24":
            assert norm(F) < cert["finite_budget"]["linear_estimator_upper"]["approx"]
            assert abs(e - cert["energy_J"]["approx"]) < 1.0e-7
        else:
            assert norm(F) >= cert["finite_budget"]["single_lower"]
        details.append(
            dict(
                design=name,
                packets=len(q),
                rmin_m=np.linalg.norm(q, axis=1).min(),
                rmax_m=np.linalg.norm(q, axis=1).max(),
                distance_m=d,
                time_s=t,
                energy_J=e,
                SPEB_m2=F,
                normalized=norm(F),
                root_SPEB_m=np.sqrt(F),
            )
        )
        for delta in np.linspace(0, 16, 65):
            a = position(q, polygon(240, delta), Q)
            offsets.append(
                dict(design=name, offset_m=delta, minimum=a.min(), mean=a.mean(), maximum=a.max())
            )
    save("feasibility.csv", details)
    save("displacement.csv", offsets)
    save(
        "routes.csv",
        [
            dict(design=k, order=i + 1, x=q[0], y=q[1])
            for k, v in designs.items()
            for i, q in enumerate(v)
        ],
    )
    rows = []
    for r in sorted(
        set([*np.round(np.linspace(0.125, 1.5, 111), 6), 0.25, 0.5, 0.75, 1.0, 1.25, 2.0, 3.0, 4.0])
    ):
        x, L = lower(r)
        actual = norm(position(qr, np.zeros(2), Qmat(qr, r * H)))
        rows.append(
            dict(
                ell_over_h=r,
                relaxed_radius=x,
                single_lower_numerical=L,
                double24=actual,
                reduction_percent=100 * (1 - actual / L),
            )
        )
    save("sensitivity.csv", rows)
    print(
        [
            (a["design"], round(a["time_s"], 3), round(a["energy_J"], 1), round(a["normalized"], 6))
            for a in details
        ],
        flush=True,
    )
    return designs


if __name__ == "__main__":
    geometry()
