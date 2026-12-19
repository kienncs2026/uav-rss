"""Acceleration and braking costs of the dual-circle trajectories (Section IV-D, Supplement S-VI).

Each leg starts and ends at rest because packets are received only while hovering.
Speed profile: trapezoidal with cruise speed V and acceleration limit a_max (triangular for short legs).

Power models
  constant : flight power 145 W while moving, hovering power 165 W.
  rotary   : rotary-wing power curve of Zeng, Xu and Zhang (2019), Eq. (6), integrated over the speed
             profile; hovering power P(0) = 168.49 W.
Both models add 0.5*m*v_peak^2 per leg as non-recovered kinetic energy (m = 20 N / g).

Settling conventions
  added      : acceleration and braking add to the 1.5-s settling interval at every waypoint.
  overlapped : up to 1.5 s of braking on arrival at a measurement waypoint overlaps the settling
               interval. The final leg returns to the launch point, where no packet is received,
               so its braking never overlaps.

Constraints: mission time 92 s, mission energy 14.2 kJ, one 1-s packet per waypoint.
Outputs: accel_missions.csv (Supplement Table S-IV) and accel_thresholds.csv (grid thresholds).
"""

import csv

import numpy as np
from numpy.polynomial.legendre import leggauss

T_MAX, E_MAX = 92.0, 14200.0
SETTLE, PACKET = 1.5, 1.0
P_FLY, P_HOVER = 145.0, 165.0
MASS = 20.0 / 9.81
NODES, WEIGHTS = leggauss(48)


def p_rotary(v):
    """Zeng-Xu-Zhang (2019) Eq. (6) with a numerically stable induced-power term."""
    q = v**2 / (2 * 4.03**2)
    return (
        79.86 * (1 + 3 * v**2 / 120.0**2)
        + 88.63 / np.sqrt(np.hypot(1.0, q) + q)
        + 0.5 * 0.6 * 1.225 * 0.05 * 0.503 * v**3
    )


def ramp_energy(v_peak, accel):
    """Energy of the rotary model over a ramp 0 -> v_peak at constant acceleration (Gauss-Legendre)."""
    v = 0.5 * v_peak[..., None] * (NODES + 1)
    return (0.5 * v_peak / accel) * (p_rotary(v) * WEIGHTS).sum(-1)


def legs(n, r1=8.0, r2=16.0):
    """Leg lengths in flight order; the last entry is the return to the launch point."""
    chord1, chord2 = 2 * r1 * np.sin(np.pi / n), 2 * r2 * np.sin(np.pi / n)
    return [r1] + [chord1] * (n - 1) + [r2 - r1] + [chord2] * (n - 1) + [r2]


def mission(n, speed, accel, model, convention):
    """Time (s), energy (J) and kinetic energy (J); speed and accel broadcast over grids.

    accel=None gives the constant-speed model of Section IV-D."""
    speed = np.asarray(speed, float)
    lengths = legs(n)
    n_way = 2 * n
    hover_power = P_HOVER if model == "constant" else float(p_rotary(np.array(0.0)))
    t_fly = e_fly = e_kin = overlap = 0.0
    for k, d in enumerate(lengths):
        if accel is None:
            t = d / speed
            t_fly = t_fly + t
            e_fly = e_fly + (P_FLY if model == "constant" else p_rotary(speed)) * t
            continue
        a = np.asarray(accel, float)
        long_leg = d >= speed**2 / a
        v_peak = np.where(long_leg, speed, np.sqrt(a * d))
        t_ramp = v_peak / a
        t_cruise = np.where(long_leg, (d - speed**2 / a) / speed, 0.0)
        t = 2 * t_ramp + t_cruise
        t_fly = t_fly + t
        if model == "constant":
            e_fly = e_fly + P_FLY * t
        else:
            e_fly = e_fly + 2 * ramp_energy(v_peak, a) + p_rotary(v_peak) * t_cruise
        e_kin = e_kin + 0.5 * MASS * v_peak**2
        last = k == len(lengths) - 1
        if convention == "overlapped" and not last:
            overlap = overlap + np.minimum(t_ramp, SETTLE)
    t_hover = n_way * (SETTLE + PACKET) - overlap
    time = t_fly + t_hover
    energy = e_fly + e_kin + hover_power * t_hover
    return time, energy, e_kin


def table_rows():
    rows = []
    for n in (12, 10):
        for model in ("constant", "rotary"):
            t, e, k = mission(n, 6.0, None, model, "none")
            rows.append(
                dict(
                    n=n,
                    waypoints=2 * n,
                    model=model,
                    convention="constant speed",
                    a_max="",
                    time_s=float(t),
                    energy_J=float(e),
                    kinetic_J=0.0,
                )
            )
            for conv in ("added", "overlapped"):
                for a in (1.0, 2.0, 4.0, 8.0):
                    t, e, k = mission(n, 6.0, a, model, conv)
                    rows.append(
                        dict(
                            n=n,
                            waypoints=2 * n,
                            model=model,
                            convention=conv,
                            a_max=a,
                            time_s=float(t),
                            energy_J=float(e),
                            kinetic_J=float(k),
                        )
                    )
    for r in rows:
        r["time_margin_s"] = T_MAX - r["time_s"]
        r["energy_margin_J"] = E_MAX - r["energy_J"]
        r["feasible"] = r["time_margin_s"] >= 0 and r["energy_margin_J"] >= 0
    return rows


def thresholds():
    speeds = np.arange(8, 61) / 4.0  # 2.00 ... 15.00 m/s, step 0.25
    accels = np.arange(5, 401) / 10.0  # 0.5 ... 40.0 m/s^2, step 0.1
    S, A = np.meshgrid(speeds, accels, indexing="ij")
    out = []
    for n in (12, 10):
        for model in ("constant", "rotary"):
            for conv in ("added", "overlapped"):
                t, e, _ = mission(n, S, A, model, conv)
                ok = (t <= T_MAX + 1e-12) & (e <= E_MAX + 1e-9)
                col = ok.any(axis=0)
                a_min = float(accels[col.argmax()]) if col.any() else None
                i6 = int(np.argmin(abs(speeds - 6.0)))
                a6 = float(accels[ok[i6].argmax()]) if ok[i6].any() else None
                v_at = speeds[ok[:, col.argmax()]] if col.any() else []
                out.append(
                    dict(
                        n=n,
                        waypoints=2 * n,
                        model=model,
                        convention=conv,
                        a_min_any_speed=a_min,
                        speeds_at_a_min=(f"{v_at.min():.2f}-{v_at.max():.2f}" if len(v_at) else ""),
                        a_min_at_6_m_s=a6,
                        feasible_grid_points=int(ok.sum()),
                        grid_points=ok.size,
                    )
                )
    return out


def write(path, rows):
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)


if __name__ == "__main__":
    from src.paths import PROOFS as outdir

    rows = table_rows()
    write(f"{outdir}/accel_missions.csv", rows)
    th = thresholds()
    write(f"{outdir}/accel_thresholds.csv", th)
    for r in th:
        print(r)
