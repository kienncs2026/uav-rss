"""Numerical checks on nonuniform circle angles, counts and nuisance projections."""

import numpy as np
from src.bayesian.path_loss import C
from src.channel.model import gradients, save_csv, shadow
from src.geometry.radial import H
from src.paths import IDENTIFICATION as OUT


def main():
    rng = np.random.default_rng(51723)
    rows = []
    for n in [5, 6, 9, 12, 24]:
        r = 11.0
        t = 1.0e-5
        phi = 2 * np.pi * (np.arange(n) + rng.uniform(-0.23, 0.23, n)) / n
        q = r * np.column_stack((np.cos(phi), np.sin(phi)))
        counts = rng.integers(1, 5, n)
        L = np.linalg.cholesky(shadow(q, C) + np.diag(C.w**2 / counts))
        B = r * r + H * H
        for ang in np.arange(72) * np.pi / 36:
            e = np.array([np.cos(ang), np.sin(ang)])
            u = t * e
            cos = np.cos(phi - ang)
            W = np.linalg.inv(L)

            def residual(D, y):
                U, _ = np.linalg.qr(W @ D)
                return W @ y - U @ (U.T @ (W @ y))

            z = np.log1p((t * t - 2 * q @ u) / B) / t
            V = residual(np.column_stack([np.ones(n), z]), gradients(q, u, H, C))
            # Evaluate the inverse trace from singular values to avoid squaring
            # the condition number in the nearly singular normal equations.
            observed = t * np.linalg.norm(1 / np.linalg.svd(V, compute_uv=False))
            w = residual(
                np.column_stack([np.ones(n), cos, np.sin(phi - ang)]), np.cos(2 * (phi - ang))
            )
            theory = 2 * B * B / (C.A * r * r * np.linalg.norm(w))
            err = abs(observed / theory - 1)
            rows.append(
                dict(
                    n=n,
                    bearing=ang,
                    offset=t,
                    observed=observed,
                    predicted=theory,
                    relative_error=err,
                )
            )
    print(
        "Nonuniform cases",
        len(rows),
        "maximum relative error",
        max(x["relative_error"] for x in rows),
    )
    assert max(x["relative_error"] for x in rows) < 1.0e-4
    save_csv(OUT / "irregular.csv", rows)


if __name__ == "__main__":
    main()
