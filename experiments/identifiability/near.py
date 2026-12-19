"""Check the radial SPEB pole by projecting out both nuisance terms with whitened QR."""

import numpy as np
from src.bayesian.path_loss import C, precision
from src.channel.model import gradients, ring, save_csv
from src.geometry.radial import H
from src.paths import IDENTIFICATION as OUT

from experiments.identifiability.slope import designs


def main():
    q = designs()["ring"]
    n = len(q)
    r = np.linalg.norm(q[0])
    B = H * H + r * r
    cov = precision(q)[1]
    lam = np.fft.fft(cov[0]).real[2]
    limit = np.sqrt(8 * lam / n) * B**2 / (C.A * r * r)
    L = np.linalg.cholesky(cov)
    rows = []
    for t in [1.0, 0.25, 0.1, 0.02, 0.01, 0.005]:
        vals = []
        for u in ring(72, t):
            g = gradients(q, u, H, C)
            z = np.log1p((t * t - 2 * q @ u) / B) / t
            U, _ = np.linalg.qr(np.linalg.solve(L, np.column_stack([np.ones(n), z])))
            V = np.linalg.solve(L, g)
            W = V - U @ (U.T @ V)
            vals.append(t * np.sqrt(np.trace(np.linalg.inv(W.T @ W))))
        rows.append(
            dict(
                offset=t,
                minimum=min(vals),
                maximum=max(vals),
                theory=limit,
                max_relative_error=max(abs(np.array(vals) / limit - 1)),
            )
        )
        print(rows[-1])
    assert rows[-1]["max_relative_error"] < 1.0e-5
    save_csv(OUT / "pole.csv", rows)


if __name__ == "__main__":
    main()
