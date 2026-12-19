"""Equal-length 20-packet geometries and an independent posterior quadrature check."""

import numpy as np
from scipy.spatial.distance import cdist
from scipy.special import logsumexp, roots_legendre, softmax
from src.bayesian.path_loss import HI, LO, C
from src.channel.model import ring as make_ring
from src.geometry.radial import H

from experiments.bayesian import bayes as b


def geometry():
    n = 10
    pair = np.vstack([make_ring(n, 8.0), make_ring(n, 16.0)[::-1]])
    L = b.length(pair)
    radius = L / (2 + 38 * np.sin(np.pi / 20))
    ring = make_ring(20, radius)
    np.testing.assert_allclose(
        [b.length(ring), 8 * (4 + 54 * np.sin(np.pi / 10))], L, rtol=0, atol=1e-10
    )
    assert radius < 24 and len(pair) == len(ring) == 20
    assert H == 8 and (C.dc, C.s, C.w) == (4, 3, 2)
    return pair, ring, radius, L


def direct(q, z, sd):
    # Independent posterior integration on the full position grid for a few draws.
    # Difference coordinates remove the power intercept. No analytic slope CDF.
    n = len(q)
    A = np.eye(n)[:-1] - np.eye(n)[-1]
    cov = 9 * np.exp(-cdist(q, q) / 4) + 4 * np.eye(n)
    V = np.linalg.inv(A @ cov @ A.T)
    axis = np.linspace(-4 * sd, 4 * sd, 41)
    pos = np.stack(np.meshgrid(axis, axis), axis=-1).reshape(-1, 2)
    f = (-5 * np.log10(64 + cdist(pos, q, "sqeuclidean"))) @ A.T
    x, w = roots_legendre(96)
    alpha = (LO + HI + (HI - LO) * x) / 2
    ys = z @ A.T
    quad = logsumexp(
        np.log(w / 2)
        + ((ys @ V @ f.T)[:, :, None] * alpha)
        - 0.5 * ((f @ V * f).sum(1)[None, :, None] * alpha**2),
        axis=2,
    )
    return softmax(quad - 0.5 * (pos**2).sum(1) / sd**2, axis=1) @ pos
