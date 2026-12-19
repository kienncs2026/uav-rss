"""Draw RSS samples and compute held-out squared loss on a common position grid."""

import numpy as np
from src.geometry.radial import ELL, covariance, grid_est, rss

TRAIN, TEST = 768, 4096


def sample(q, truth, z):
    return -40.0 + rss(q, truth) + z @ np.linalg.cholesky(covariance(q, ELL)).T


def loss(q, truth, sd, y):
    return np.sum((grid_est(q, sd, y) - truth) ** 2, axis=1)
