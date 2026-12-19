"""Held-out selection test for Table V. Freeze the winners of Table IV before testing."""

import numpy as np
import pandas as pd
from experiments.radial_design.paired import pools
from experiments.radial_design.paired import route as flight_order
from numpy.polynomial.hermite import hermgauss
from scipy.spatial.distance import cdist
from scipy.special import softmax
from src.geometry.radial import budget
from src.paths import PAPER as DATA
from src.paths import RADIAL

A = 22 / np.log(10)
H = 8.0
SIGMAS = [1, 2, 4, 8]
SEEDS = [20262301, 20262302, 20262303, 20262304]


def geometry(route):
    # Keep the same vertex order in both RMSE experiments, including the return arc.
    n, r, t = route
    return flight_order(n, r, t or r)


def cost(route):
    _, time, energy = budget(geometry(route))
    assert time <= 92 and energy <= 14200
    return time, energy


def candidates():
    pool = pools()
    return [[(n, r, 0.0) for n, r, _ in pool["one"]], pool["two"]]


def pperp(q):
    P = np.linalg.inv(9 * np.exp(-cdist(q, q) / 4) + 4 * np.eye(len(q)))
    a = P.sum(axis=1)
    return P - np.outer(a, a) / a.sum()


def J(q, P, u):
    v = q[None, :, :] - u[:, None, :]
    G = A * v / (H * H + (v * v).sum(-1))[..., None]
    return np.einsum("uni,nm,umj->uij", G, P, G, optimize=True)


def quad(sigma, n):
    z, w = hermgauss(n)
    a, b = np.meshgrid(z, z)
    return np.column_stack((a.ravel(), b.ravel())) * np.sqrt(2) * sigma, np.outer(
        w, w
    ).ravel() / np.pi


def scores(q, P, sigma, n):
    u, w = quad(sigma, n)
    Jbar = np.einsum("u,uij->ij", w, J(q, P, u))
    return np.trace(np.linalg.inv(Jbar + np.eye(2) / sigma**2))


def posterior(q, P, y, sigma, gridn=61, extent=4):
    axis = np.linspace(-extent * sigma, extent * sigma, gridn)
    x, z = np.meshgrid(axis, axis)
    u = np.column_stack((x.ravel(), z.ravel()))
    m = -A / 2 * np.log(H * H + cdist(u, q, "sqeuclidean"))
    mp = m @ P
    shift = -0.5 * (mp * m).sum(1) - (u * u).sum(1) / (2 * sigma * sigma)
    out = []
    for k in range(0, len(y), 128):
        weights = softmax(y[k : k + 128] @ mp.T + shift, axis=1)
        out.append(weights @ u)
    return np.vstack(out)


def main():
    pools = candidates()
    old = pd.read_csv(RADIAL / "matched.csv").set_index("sd")
    rows = []
    picks = []
    trials = {}
    boot = []
    diffs = []
    sens = []
    for sigma in SIGMAS:
        selected = []
        for family, pool in zip(["single", "dual"], pools):
            qs = [geometry(r) for r in pool]
            ps = [pperp(q) for q in qs]
            loc = np.array(
                [np.trace(np.linalg.inv(J(q, p, np.zeros((1, 2)))[0])) for q, p in zip(qs, ps)]
            )
            b21 = np.array([scores(q, p, sigma, 21) for q, p in zip(qs, ps)])
            b41 = np.array([scores(q, p, sigma, 41) for q, p in zip(qs, ps)])
            rr = old.loc[sigma]
            prev = (
                (int(rr.one_n), rr.one_inner, 0.0)
                if family == "single"
                else (int(rr.two_n), rr.two_inner, rr.two_outer)
            )
            assert prev in pool
            # previously selected route is evaluated unchanged, not reselected on new errors
            for method, r in [
                ("local", pool[loc.argmin()]),
                ("bayes", pool[b41.argmin()]),
                ("rmse", prev),
            ]:
                q = geometry(r)
                p = pperp(q)
                t, e = cost(r)
                selected.append((family, method, r, q, p))
                picks.append(
                    dict(
                        sigma=sigma,
                        family=family,
                        method=method,
                        N=r[0],
                        r1=r[1],
                        r2=r[2],
                        time_s=t,
                        energy_J=e,
                        SPEB=np.trace(np.linalg.inv(J(q, p, np.zeros((1, 2)))[0])),
                        BCRB=scores(q, p, sigma, 41),
                        gh21_same_choice=pool[b21.argmin()] == pool[b41.argmin()],
                    )
                )
        # union, common noise at identical waypoints
        Q, inv = np.unique(
            np.round(np.vstack([x[3] for x in selected]), 10), axis=0, return_inverse=True
        )
        offsets = np.cumsum([0] + [len(x[3]) for x in selected])
        L = np.linalg.cholesky(9 * np.exp(-cdist(Q, Q) / 4) + 4 * np.eye(len(Q)))
        errs = []
        small = []
        for seed in SEEDS:
            rng = np.random.default_rng(np.random.SeedSequence([seed, sigma]))
            u = rng.normal(0, sigma, (1024, 2))
            y = (
                -A / 2 * np.log(H * H + cdist(u, Q, "sqeuclidean"))
                + rng.normal(size=(1024, len(Q))) @ L.T
            )
            E = []
            for i, (f, m, r, q, p) in enumerate(selected):
                yy = y[:, inv[offsets[i] : offsets[i + 1]]]
                est = posterior(q, p, yy, sigma)
                e = ((est - u) ** 2).sum(1)
                E.append(e)
                rows.append(
                    dict(sigma=sigma, seed=seed, family=f, method=m, RMSE=np.sqrt(e.mean()))
                )
                if seed == SEEDS[0]:
                    fine = posterior(q, p, yy[:128], sigma, 151, 5)
                    sens.append(
                        dict(
                            sigma=sigma,
                            family=f,
                            method=m,
                            grid_delta_rmse=np.sqrt(np.mean(np.sum((fine - u[:128]) ** 2, axis=1)))
                            - np.sqrt(e[:128].mean()),
                        )
                    )
            errs.append(np.array(E).T)
            small.append(np.array(E).T[:512])
        E = np.vstack(errs)
        S = np.vstack(small)
        trials[f"sigma{sigma}"] = E
        # fixed 4 contrasts per sigma: Bayesian vs local separately and dual-single under Bayes and prior RMSE selection
        pairs = [
            (1, 0, "bayes-local single"),
            (4, 3, "bayes-local dual"),
            (4, 1, "dual-single bayes"),
            (5, 2, "dual-single rmse"),
        ]
        rm = np.sqrt(E.mean(0))
        sr = np.sqrt(S.mean(0))
        rng = np.random.default_rng(20262390 + sigma)
        B = []
        for k in range(50):
            ix = rng.integers(0, len(E), (100, len(E)))
            r = np.sqrt(E[ix].mean(1))
            B.append(np.column_stack([r[:, i] - r[:, j] for i, j, _ in pairs]))
        b = np.vstack(B)
        boot.append(b)
        for l, (i, j, name) in enumerate(pairs):
            diffs.append(
                dict(
                    sigma=sigma,
                    contrast=name,
                    delta=rm[i] - rm[j],
                    delta_2048=sr[i] - sr[j],
                    boot_sd=b[:, l].std(ddof=1),
                )
            )
        print("sigma", sigma, "RMSE", rm, flush=True)
    B = np.hstack(boot)
    d = pd.DataFrame(diffs)
    q = np.quantile(
        np.max(np.abs((B - d.delta.to_numpy()) / np.maximum(d.boot_sd.to_numpy(), 1e-14)), axis=1),
        0.95,
    )
    d["lo"] = d.delta - q * d.boot_sd
    d["hi"] = d.delta + q * d.boot_sd
    d["critical"] = q
    pd.DataFrame(picks).to_csv(DATA / "bayes_routes.csv", index=False)
    pd.DataFrame(rows).to_csv(DATA / "bayes_seed_rmse.csv", index=False)
    d.to_csv(DATA / "bayes_contrasts.csv", index=False)
    pd.DataFrame(sens).to_csv(DATA / "bayes_grid_check.csv", index=False)
    np.savez_compressed(DATA / "bayes_trial_errors.npz", **trials)
    print(d.to_string(index=False))


if __name__ == "__main__":
    main()
