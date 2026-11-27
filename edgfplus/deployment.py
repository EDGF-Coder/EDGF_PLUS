"""Objective 1: stochastic node deployment with statistical validation.

* ``mt_deploy``          - seeded Mersenne Twister (MT19937) uniform deployment
* ``relocate_isolated``  - moves every node with no neighbour within range R
* ``randomness_tests``   - KS, chi-square, lag-1 autocorrelation and 2-D chi-square
* ``edgf_lcg`` / ``edgf_grid`` - re-implementation of the EDGF baseline
  (Sah et al., Computer Communications 180, 2021) used for comparison
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import stats

# ---------------------------------------------------------------- generators


def mt_rng(seed: int) -> np.random.Generator:
    """A NumPy Generator backed by the Mersenne Twister bit generator."""
    return np.random.Generator(np.random.MT19937(seed))


def mt_deploy(n: int, seed: int, area: float = 100.0) -> np.ndarray:
    """Uniform deployment of ``n`` nodes in [0, area]^2 using MT19937.

    Returns an (n, 2) array of x, y coordinates in metres.
    """
    return mt_rng(seed).uniform(0.0, area, size=(n, 2))


# EDGF picks its LCG constants from a table. The paper gives a ~ 3.359886 and
# c ~ 1.902161 but not the full table, so common mathematical constants that
# include these two values are used here.
EDGF_CONSTANTS = [3.359886, 1.902161, 2.718281, 3.141592, 1.618033, 1.414213,
                  1.732050, 2.236067, 0.577215, 2.502907, 4.669201, 1.202056]


def edgf_lcg(n: int, seed: int, area: float = 100.0) -> np.ndarray:
    """EDGF Algorithm 1: X_n = (a X_{n-1} + c) mod m, Y_n = (a Y_{n-1} + a) mod m."""
    L = len(EDGF_CONSTANTS)
    a = EDGF_CONSTANTS[seed % L]
    c = EDGF_CONSTANTS[(seed + L // 2) % L]
    x = np.empty(n)
    y = np.empty(n)
    xp = float(seed % area)
    yp = float((seed * 7) % area)
    for i in range(n):
        xp = (a * xp + c) % area
        yp = (a * yp + a) % area
        x[i], y[i] = xp, yp
    return np.column_stack([x, y])


def edgf_grid(n: int, seed: int, area: float = 100.0) -> np.ndarray:
    """EDGF Algorithm 2: generate one quadrant and copy it to the other three."""
    q = edgf_lcg(n // 4, seed, area / 2)
    half = area / 2
    offsets = [(0, 0), (half, half), (half, 0), (0, half)]
    return np.vstack([q + np.array(o) for o in offsets])


GENERATORS = {"mt": mt_deploy, "edgf_lcg": edgf_lcg, "edgf_grid": edgf_grid}

# ---------------------------------------------------------------- connectivity


def distance_matrix(P: np.ndarray) -> np.ndarray:
    """Pairwise Euclidean distances, shape (n, n)."""
    return np.linalg.norm(P[:, None, :] - P[None, :, :], axis=2)


def degrees(P: np.ndarray, radio_range: float = 50.0) -> np.ndarray:
    """Number of neighbours of each node within ``radio_range``."""
    return (distance_matrix(P) <= radio_range).sum(axis=1) - 1


def relocate_isolated(P: np.ndarray, seed: int, radio_range: float = 50.0,
                      area: float = 100.0, max_iter: int = 1000):
    """Move every degree-0 node next to a random other node until none remain.

    Each isolated node is placed at a random point within 0.9 R of a randomly
    chosen anchor node, clipped to the field. Returns (new_positions, moves).
    """
    rng = mt_rng(seed + 99991)
    P = P.copy()
    moved = 0
    for _ in range(max_iter):
        iso = np.where(degrees(P, radio_range) == 0)[0]
        if len(iso) == 0:
            break
        for i in iso:
            anchor = P[rng.choice(np.delete(np.arange(len(P)), i))]
            ang = rng.uniform(0, 2 * np.pi)
            rad = rng.uniform(0, radio_range * 0.9)
            P[i] = np.clip(anchor + rad * np.array([np.cos(ang), np.sin(ang)]), 0, area)
            moved += 1
    return P, moved


def is_connected(P: np.ndarray, radio_range: float = 50.0) -> bool:
    """True if the communication graph is a single connected component."""
    A = distance_matrix(P) <= radio_range
    seen = {0}
    stack = [0]
    while stack:
        u = stack.pop()
        for v in np.where(A[u])[0]:
            if v not in seen:
                seen.add(int(v))
                stack.append(int(v))
    return len(seen) == len(P)

# ---------------------------------------------------------------- statistics


def randomness_tests(P: np.ndarray, area: float = 100.0, bins: int = 10, lag: int = 1) -> dict:
    """Uniformity and independence tests on a deployment.

    Returns p-values for: KS against U(0, area) on each axis, chi-square over
    ``bins`` equal bins on each axis, lag-``lag`` autocorrelation Z test on each
    axis, and a 2-D chi-square over a 5 x 5 grid.
    """
    out = {}
    for k, ax in enumerate("xy"):
        u = P[:, k] / area
        out[f"ks_{ax}"] = stats.kstest(u, "uniform").pvalue
        f, _ = np.histogram(u, bins=bins, range=(0, 1))
        out[f"chi_{ax}"] = stats.chisquare(f).pvalue
        n = len(u)
        rho = np.corrcoef(u[:-lag], u[lag:])[0, 1]
        z = rho * np.sqrt(n - lag)
        out[f"ac_{ax}"] = 2 * (1 - stats.norm.cdf(abs(z)))
    H, _, _ = np.histogram2d(P[:, 0], P[:, 1], bins=5, range=[[0, area], [0, area]])
    out["chi2d"] = stats.chisquare(H.ravel()).pvalue
    return out


def passes(tests: dict, alpha: float = 0.05) -> dict:
    """Pass/fail per test family (both axes must pass for 1-D tests)."""
    return {
        "ks": min(tests["ks_x"], tests["ks_y"]) > alpha,
        "chi": min(tests["chi_x"], tests["chi_y"]) > alpha,
        "ac": min(tests["ac_x"], tests["ac_y"]) > alpha,
        "chi2d": tests["chi2d"] > alpha,
    }


@dataclass
class Deployment:
    positions: np.ndarray
    moved: int
    tests: dict
    connected: bool


def deploy(n: int, seed: int, area: float = 100.0, radio_range: float = 50.0,
           generator: str = "mt") -> Deployment:
    """Full Objective-1 pipeline: generate, relocate isolated nodes, test."""
    P = GENERATORS[generator](n, seed, area)
    P, moved = relocate_isolated(P, seed, radio_range, area)
    return Deployment(P, moved, randomness_tests(P, area), is_connected(P, radio_range))
