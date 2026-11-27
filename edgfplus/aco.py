"""Objective 5b: mobile sink tour planning with an improved Ant Colony Optimisation.

Improvements over basic Ant System (Dorigo et al., IEEE CIM 2006):
  * heuristic of the improved ACO in MOPSO-RPS (Mehto et al., JNCA 2021, Eq. 16):
        eta_ij = 1 / (dis(i, j) + dis(j, b0))
    which favours next stops that also keep the sink close to its start b0
  * MAX-MIN pheromone bounds [tau_min, tau_max] to avoid early stagnation
  * only the best-so-far ant deposits pheromone (elitist update)
  * 2-opt local search on every iteration's best tour
  * pheromone initialised to tau_max from a nearest-neighbour tour

The tour is closed and always starts at node 0 (the sink's start position).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .mopso_rps import two_opt, tour_length


@dataclass
class TourResult:
    order: list           # indices into the input points, starting with 0
    length: float         # metres
    history: list         # best length after each iteration


def nearest_neighbour_tour(D: np.ndarray) -> list:
    m = len(D)
    tour = [0]
    left = set(range(1, m))
    while left:
        nxt = min(left, key=lambda j: D[tour[-1], j])
        tour.append(nxt)
        left.remove(nxt)
    return tour


def aco_tour(points: np.ndarray, n_ants: int | None = None, iters: int = 100,
             alpha: float = 1.0, beta: float = 3.0, rho: float = 0.1,
             seed: int = 0, heuristic: str = "mopso", local_search: bool = True,
             warm_start: bool = True) -> TourResult:
    """Plan a short closed tour over ``points`` (row 0 = sink start).

    ``heuristic="mopso"`` uses eta_ij = 1/(d_ij + d_j0) (MOPSO-RPS Eq. 16);
    ``heuristic="distance"`` uses the classic eta_ij = 1/d_ij.
    """
    m = len(points)
    if m <= 3:
        order = list(range(m))
        D = np.linalg.norm(points[:, None] - points[None], axis=2)
        return TourResult(order, tour_length(order, D) if m > 1 else 0.0, [])
    rng = np.random.default_rng(seed)
    D = np.linalg.norm(points[:, None] - points[None], axis=2)
    if heuristic == "mopso":
        eta = 1.0 / (D + D[:, :1].T + np.eye(m) + 1e-9)   # dis(i,j) + dis(j,b0)
    else:
        eta = 1.0 / (D + np.eye(m) + 1e-9)
    n_ants = n_ants or m
    best = nearest_neighbour_tour(D)
    if warm_start and local_search:
        best = two_opt(best, D)
    best_len = tour_length(best, D) if warm_start else np.inf
    if not warm_start:
        best_len_init = tour_length(best, D)
    tau_max = 1.0 / (rho * (best_len if np.isfinite(best_len) else best_len_init))
    tau_min = tau_max / (2.0 * m)
    tau = np.full((m, m), tau_max)
    history = []
    for _ in range(iters):
        it_best, it_len = None, np.inf
        for _a in range(n_ants):
            tour = [0]
            visited = np.zeros(m, dtype=bool)
            visited[0] = True
            for _s in range(m - 1):
                i = tour[-1]
                w = (tau[i] ** alpha) * (eta[i] ** beta)
                w[visited] = 0.0
                j = int(rng.choice(m, p=w / w.sum()))
                tour.append(j)
                visited[j] = True
            L = tour_length(tour, D)
            if L < it_len:
                it_best, it_len = tour, L
        if local_search:
            it_best = two_opt(it_best, D)
            it_len = tour_length(it_best, D)
        if it_len < best_len - 1e-9:
            best, best_len = it_best, it_len
            tau_max = 1.0 / (rho * (best_len if np.isfinite(best_len) else best_len_init))
            tau_min = tau_max / (2.0 * m)
        tau *= (1 - rho)
        for k in range(m):
            a, b = best[k], best[(k + 1) % m]
            tau[a, b] += 1.0 / best_len
            tau[b, a] += 1.0 / best_len
        np.clip(tau, tau_min, tau_max, out=tau)
        history.append(best_len)
    return TourResult(best, best_len, history)
