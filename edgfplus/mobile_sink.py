"""Objective 5: mobile sink data collection.

Every ``cfg.rp_epoch`` rounds the current cluster heads are handed to
MOPSO-RPS, which picks the rendezvous points (RPs); the improved ACO then plans
the sink's closed tour from ``cfg.sink_start`` over the RPs. RPs are stored by
cluster id, so if a cluster's head rotates between epochs the RP role moves
with it.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .config import ScenarioConfig
from .mopso_rps import RPProblem, mopso_rps
from .aco import aco_tour


@dataclass
class CollectionPlan:
    rp_clusters: list          # cluster ids acting as RPs
    assignment: dict           # cluster id -> RP cluster id
    tour: list                 # RP cluster ids in visiting order
    tour_length: float         # metres, at planning time
    objectives: np.ndarray     # MOPSO objectives [T, O = -#RPs, dl] of the chosen solution
    energy: float              # estimated forwarding energy per round (J)
    rp_energy: dict = None     # energy of each RP head when the plan was made
    solution: object = None    # full RPSolution (Pareto archive, inertia weights)
    tour_history: list = None  # ACO best length per iteration

    def latency(self, P, active, cfg: ScenarioConfig) -> float:
        """Seconds for one collection tour using the RPs' current head positions."""
        pts = [np.asarray(cfg.sink_start, float)]
        for c in self.tour:
            if c in active:
                pts.append(P[active[c][0]])
        pts = np.array(pts)
        if len(pts) < 2:
            return 0.0
        L = float(np.linalg.norm(np.diff(np.vstack([pts, pts[:1]]), axis=0), axis=1).sum())
        return L / cfg.sink_speed + (len(pts) - 1) * cfg.sink_sojourn


def needs_replan(plan: "CollectionPlan", active: dict, energy: np.ndarray, cfg: ScenarioConfig) -> bool:
    """On-demand RP re-selection (MOPSO-RPS Sec. 4.4): an RP head is weak or has changed."""
    if plan is None or plan.rp_energy is None:
        return True
    for c in plan.rp_clusters:
        if c not in active:
            return True
        h = active[c][0]
        e0 = plan.rp_energy.get(c)
        if e0 is None:
            return True
        # the RP role follows its cluster's head, so a rotated head is not a reason by itself;
        # re-plan when the current RP head has fallen below rp_reselect x the energy at planning
        if energy[h] < cfg.rp_reselect * e0[1]:
            return True
    return False


def plan_collection(P, active: dict, effective: np.ndarray, cfg: ScenarioConfig,
                    seed: int | None = None, energy: np.ndarray | None = None) -> CollectionPlan | None:
    """Choose RPs with MOPSO-RPS and plan the sink tour with ACO."""
    if not active:
        return None
    cids = list(active.keys())
    heads = np.array([active[c][0] for c in cids])
    K = cfg.radio.packet_bits
    loads = np.array([cfg.aggregation_ratio * effective[active[c][1]].sum() * K for c in cids])
    problem = RPProblem(P[heads], loads, np.asarray(cfg.sink_start, float),
                        cfg.radio_range, cfg.max_rp_hops, cfg.sink_speed,
                        cfg.sink_sojourn, cfg.rp_buffer * K, cfg.radio)
    sol = mopso_rps(problem, n_particles=cfg.mopso_particles, iters=cfg.mopso_iters,
                    seed=cfg.seed if seed is None else seed)
    rp_ids = [cids[i] for i in sol.rps]
    near, _ = problem.assign(sol.rps)
    assignment = {cids[i]: rp_ids[near[i]] for i in range(len(cids))}
    pts = np.vstack([np.asarray(cfg.sink_start, float), P[heads[sol.rps]]])
    tour = aco_tour(pts, iters=60, seed=cfg.seed if seed is None else seed)
    order = [rp_ids[i - 1] for i in tour.order[1:]]
    rp_energy = None
    if energy is not None:
        rp_energy = {c: (active[c][0], float(energy[active[c][0]])) for c in rp_ids}
    return CollectionPlan(rp_ids, assignment, order, tour.length, sol.objectives, sol.energy,
                          rp_energy, sol, tour.history)
