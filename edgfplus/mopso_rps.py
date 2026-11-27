"""Objective 5a: rendezvous point (RP) selection with MOPSO-RPS.

Follows Mehto, Tapaswi and Pattanaik, "Multi-objective particle swarm
optimization based rendezvous point selection for the energy and delay
efficient networked wireless sensor data acquisition", JNCA 195 (2021) 103234.

Candidates
    The current cluster heads (CHs). In MOPSO-RPS the candidates are the
    forwarding nodes of a directed spanning tree; in EDGF+ the elected CHs
    already aggregate their members' data, so they play that role.

Objectives (all minimised), paper Eqs. (1)-(3)
    T  = tour length / v (+ sojourn time per RP)      data acquisition latency
    O  = -|P|                                        negative number of RPs
                                                     (more RPs -> less multi-hop)
    dl = std. deviation of the data load of the RPs   load balance

Constraints, paper Eqs. (4)-(6)
    (4) the data an RP collects in one round must fit in its buffer
    (5)/(6) every CH must reach its RP within ``max_hops`` radio hops

Particle encoding and Sequence Position Vector (SPV)
    Position Y in [0, 4]^(K+1) and velocity V in [-4, 4]^(K+1), as in the paper
    (Table 8). Y[0] is the "dimension gene" giving the number of RPs,
    k = 1 + floor(Y[0] / 4 * K); Y[1:] are keys that SPV sorts in ascending
    order, and the first k candidates of that order become the RPs. This
    realises the paper's variable-dimension particles inside a fixed-length
    vector so the usual PSO update rule (paper Eqs. 11-12) applies unchanged.

Valid Particle Generator (VPG)
    A decoded RP set that breaks a constraint is repaired: the CH with the
    largest hop excess (or the farthest member of an overflowing RP) is added
    as an RP until the set is valid, and the particle's genes are rewritten so
    it decodes to the repaired set (the paper's VPG likewise turns invalid
    particles into valid ones by swapping positions).

Inertia weight tuner, paper Eq. (10)
    w_r = w_max - ((w_max - |log(((1/NFV) * phi + w_{r-1} * psi) / 2)|) / r_max) * r
    with phi = 0.6, psi = 0.2; NFV is the swarm's normalised fitness value.

Leader (gbest) selection by roulette wheel over the external archive of
non-dominated solutions (less crowded solutions are favoured); the archive
is truncated by crowding distance. The returned solution is the archive
member closest to the ideal point after min-max normalisation.
"""
from __future__ import annotations

from dataclasses import dataclass, field
import math

import numpy as np

from .energy import tx_energy, rx_energy
from .config import RadioModel

Y_MIN, Y_MAX = 0.0, 4.0
V_MIN, V_MAX = -4.0, 4.0


# ---------------------------------------------------------------- tour helpers

def tour_length(tour, D) -> float:
    return float(sum(D[tour[i], tour[(i + 1) % len(tour)]] for i in range(len(tour))))


def two_opt(tour, D, max_passes: int = 50):
    """2-opt improvement on a closed tour (node 0 stays first), vectorised over j."""
    tour = np.asarray(tour)
    m = len(tour)
    if m < 4:
        return tour.tolist()
    for _ in range(max_passes):
        improved = False
        for i in range(1, m - 1):
            a, b = tour[i - 1], tour[i]
            j = np.arange(i + 1, m)
            c, d = tour[j], tour[(j + 1) % m]
            delta = D[a, c] + D[b, d] - D[a, b] - D[c, d]
            k = int(np.argmin(delta))
            if delta[k] < -1e-9:
                jj = j[k]
                tour[i:jj + 1] = tour[i:jj + 1][::-1]
                improved = True
        if not improved:
            break
    return tour.tolist()


def nn_two_opt_length(points: np.ndarray) -> float:
    """Closed-tour length by nearest neighbour + 2-opt (fast estimate inside the optimiser)."""
    m = len(points)
    if m <= 1:
        return 0.0
    D = np.linalg.norm(points[:, None] - points[None], axis=2)
    tour = [0]
    left = set(range(1, m))
    while left:
        nxt = min(left, key=lambda j: D[tour[-1], j])
        tour.append(nxt)
        left.remove(nxt)
    return tour_length(two_opt(tour, D), D)


# ---------------------------------------------------------------- problem


@dataclass
class RPProblem:
    positions: np.ndarray        # (K, 2) candidate (CH) positions
    loads: np.ndarray            # (K,) bits per round each CH forwards
    sink_start: np.ndarray       # (2,) where the sink starts and ends its tour
    radio_range: float = 50.0
    max_hops: int = 3
    speed: float = 5.0
    sojourn: float = 2.0
    rp_buffer_bits: float = math.inf   # Eq. (4) buffer capacity of an RP per round
    radio: RadioModel = field(default_factory=RadioModel)

    @property
    def K(self) -> int:
        return len(self.positions)

    # --- encoding
    def decode(self, y: np.ndarray) -> np.ndarray:
        """SPV decoding: particle -> sorted array of selected candidate indices."""
        frac = np.clip((y[0] - Y_MIN) / (Y_MAX - Y_MIN), 0, 1 - 1e-12)
        k = min(self.K, 1 + int(frac * self.K))
        order = np.argsort(y[1:], kind="stable")
        return np.sort(order[:k])

    def encode(self, y: np.ndarray, rps: np.ndarray) -> np.ndarray:
        """Rewrite genes so that ``decode`` returns exactly ``rps`` (used by the VPG)."""
        y = y.copy()
        k = len(rps)
        y[0] = Y_MIN + (k - 0.5) / self.K * (Y_MAX - Y_MIN)
        keys = y[1:]
        sel = np.zeros(self.K, bool)
        sel[rps] = True
        lo_other = keys[~sel].min() if (~sel).any() else Y_MAX
        hi_sel = keys[sel].max() if sel.any() else Y_MIN
        if hi_sel >= lo_other:   # push selected keys below every unselected key
            keys[sel] = np.clip(keys[sel] - (hi_sel - lo_other) - 1e-3, Y_MIN - 1, Y_MAX)
        y[1:] = keys
        return y

    # --- assignment and constraints
    def assign(self, rps: np.ndarray):
        """Index (into rps) of the nearest RP for every candidate, and that distance."""
        d = np.linalg.norm(self.positions[:, None] - self.positions[rps][None], axis=2)
        return np.argmin(d, axis=1), d.min(axis=1)

    def _hops(self, rps, dist):
        hops = np.maximum(1, np.ceil(dist / self.radio_range))
        hops[rps] = 0
        return hops

    def violations(self, rps: np.ndarray):
        near, dist = self.assign(rps)
        hops = self._hops(rps, dist)
        hop_excess = np.maximum(hops - self.max_hops, 0)
        rp_load = np.bincount(near, weights=self.loads, minlength=len(rps))
        overflow = np.maximum(rp_load - self.rp_buffer_bits, 0) if np.isfinite(self.rp_buffer_bits) else np.zeros(len(rps))
        return hop_excess, overflow, near, dist

    def repair(self, rps: np.ndarray) -> np.ndarray:
        """Valid Particle Generator: add RPs until constraints (4)-(6) hold."""
        rps = np.array(sorted(set(int(i) for i in rps)))
        for _ in range(self.K):
            hop_excess, overflow, near, dist = self.violations(rps)
            if hop_excess.sum() == 0 and overflow.sum() == 0:
                break
            if hop_excess.sum() > 0:
                new = int(np.argmax(hop_excess * 1e6 + dist))
            else:
                worst = int(np.argmax(overflow))
                members = np.where((near == worst) & ~np.isin(np.arange(self.K), rps))[0]
                if len(members) == 0:
                    break
                new = int(members[np.argmax(dist[members])])
            rps = np.array(sorted(set(rps.tolist()) | {new}))
        return rps

    # --- objectives
    def evaluate(self, rps: np.ndarray):
        """Return (objectives [T, O, dl], forwarding energy J, constraint violation)."""
        hop_excess, overflow, near, dist = self.violations(rps)
        violation = float(hop_excess.sum() + (overflow.sum() / max(self.loads.sum(), 1.0)))
        rp_load = np.bincount(near, weights=self.loads, minlength=len(rps))
        pts = np.vstack([self.sink_start, self.positions[rps]])
        latency = nn_two_opt_length(pts) / self.speed + len(rps) * self.sojourn
        hops = self._hops(rps, dist)
        energy = 0.0
        for i in np.where(hops > 0)[0]:
            h = hops[i]
            energy += h * float(tx_energy(self.loads[i], dist[i] / h, self.radio)) \
                + h * float(rx_energy(self.loads[i], self.radio))
        f = np.array([latency, -float(len(rps)), float(np.std(rp_load))])
        return f, energy, violation


# ---------------------------------------------------------------- MOPSO


def dominates(a, b) -> bool:
    return bool(np.all(a <= b) and np.any(a < b))


def crowding(F: np.ndarray) -> np.ndarray:
    n = len(F)
    if n <= 2:
        return np.full(n, np.inf)
    cd = np.zeros(n)
    for m in range(F.shape[1]):
        o = np.argsort(F[:, m])
        rng = F[o[-1], m] - F[o[0], m]
        cd[o[0]] = cd[o[-1]] = np.inf
        if rng > 0:
            cd[o[1:-1]] += (F[o[2:], m] - F[o[:-2], m]) / rng
    return cd


def inertia_weight(nfv: float, w_prev: float, r: int, r_max: int,
                   w_max: float = 0.9, phi: float = 0.6, psi: float = 0.2) -> float:
    """Adaptive inertia weight, MOPSO-RPS Eq. (10), clipped to [0.1, w_max]."""
    nfv = max(nfv, 1e-6)
    inner = abs(math.log(((1.0 / nfv) * phi + w_prev * psi) / 2.0))
    w = w_max - ((w_max - inner) / r_max) * r
    return float(np.clip(w, 0.1, w_max))


@dataclass
class RPSolution:
    rps: np.ndarray            # selected candidate indices
    objectives: np.ndarray     # [T latency s, O = -#RPs, dl = std of RP load (bits)]
    energy: float              # estimated forwarding energy per round, J
    violation: float
    archive: list              # (rps, objectives) of the final Pareto archive
    w_history: list = field(default_factory=list)


def mopso_rps(problem: RPProblem, n_particles: int = 40, iters: int = 250,
              archive_size: int = 50, c1: float = 2.0, c2: float = 2.0,
              seed: int = 0) -> RPSolution:
    """MOPSO-RPS. Paper defaults are 40 particles and 250 iterations (Table 8)."""
    K = problem.K
    if K == 0:
        raise ValueError("no candidate rendezvous points")
    if K == 1:
        rps = np.array([0])
        f, e, v = problem.evaluate(rps)
        return RPSolution(rps, f, e, v, [(rps, f)])
    rng = np.random.default_rng(seed)
    dim = K + 1
    Y = Y_MIN + (Y_MAX - Y_MIN) * rng.random((n_particles, dim))   # Eq. (8)
    V = V_MIN + (V_MAX - V_MIN) * rng.random((n_particles, dim))   # Eq. (9)

    cache: dict = {}   # RP set -> (repaired set, penalised objectives); particles revisit sets often

    def evaluate_particle(i):
        rps = problem.decode(Y[i])
        key = rps.tobytes()
        if key not in cache:
            fixed = problem.repair(rps)             # VPG
            f, e, viol = problem.evaluate(fixed)
            cache[key] = (fixed, f + 1e6 * viol)
        fixed, f = cache[key]
        if len(fixed) != len(rps) or np.any(fixed != rps):
            Y[i] = problem.encode(Y[i], fixed)
        return f.copy(), fixed

    F = np.zeros((n_particles, 3))
    R = [None] * n_particles
    for i in range(n_particles):
        F[i], R[i] = evaluate_particle(i)
    pbest, pbest_f = Y.copy(), F.copy()
    archive: list = []   # (genes, objectives, rps)

    def add_to_archive(y, f, rps):
        nonlocal archive
        if archive:
            AF = np.array([a[1] for a in archive])
            if np.any(np.all(AF <= f, axis=1) & np.any(AF < f, axis=1)):
                return                                   # f is dominated
            same = np.all(np.abs(AF - f) < 1e-9, axis=1)
            if same.any() and any(np.array_equal(archive[j][2], rps) for j in np.where(same)[0]):
                return                                   # already stored
            keep = ~(np.all(f <= AF, axis=1) & np.any(f < AF, axis=1))
            archive = [a for a, k in zip(archive, keep) if k]
        archive.append((y.copy(), f.copy(), rps.copy()))
        if len(archive) > archive_size:
            archive.pop(int(np.argmin(crowding(np.array([a[1] for a in archive])))))

    for i in range(n_particles):
        add_to_archive(Y[i], F[i], R[i])

    w = 0.9
    w_hist = []
    for r in range(1, iters + 1):
        lo, hi = F.min(axis=0), F.max(axis=0)
        nfv = float(((F - lo) / np.where(hi - lo > 0, hi - lo, 1)).mean()) + 1e-3
        w = inertia_weight(nfv, w, r, iters)
        w_hist.append(w)
        AF = np.array([a[1] for a in archive])
        cd = crowding(AF)
        finite = cd[np.isfinite(cd)]
        cd = np.where(np.isinf(cd), (finite.max() if len(finite) else 1.0) * 2 + 1, cd)
        p = cd / cd.sum() if cd.sum() > 0 else np.full(len(archive), 1 / len(archive))
        leaders = [a[0].copy() for a in archive]   # roulette wheel over the archive
        for i in range(n_particles):
            g = leaders[rng.choice(len(leaders), p=p)]
            d1, d2 = rng.random(dim), rng.random(dim)
            V[i] = np.clip(w * V[i] + c1 * d1 * (pbest[i] - Y[i]) + c2 * d2 * (g - Y[i]), V_MIN, V_MAX)  # Eq. (11)
            Y[i] = np.clip(Y[i] + V[i], Y_MIN, Y_MAX)                                                 # Eq. (12)
            F[i], R[i] = evaluate_particle(i)
            if dominates(F[i], pbest_f[i]) or (not dominates(pbest_f[i], F[i]) and rng.random() < 0.5):
                pbest[i], pbest_f[i] = Y[i].copy(), F[i].copy()
            add_to_archive(Y[i], F[i], R[i])
        if np.allclose(Y, Y[0]):   # termination: all particles at the same position
            break

    AF = np.array([a[1] for a in archive])
    lo, hi = AF.min(axis=0), AF.max(axis=0)
    norm = (AF - lo) / np.where(hi - lo > 0, hi - lo, 1)
    best = int(np.argmin(np.linalg.norm(norm, axis=1)))
    rps = archive[best][2]
    f, e, viol = problem.evaluate(rps)
    return RPSolution(rps, f, e, viol, [(a[2], a[1]) for a in archive], w_hist)
