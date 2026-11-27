"""Objective 4: multi-objective cluster head (CH) selection and rotation.

Fitness of node i in cluster C (each term min-max normalised inside C):

    F_i = w_E * E_i + w_D * (1 - D_i) + w_B * B_i

    E_i : residual energy
    D_i : mean distance to the other members (centrality, lower is better)
    B_i : free buffer space = B_max - effective traffic of node i

Dead nodes get F_i = -inf. Re-election happens when the acting CH falls below
``threshold * E0`` (or below ``threshold * E_at_election`` with the adaptive
trigger), or dies.
"""
from __future__ import annotations

import numpy as np

POLICIES = ("fitness", "energy", "random", "static")


def norm01(v) -> np.ndarray:
    """Min-max scale to [0, 1]; a constant vector maps to all ones."""
    v = np.asarray(v, dtype=float)
    lo, hi = v.min(), v.max()
    return np.ones_like(v) if hi - lo < 1e-12 else (v - lo) / (hi - lo)


def fitness(P: np.ndarray, energy: np.ndarray, effective: np.ndarray, members,
            buffer_size: int = 10, weights=(0.4, 0.4, 0.2)) -> np.ndarray:
    """Fitness of every node in ``members`` (array of node indices)."""
    idx = np.asarray(members)
    sub = P[idx]
    mean_dist = np.linalg.norm(sub[:, None] - sub[None], axis=2).mean(axis=1)
    e_n = norm01(energy[idx])
    d_n = norm01(mean_dist)
    b_n = norm01(buffer_size - effective[idx])
    f = weights[0] * e_n + weights[1] * (1 - d_n) + weights[2] * b_n
    f[energy[idx] <= 0] = -np.inf
    return f


class CHManager:
    """Keeps one cluster head per cluster and applies the rotation policy."""

    def __init__(self, P, labels, initial_energy=2.0, policy="fitness",
                 weights=(0.4, 0.4, 0.2), threshold=0.5, adaptive=False,
                 buffer_size=10, rng=None):
        if policy not in POLICIES:
            raise ValueError(f"policy must be one of {POLICIES}")
        self.P = P
        self.labels = labels
        self.E0 = initial_energy
        self.policy = policy
        self.weights = weights
        self.threshold = threshold
        self.adaptive = adaptive
        self.buffer_size = buffer_size
        self.rng = rng if rng is not None else np.random.default_rng(0)
        self.clusters = {int(c): np.where(labels == c)[0] for c in sorted(set(labels)) if c != -1}
        self.noise = np.where(labels == -1)[0]
        self.heads: dict[int, int] = {}
        self.energy_at_election: dict[int, float] = {}
        self.changes = 0

    def initial_election(self, energy, effective):
        for c, mem in self.clusters.items():
            f = fitness(self.P, energy, effective, mem, self.buffer_size, self.weights)
            self.heads[c] = int(mem[np.argmax(f)])
            self.energy_at_election[c] = float(energy[self.heads[c]])

    def _needs_reelection(self, c, energy) -> bool:
        h = self.heads[c]
        if energy[h] <= 0:
            return True
        if self.policy == "random":
            return True
        if self.policy == "static":
            return False
        base = self.energy_at_election[c] if self.adaptive else self.E0
        return energy[h] < self.threshold * base

    def update(self, energy, effective):
        """Apply the policy for one round. Returns {cluster: (head, alive_members)}."""
        out = {}
        for c, mem in self.clusters.items():
            alive = mem[energy[mem] > 0]
            if len(alive) == 0:
                continue
            if self._needs_reelection(c, energy):
                if self.policy == "energy":
                    new = alive[np.argmax(energy[alive])]
                elif self.policy == "random":
                    new = self.rng.choice(alive)
                else:  # fitness, or static replacing a dead head
                    f = fitness(self.P, energy, effective, alive, self.buffer_size, self.weights)
                    new = alive[np.argmax(f)]
                if new != self.heads[c]:
                    self.changes += 1
                self.heads[c] = int(new)
                self.energy_at_election[c] = float(energy[new])
            out[c] = (self.heads[c], alive)
        return out
