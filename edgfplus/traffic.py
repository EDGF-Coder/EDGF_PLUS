"""Objective 2 (per-node 10-packet buffer) and Objective 6 (CH relay queue).

Per round, each alive node i generates T_i ~ Poisson(lambda_i) packets; with
probability ``burst_prob`` its rate is multiplied by ``burst_factor``.

    effective_i = min(T_i, B_max)        sent, costs energy
    dropped_i   = T_i - effective_i      never transmitted, costs nothing

The optional relay queue models the buffer at a cluster head that receives its
members' packets: it admits at most ``capacity - backlog`` packets per round
and forwards at most ``service`` packets per round. Packets that do not fit are
dropped at the CH (relay drops).
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np


class TrafficEngine:
    def __init__(self, n, rate=6.0, buffer_size=10, burst_prob=0.1, burst_factor=3.0, rng=None):
        self.n = n
        self.rate = rate
        self.buffer_size = buffer_size
        self.burst_prob = burst_prob
        self.burst_factor = burst_factor
        self.rng = rng if rng is not None else np.random.default_rng(0)
        self.generated = 0
        self.dropped = 0

    def step(self, alive: np.ndarray):
        """Generate one round of traffic. Returns (generated, effective, dropped) arrays."""
        lam = np.full(self.n, self.rate)
        if self.burst_prob > 0:
            burst = self.rng.random(self.n) < self.burst_prob
            lam[burst] *= self.burst_factor
        T = self.rng.poisson(lam) * alive
        eff = np.minimum(T, self.buffer_size)
        drop = T - eff
        self.generated += int(T.sum())
        self.dropped += int(drop.sum())
        return T, eff, drop

    @property
    def drop_ratio(self) -> float:
        return self.dropped / max(self.generated, 1)


@dataclass
class RelayQueue:
    """Bounded FIFO backlog (in packets) at a cluster head."""
    capacity: int = 200
    service: int = 150
    backlog: int = 0
    admitted_total: int = 0
    dropped_total: int = 0
    forwarded_total: int = 0

    def offer(self, packets: int) -> int:
        """Admit as many of ``packets`` as fit; returns the number admitted."""
        room = max(self.capacity - self.backlog, 0)
        admitted = min(int(packets), room)
        self.backlog += admitted
        self.admitted_total += admitted
        self.dropped_total += int(packets) - admitted
        return admitted

    def serve(self) -> int:
        """Forward up to ``service`` packets; returns the number forwarded."""
        out = min(self.backlog, self.service)
        self.backlog -= out
        self.forwarded_total += out
        return out

    @property
    def free(self) -> int:
        return self.capacity - self.backlog
