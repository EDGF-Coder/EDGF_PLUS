"""Round-based network simulator tying all objectives together.

Each round:
  1. traffic: every alive node generates packets (Objective 2)
  2. CH check: re-elect heads by the chosen policy (Objective 4)
  3. members send effective packets to their CH; the CH receives (optionally
     through its relay queue, Objective 6), aggregates and forwards
       - static sink: straight to the base station
       - mobile sink: to its rendezvous point, which uploads to the sink
         when the sink passes on its tour (Objective 5)
  4. DBSCAN noise nodes send directly to the BS (static) or nearest RP (mobile)
  5. energies and metrics are updated

Simplification: in mobile mode, a CH that is h hops from its RP is charged
the energy of all h hops (h short transmissions and h-1 receptions), i.e.
relay energy is booked to the sending CH rather than to the relay nodes.
"""
from __future__ import annotations

from dataclasses import dataclass, field
import math

import numpy as np

from .config import ScenarioConfig
from .energy import tx_energy, rx_energy, aggregation_energy
from .deployment import deploy, mt_rng
from .clustering import cluster
from .ch_selection import CHManager, fitness
from .traffic import TrafficEngine, RelayQueue

UPLOAD_DISTANCE = 5.0   # metres between an RP and the sink while it sojourns


@dataclass
class SimResult:
    alive: np.ndarray                 # alive nodes after each round
    fnd: int | None                   # round the first node died
    hnd: int | None                   # round half the nodes were dead
    lnd: int | None                   # round the last node died
    source_drop_ratio: float          # dropped at node buffers / generated
    relay_drop_ratio: float           # dropped at CH relay queues / generated
    delivered: int                    # packets delivered to the sink
    ch_changes: int
    energy: np.ndarray                # residual energy at the end
    mean_latency: float | None = None # seconds per collection tour (mobile sink)
    n_rps: list = field(default_factory=list)
    snapshots: list = field(default_factory=list)   # (round, energy, heads, dropped) when requested
    replans: int = 0                                # mobile sink: number of RP / tour re-plans

    @property
    def drop_ratio(self) -> float:
        return self.source_drop_ratio + self.relay_drop_ratio

    def summary(self, horizon: int) -> dict:
        f = lambda v: v if v is not None else horizon
        return {"FND": f(self.fnd), "HND": f(self.hnd), "LND": f(self.lnd),
                "PDR_%": round(self.drop_ratio * 100, 2),
                "relay_drop_%": round(self.relay_drop_ratio * 100, 2),
                "delivered_k": round(self.delivered / 1000, 1),
                "CH_changes": self.ch_changes,
                "latency_s": None if self.mean_latency is None else round(self.mean_latency, 1),
                "replans": self.replans}


def simulate(P: np.ndarray, labels: np.ndarray, cfg: ScenarioConfig, snapshot_every: int = 0) -> SimResult:
    """Run ``cfg.rounds`` rounds on a given deployment and clustering.

    ``snapshot_every`` > 0 stores (round, energy, heads, cumulative drops) every
    that many rounds, for the dashboard.
    """
    radio = cfg.radio
    K = radio.packet_bits
    n = len(P)
    rng = mt_rng(cfg.seed + 7)
    E = np.full(n, cfg.initial_energy)
    traffic = TrafficEngine(n, cfg.traffic_rate, cfg.buffer_size, cfg.burst_prob, cfg.burst_factor, rng)
    chm = CHManager(P, labels, cfg.initial_energy, cfg.ch_policy, cfg.weights,
                    cfg.reelect_threshold, cfg.adaptive_trigger, cfg.buffer_size, rng)
    eff = np.zeros(n)
    chm.initial_election(E, eff)
    queues = {c: RelayQueue(cfg.relay_capacity, cfg.relay_service) for c in chm.clusters}
    bs = np.asarray(cfg.bs_position, dtype=float)
    dist_bs = np.linalg.norm(P - bs, axis=1)

    mobile = cfg.sink_mode == "mobile"
    plan = None
    replans = 0
    last_plan = -10**9
    latencies, n_rps = [], []

    delivered = 0
    relay_dropped = 0
    alive_hist = []
    snapshots = []
    fnd = hnd = lnd = None
    for r in range(cfg.rounds):
        alive = E > 0
        if alive.sum() == 0:
            lnd = lnd or r
            break
        T, eff, drop = traffic.step(alive)
        prev_heads = dict(chm.heads)
        active = chm.update(E, eff)

        # relay-queue hand-over when a head changes: backlog moves to the new head
        if cfg.relay_queue:
            for c, (h, _) in active.items():
                old = prev_heads.get(c)
                q = queues[c]
                if old is not None and old != h and q.backlog > 0 and E[old] > 0:
                    d = np.linalg.norm(P[old] - P[h])
                    E[old] -= tx_energy(q.backlog * K, d, radio)
                    E[h] -= rx_energy(q.backlog * K, radio)

        if mobile:
            from .mobile_sink import plan_collection, needs_replan
            due = plan is None or r - last_plan >= cfg.rp_epoch
            weak = plan is not None and r - last_plan >= 10 and needs_replan(plan, active, E, cfg)
            if due or weak:
                plan = plan_collection(P, active, eff, cfg, energy=E)
                replans += 1
                last_plan = r
        if mobile and plan is not None:
            latencies.append(plan.latency(P, active, cfg))
            n_rps.append(len(plan.rp_clusters))

        rp_inbox = {}  # cluster id of RP -> bits waiting for the sink
        for c, (h, mem_alive) in active.items():
            members = mem_alive[mem_alive != h]
            d = np.linalg.norm(P[members] - P[h], axis=1)
            E[members] -= tx_energy(eff[members] * K, d, radio)
            offered = eff[members].sum()
            if cfg.relay_queue:
                q = queues[c]
                admitted = q.offer(offered)
                relay_dropped += int(offered) - admitted
                forwarded = q.serve()
            else:
                admitted = forwarded = offered
            rx_bits = admitted * K
            own_bits = eff[h] * K
            out_bits = max(1.0, cfg.aggregation_ratio * (forwarded * K + own_bits))
            E[h] -= rx_energy(rx_bits, radio) + aggregation_energy(forwarded * K + own_bits, radio)
            if mobile and plan is not None:
                rp = plan.assignment.get(c, c)
                if rp == c or rp not in active:
                    rp_inbox[c] = rp_inbox.get(c, 0.0) + out_bits
                else:
                    rh = active[rp][0]
                    dd = np.linalg.norm(P[h] - P[rh])
                    hops = max(1, math.ceil(dd / cfg.radio_range))
                    E[h] -= hops * tx_energy(out_bits, dd / hops, radio) + (hops - 1) * rx_energy(out_bits, radio)
                    E[rh] -= rx_energy(out_bits, radio)
                    rp_inbox[rp] = rp_inbox.get(rp, 0.0) + out_bits
            else:
                E[h] -= tx_energy(out_bits, dist_bs[h], radio)
            delivered += int(forwarded + eff[h])

        noise = chm.noise[E[chm.noise] > 0]
        if len(noise):
            if mobile and plan is not None and active:
                heads = np.array([active[c][0] for c in active])
                d = np.linalg.norm(P[noise][:, None] - P[heads][None], axis=2)
                E[noise] -= tx_energy(eff[noise] * K, d.min(axis=1), radio)
            else:
                E[noise] -= tx_energy(eff[noise] * K, dist_bs[noise], radio)
            delivered += int(eff[noise].sum())

        if mobile:
            for c, bits in rp_inbox.items():
                if c in active:
                    E[active[c][0]] -= tx_energy(bits, UPLOAD_DISTANCE, radio)

        E = np.maximum(E, 0)
        nalive = int((E > 0).sum())
        alive_hist.append(nalive)
        if fnd is None and nalive < n:
            fnd = r + 1
        if hnd is None and nalive <= n / 2:
            hnd = r + 1
        if nalive == 0 and lnd is None:
            lnd = r + 1
        if snapshot_every and (r % snapshot_every == 0 or nalive == 0):
            snapshots.append((r + 1, E.copy(), {c: h for c, (h, _) in active.items()},
                              traffic.dropped + relay_dropped))

    gen = max(traffic.generated, 1)
    return SimResult(np.array(alive_hist), fnd, hnd, lnd,
                     traffic.dropped / gen, relay_dropped / gen, delivered,
                     chm.changes, E,
                     float(np.mean(latencies)) if latencies else None, n_rps, snapshots, replans)


def run(cfg: ScenarioConfig) -> tuple[SimResult, np.ndarray, np.ndarray]:
    """Deploy -> cluster -> simulate from a single config. Returns (result, P, labels)."""
    dep = deploy(cfg.n_nodes, cfg.seed, cfg.area, cfg.radio_range)
    labels = cluster(dep.positions, cfg.cluster_method, cfg.cluster_mode, cfg.radio_range,
                     cfg.dbscan_eps, cfg.dbscan_min_samples, cfg.meanshift_quantile,
                     cfg.attach_noise, cfg.range_factor)
    return simulate(dep.positions, labels, cfg), dep.positions, labels
