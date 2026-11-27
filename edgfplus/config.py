"""Scenario and radio parameters for EDGF+.

All defaults reproduce the setup used in the end-semester report and the
IEEE paper (Table I / Table 5.2).
"""
from __future__ import annotations

from dataclasses import dataclass, field, asdict
import math


@dataclass(frozen=True)
class RadioModel:
    """First-order radio model (Heinzelman et al., IEEE TWC 2002)."""
    e_elec: float = 50e-9        # J/bit, electronics energy (TX and RX)
    eps_fs: float = 10e-12       # J/bit/m^2, free-space amplifier
    eps_mp: float = 0.0013e-12   # J/bit/m^4, multipath amplifier
    e_da: float = 5e-9           # J/bit, data aggregation at a cluster head
    packet_bits: int = 4000      # bits per packet

    @property
    def d0(self) -> float:
        """Crossover distance between the free-space and multipath models (~87.7 m)."""
        return math.sqrt(self.eps_fs / self.eps_mp)


@dataclass
class ScenarioConfig:
    """Everything needed to reproduce one simulation run."""
    # --- field and nodes (Objective 1)
    n_nodes: int = 100
    area: float = 100.0                  # side of the square field in metres
    radio_range: float = 50.0            # R, metres
    initial_energy: float = 2.0          # E0, joules
    bs_position: tuple = (0.0, 0.0)      # static base station
    seed: int = 1

    # --- traffic and buffers (Objectives 2 and 6)
    buffer_size: int = 10                # B_max, packets per node per round
    traffic_rate: float = 6.0            # lambda, Poisson packets per round
    burst_prob: float = 0.1              # chance per node per round of a burst
    burst_factor: float = 3.0            # rate multiplier during a burst
    aggregation_ratio: float = 0.1       # share of received bits a CH forwards
    relay_queue: bool = False            # Objective 6: CH relay queue on/off
    relay_capacity: int = 200            # packets a CH relay queue can hold
    relay_service: int = 150             # packets a CH can forward per round

    # --- clustering (Objective 3)
    cluster_method: str = "meanshift"    # "meanshift" | "dbscan"
    cluster_mode: str = "range"          # "range" (h = R * range_factor) | "fixed" | "kdist"
    range_factor: float = 0.5            # bandwidth (or eps) = range_factor * R in range mode
    dbscan_eps: float = 0.25             # on standardised coordinates
    dbscan_min_samples: int = 4
    meanshift_quantile: float = 0.3
    attach_noise: bool = False           # attach DBSCAN noise to nearest cluster

    # --- CH selection (Objective 4)
    ch_policy: str = "fitness"           # "fitness" | "energy" | "random" | "static"
    weights: tuple = (0.4, 0.4, 0.2)     # (energy, centrality, free buffer)
    reelect_threshold: float = 0.5       # re-elect when E_CH < threshold * E0
    adaptive_trigger: bool = False       # threshold relative to energy at election

    # --- simulation
    rounds: int = 4000

    # --- mobile sink (Objective 5)
    sink_mode: str = "static"            # "static" | "mobile"
    sink_speed: float = 5.0              # m/s
    sink_sojourn: float = 2.0            # seconds spent at each rendezvous point
    sink_start: tuple = (0.0, 0.0)
    rp_epoch: int = 50                   # rounds between RP / tour re-planning
    max_rp_hops: int = 3                 # a CH may be at most this many hops from its RP (Eqs. 5-6)
    rp_buffer: int = 200                 # packets an RP can hold per collection round (Eq. 4)
    rp_reselect: float = 0.5             # re-plan when an RP head falls below this share of its energy at planning
    mopso_particles: int = 40            # MOPSO-RPS population (paper: 40)
    mopso_iters: int = 60                # MOPSO-RPS iterations per re-plan (paper: 250; raise for one-off planning)

    radio: RadioModel = field(default_factory=RadioModel)

    def to_dict(self) -> dict:
        d = asdict(self)
        d["radio"] = asdict(self.radio)
        return d
