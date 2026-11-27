"""Matplotlib figures used by the CLI, the experiments and the dashboard."""
from __future__ import annotations

import numpy as np
import matplotlib.pyplot as plt

from .ch_selection import fitness

PALETTE = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#8a5cd0", "#c0392b"]
POLICY_STYLE = {"static": ("-", PALETTE[0]), "random": ("--", PALETTE[1]),
                "energy": (":", PALETTE[2]), "fitness": ("-", PALETTE[3])}


def plot_deployment(P, area=100.0, ax=None, title="Deployment"):
    ax = ax or plt.gca()
    ax.scatter(P[:, 0], P[:, 1], s=8, c=PALETTE[0], edgecolors="none")
    ax.set(xlim=(0, area), ylim=(0, area), aspect="equal", xlabel="x (m)", ylabel="y (m)", title=title)
    return ax


def plot_lag(P, ax=None, title="Lag-1 plot", area=100.0):
    ax = ax or plt.gca()
    ax.scatter(P[:-1, 0], P[1:, 0], s=6, c=PALETTE[1], edgecolors="none")
    ax.set(xlim=(0, area), ylim=(0, area), aspect="equal", xlabel="$x_i$ (m)", ylabel="$x_{i+1}$ (m)", title=title)
    return ax


def plot_clusters(P, labels, ax=None, title="Clusters", area=100.0, bs=(0, 0), heads=None,
                  energy=None, buffer_size=10):
    ax = ax or plt.gca()
    noise = labels == -1
    ax.scatter(P[noise, 0], P[noise, 1], s=12, facecolors="none", edgecolors="#9a9a9a", linewidths=0.6)
    E = energy if energy is not None else np.full(len(P), 2.0)
    eff = np.zeros(len(P))
    for j, c in enumerate(sorted(set(labels) - {-1})):
        m = np.where(labels == c)[0]
        col = PALETTE[j % len(PALETTE)]
        ax.scatter(P[m, 0], P[m, 1], s=12, c=col, edgecolors="white", linewidths=0.3)
        h = heads[c] if heads is not None and c in heads else m[np.argmax(fitness(P, E, eff, m, buffer_size))]
        ax.scatter(*P[h], marker="*", s=110, c=col, edgecolors="black", linewidths=0.6, zorder=5)
    ax.scatter(*bs, marker="^", s=60, c="black", clip_on=False, zorder=6)
    ax.set(xlim=(0, area), ylim=(0, area), aspect="equal", xlabel="x (m)", title=title)
    return ax


def plot_alive(results: dict, n_nodes: int, ax=None, title="Alive nodes", horizon=None):
    """``results`` maps a label (e.g. policy name) to a list of SimResult objects."""
    ax = ax or plt.gca()
    for i, (name, runs) in enumerate(results.items()):
        L = horizon or max(len(r.alive) for r in runs)
        A = np.array([np.pad(r.alive, (0, L - len(r.alive)))[:L] for r in runs]).mean(0) / n_nodes * 100
        ls, col = POLICY_STYLE.get(name, ("-", PALETTE[i % len(PALETTE)]))
        ax.plot(np.arange(1, L + 1), A, ls=ls, color=col, label=name, lw=1.6)
    ax.set(xlabel="Round", ylabel="Alive nodes (%)", title=title)
    ax.legend(frameon=False)
    return ax


def plot_energy_map(P, energy, ax=None, title="Residual energy", area=100.0, e0=2.0, bs=(0, 0)):
    ax = ax or plt.gca()
    dead = energy <= 0
    sc = ax.scatter(P[~dead, 0], P[~dead, 1], c=energy[~dead], cmap="RdYlGn", vmin=0, vmax=e0,
                    s=40, edgecolors="#333", linewidths=0.4)
    ax.scatter(P[dead, 0], P[dead, 1], marker="x", c="#222", s=40, linewidths=1.4)
    ax.scatter(*bs, marker="^", s=80, c="#111", clip_on=False)
    ax.set(xlim=(0, area), ylim=(0, area), aspect="equal", title=title, xticks=[], yticks=[])
    return sc


def plot_rp_tour(P, labels, plan, active, ax=None, area=100.0, sink_start=(0, 0),
                 title="Rendezvous points and sink tour"):
    ax = ax or plt.gca()
    ax.scatter(P[:, 0], P[:, 1], s=8, c="#c8d3d8", edgecolors="none")
    heads = {c: active[c][0] for c in active}
    for c, h in heads.items():
        rp = plan.assignment.get(c, c)
        if rp != c and rp in heads:
            ax.plot(*zip(P[h], P[heads[rp]]), color="#9aa5ad", lw=0.8, ls=":")
        ax.scatter(*P[h], s=30, c="#6C7A89", zorder=3)
    pts = [np.asarray(sink_start, float)] + [P[heads[c]] for c in plan.tour if c in heads]
    pts = np.array(pts + [pts[0]])
    ax.plot(pts[:, 0], pts[:, 1], color="#0E7C86", lw=2, ls="--", zorder=4)
    for c in plan.rp_clusters:
        if c in heads:
            ax.scatter(*P[heads[c]], marker="*", s=180, c="#F2A541", edgecolors="black", linewidths=0.6, zorder=5)
    ax.scatter(*sink_start, marker="s", s=60, c="#0B3C49", zorder=6, clip_on=False)
    ax.set(xlim=(0, area), ylim=(0, area), aspect="equal", xlabel="x (m)", ylabel="y (m)",
           title=f"{title}\n{len(plan.rp_clusters)} RPs, tour {plan.tour_length:.0f} m")
    return ax
