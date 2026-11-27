"""Interactive dashboard (pure matplotlib widgets; works with any GUI backend).

    python -m edgfplus dashboard -n 100 --seed 1

Panels: topology (clusters, current CH stars, noise, base station),
residual-energy map, alive-nodes curve, and cumulative dropped packets.
Controls: node count, seed, clustering mode, CH policy, sink mode, relay queue,
a Run button, and a round slider that scrubs through the stored snapshots.
"""
from __future__ import annotations

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.widgets import Button, RadioButtons, Slider, CheckButtons

from .config import ScenarioConfig
from .deployment import deploy
from .clustering import cluster, summarise
from .simulation import simulate
from .plotting import PALETTE

SNAP = 10


class Dashboard:
    def __init__(self, n_nodes=100, seed=1, rounds=2500):
        self.rounds = rounds
        self.fig = plt.figure(figsize=(14, 8.5))
        self.fig.canvas.manager.set_window_title("EDGF+ dashboard") if hasattr(self.fig.canvas, "manager") and self.fig.canvas.manager else None
        g = self.fig.add_gridspec(2, 3, left=0.22, right=0.97, top=0.89, bottom=0.17, wspace=0.28, hspace=0.32)
        self.ax_topo = self.fig.add_subplot(g[0, 0])
        self.ax_energy = self.fig.add_subplot(g[0, 1])
        self.ax_alive = self.fig.add_subplot(g[1, 0:2])
        self.ax_drop = self.fig.add_subplot(g[:, 2])
        # controls
        self.s_nodes = Slider(self.fig.add_axes([0.05, 0.92, 0.12, 0.025]), "N", 50, 1000, valinit=n_nodes, valstep=50)
        self.s_seed = Slider(self.fig.add_axes([0.05, 0.88, 0.12, 0.025]), "seed", 1, 50, valinit=seed, valstep=1)
        self.r_clu = RadioButtons(self.fig.add_axes([0.02, 0.68, 0.16, 0.17]),
                                  ("MS range (h=R/2)", "MS fixed", "DBSCAN fixed", "DBSCAN + attach"))
        self.r_pol = RadioButtons(self.fig.add_axes([0.02, 0.48, 0.16, 0.17]), ("fitness", "energy", "random", "static"))
        self.r_sink = RadioButtons(self.fig.add_axes([0.02, 0.36, 0.16, 0.1]), ("static sink", "mobile sink"))
        self.c_relay = CheckButtons(self.fig.add_axes([0.02, 0.29, 0.16, 0.05]), ["CH relay queue"], [False])
        self.b_run = Button(self.fig.add_axes([0.03, 0.21, 0.14, 0.05]), "Run simulation")
        self.s_round = Slider(self.fig.add_axes([0.25, 0.06, 0.65, 0.03]), "round", 1, rounds, valinit=1, valstep=SNAP)
        self.b_run.on_clicked(lambda _e: self.run())
        self.s_round.on_changed(lambda _v: self.draw_round())
        self.result = None
        self.run()

    def _config(self):
        n, seed = int(self.s_nodes.val), int(self.s_seed.val)
        clu = self.r_clu.value_selected
        method = "dbscan" if clu.startswith("DBSCAN") else "meanshift"
        mode = "range" if "range" in clu else "fixed"
        return ScenarioConfig(n_nodes=n, seed=seed, cluster_method=method, cluster_mode=mode,
                              attach_noise="attach" in clu, ch_policy=self.r_pol.value_selected,
                              sink_mode="mobile" if "mobile" in self.r_sink.value_selected else "static",
                              relay_queue=self.c_relay.get_status()[0], rounds=self.rounds)

    def run(self):
        self.cfg = cfg = self._config()
        dep = deploy(cfg.n_nodes, cfg.seed, cfg.area, cfg.radio_range)
        self.P = dep.positions
        self.labels = cluster(self.P, cfg.cluster_method, cfg.cluster_mode, cfg.radio_range,
                              attach_noise=cfg.attach_noise)
        self.result = simulate(self.P, self.labels, cfg, snapshot_every=SNAP)
        s = self.result.summary(cfg.rounds)
        self.fig.suptitle(f"EDGF+  |  {summarise(self.labels)['clusters']} clusters  |  FND {s['FND']}  HND {s['HND']}  "
                          f"LND {s['LND']}  |  drops {s['PDR_%']}%  |  CH changes {s['CH_changes']}"
                          + (f"  |  tour {s['latency_s']} s" if s["latency_s"] else ""), fontsize=11)
        self.ax_alive.clear()
        a = self.result.alive
        self.ax_alive.plot(np.arange(1, len(a) + 1), a / cfg.n_nodes * 100, color=PALETTE[3], lw=1.8)
        self.ax_alive.set(xlabel="Round", ylabel="Alive nodes (%)", xlim=(0, cfg.rounds), ylim=(0, 105))
        self.cursor = self.ax_alive.axvline(1, color="#555", ls="--", lw=1)
        self.ax_drop.clear()
        snaps = self.result.snapshots
        self.ax_drop.plot([s[0] for s in snaps], [s[3] / 1000 for s in snaps], color=PALETTE[7])
        self.ax_drop.set(xlabel="Round", ylabel="Cumulative dropped packets (thousands)", title="Packet loss")
        self.s_round.valmax = cfg.rounds
        self.s_round.set_val(min(self.s_round.val, len(a)))
        self.draw_round()

    def draw_round(self):
        if not self.result or not self.result.snapshots:
            return
        r = int(self.s_round.val)
        snaps = self.result.snapshots
        idx = min(range(len(snaps)), key=lambda i: abs(snaps[i][0] - r))
        rnd, E, heads, _ = snaps[idx]
        P, lab, cfg = self.P, self.labels, self.cfg
        self.ax_topo.clear()
        noise = lab == -1
        self.ax_topo.scatter(P[noise, 0], P[noise, 1], s=10, facecolors="none", edgecolors="#9a9a9a")
        for j, c in enumerate(sorted(set(lab) - {-1})):
            m = np.where(lab == c)[0]
            col = PALETTE[j % len(PALETTE)]
            self.ax_topo.scatter(P[m, 0], P[m, 1], s=10, c=col)
            if c in heads:
                self.ax_topo.scatter(*P[heads[c]], marker="*", s=120, c=col, edgecolors="black", zorder=5)
        dead = E <= 0
        self.ax_topo.scatter(P[dead, 0], P[dead, 1], marker="x", c="#222", s=20)
        self.ax_topo.scatter(*cfg.bs_position, marker="^", s=60, c="black", clip_on=False)
        self.ax_topo.set(xlim=(0, cfg.area), ylim=(0, cfg.area), aspect="equal", title=f"Topology, round {rnd}")
        self.ax_energy.clear()
        self.ax_energy.scatter(P[~dead, 0], P[~dead, 1], c=E[~dead], cmap="RdYlGn", vmin=0, vmax=cfg.initial_energy, s=25)
        self.ax_energy.scatter(P[dead, 0], P[dead, 1], marker="x", c="#222", s=20)
        self.ax_energy.set(xlim=(0, cfg.area), ylim=(0, cfg.area), aspect="equal",
                           title=f"Residual energy, {int((~dead).sum())} alive")
        self.cursor.set_xdata([rnd, rnd])
        self.fig.canvas.draw_idle()


def launch(n_nodes=100, seed=1):
    Dashboard(n_nodes, seed)
    plt.show()
