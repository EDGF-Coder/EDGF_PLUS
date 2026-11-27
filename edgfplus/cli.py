"""Command-line interface: ``python -m edgfplus <command> [options]``.

Commands
--------
deploy       generate a deployment, relocate isolated nodes, run randomness tests, save CSV/plot
cluster      cluster a deployment and print/save the result
simulate     run a full lifetime simulation (static or mobile sink, optional relay queue)
plan         choose rendezvous points (MOPSO-RPS) and plan the sink tour (ACO) once
experiments  reproduce every table and figure (use --quick for a fast check)
dashboard    interactive matplotlib dashboard
"""
from __future__ import annotations

import argparse
import csv
import json
import os

import numpy as np

from .config import ScenarioConfig


def _add_common(p):
    p.add_argument("-n", "--nodes", type=int, default=100)
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--area", type=float, default=100.0, help="field side in metres")
    p.add_argument("--range", dest="radio_range", type=float, default=50.0, help="radio range R in metres")
    p.add_argument("--out", default="output", help="output folder")


def _add_cluster(p):
    p.add_argument("--method", choices=["meanshift", "dbscan"], default="meanshift")
    p.add_argument("--mode", choices=["range", "fixed", "kdist"], default="range")
    p.add_argument("--range-factor", type=float, default=0.5, help="h or eps = factor * R in range mode")
    p.add_argument("--attach-noise", action="store_true")


def _cfg(a, **extra) -> ScenarioConfig:
    kw = dict(n_nodes=a.nodes, seed=a.seed, area=a.area, radio_range=a.radio_range)
    for k in ("method", "mode", "range_factor", "attach_noise"):
        if hasattr(a, k):
            kw[{"method": "cluster_method", "mode": "cluster_mode"}.get(k, k)] = getattr(a, k)
    kw.update(extra)
    return ScenarioConfig(**kw)


def _save_nodes(path, P, labels=None, energy=None):
    from .deployment import degrees
    deg = degrees(P)
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["id", "x_m", "y_m", "degree"] + (["cluster"] if labels is not None else []) +
                   (["energy_J"] if energy is not None else []))
        for i, (x, y) in enumerate(P):
            row = [i, round(x, 4), round(y, 4), int(deg[i])]
            if labels is not None:
                row.append(int(labels[i]))
            if energy is not None:
                row.append(round(float(energy[i]), 6))
            w.writerow(row)


def cmd_deploy(a):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from .deployment import deploy, passes
    from .plotting import plot_deployment, plot_lag
    os.makedirs(a.out, exist_ok=True)
    d = deploy(a.nodes, a.seed, a.area, a.radio_range, a.generator)
    ok = passes(d.tests)
    print(f"{a.nodes} nodes, generator={a.generator}, seed={a.seed}: moved {d.moved} isolated node(s), connected={d.connected}")
    for k, v in d.tests.items():
        print(f"  {k:7s} p = {v:.4f}")
    print("  pass:", ", ".join(f"{k}={'yes' if v else 'no'}" for k, v in ok.items()))
    _save_nodes(f"{a.out}/nodes.csv", d.positions)
    fig, ax = plt.subplots(1, 2, figsize=(10, 4.5))
    plot_deployment(d.positions, a.area, ax[0]); plot_lag(d.positions, ax[1], area=a.area)
    fig.tight_layout(); fig.savefig(f"{a.out}/deployment.png", dpi=180)
    print(f"saved {a.out}/nodes.csv and {a.out}/deployment.png")


def cmd_cluster(a):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from .deployment import deploy
    from .clustering import cluster, summarise
    from .plotting import plot_clusters
    os.makedirs(a.out, exist_ok=True)
    d = deploy(a.nodes, a.seed, a.area, a.radio_range)
    lab = cluster(d.positions, a.method, a.mode, a.radio_range, attach_noise=a.attach_noise, range_factor=a.range_factor)
    s = summarise(lab)
    print(f"{a.method} ({a.mode}): {s['clusters']} clusters, {s['noise_pct']:.1f}% noise, sizes {s['sizes']}")
    _save_nodes(f"{a.out}/clusters.csv", d.positions, lab)
    fig, ax = plt.subplots(figsize=(5.5, 5.5))
    plot_clusters(d.positions, lab, ax=ax, area=a.area, title=f"{a.method} ({a.mode})")
    fig.tight_layout(); fig.savefig(f"{a.out}/clusters.png", dpi=180)
    print(f"saved {a.out}/clusters.csv and {a.out}/clusters.png")


def cmd_simulate(a):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from .simulation import run
    from .plotting import plot_energy_map
    os.makedirs(a.out, exist_ok=True)
    cfg = _cfg(a, ch_policy=a.policy, weights=tuple(a.weights), reelect_threshold=a.threshold,
               adaptive_trigger=a.adaptive, rounds=a.rounds, sink_mode=a.sink,
               relay_queue=a.relay, relay_capacity=a.relay_capacity, relay_service=a.relay_service,
               traffic_rate=a.rate)
    res, P, lab = run(cfg)
    summ = res.summary(cfg.rounds)
    print(json.dumps(summ, indent=2))
    with open(f"{a.out}/summary.json", "w") as f:
        json.dump({"config": cfg.to_dict(), "result": summ}, f, indent=2, default=str)
    with open(f"{a.out}/alive_per_round.csv", "w", newline="") as f:
        w = csv.writer(f); w.writerow(["round", "alive"])
        w.writerows([(i + 1, int(v)) for i, v in enumerate(res.alive)])
    _save_nodes(f"{a.out}/final_state.csv", P, lab, res.energy)
    fig, ax = plt.subplots(1, 2, figsize=(11, 4.5))
    ax[0].plot(np.arange(1, len(res.alive) + 1), res.alive / cfg.n_nodes * 100)
    ax[0].set(xlabel="Round", ylabel="Alive nodes (%)", title=f"{a.policy}, {a.sink} sink")
    sc = plot_energy_map(P, res.energy, ax[1], "Residual energy at the end", a.area, cfg.initial_energy)
    fig.colorbar(sc, ax=ax[1], fraction=0.04)
    fig.tight_layout(); fig.savefig(f"{a.out}/simulation.png", dpi=180)
    print(f"saved summary.json, alive_per_round.csv, final_state.csv, simulation.png in {a.out}/")


def cmd_plan(a):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from .deployment import deploy
    from .clustering import cluster
    from .ch_selection import CHManager
    from .mobile_sink import plan_collection
    from .plotting import plot_rp_tour
    os.makedirs(a.out, exist_ok=True)
    cfg = _cfg(a, sink_mode="mobile", max_rp_hops=a.max_hops, sink_speed=a.speed)
    d = deploy(cfg.n_nodes, cfg.seed, cfg.area, cfg.radio_range)
    lab = cluster(d.positions, cfg.cluster_method, cfg.cluster_mode, cfg.radio_range, range_factor=cfg.range_factor)
    chm = CHManager(d.positions, lab)
    E = np.full(cfg.n_nodes, cfg.initial_energy); eff = np.full(cfg.n_nodes, cfg.traffic_rate)
    chm.initial_election(E, eff)
    active = chm.update(E, eff)
    plan = plan_collection(d.positions, active, eff, cfg)
    print(f"{len(active)} cluster heads -> {len(plan.rp_clusters)} rendezvous points (clusters {plan.rp_clusters})")
    print(f"tour length {plan.tour_length:.1f} m, latency {plan.latency(d.positions, active, cfg):.1f} s, "
          f"max RP load {plan.objectives[1]:.0f} bits/round, forwarding energy {plan.energy * 1e3:.3f} mJ/round")
    fig, ax = plt.subplots(figsize=(6, 6))
    plot_rp_tour(d.positions, lab, plan, active, ax=ax, area=cfg.area, sink_start=cfg.sink_start)
    fig.tight_layout(); fig.savefig(f"{a.out}/rp_tour.png", dpi=180)
    print(f"saved {a.out}/rp_tour.png")


def cmd_experiments(a):
    from .experiments import run_all
    run_all(a.out, quick=a.quick, workers=a.workers)


def cmd_dashboard(a):
    from .dashboard import launch
    launch(n_nodes=a.nodes, seed=a.seed)


def main(argv=None):
    ap = argparse.ArgumentParser(prog="edgfplus", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("deploy", help="deploy nodes and run randomness tests"); _add_common(p)
    p.add_argument("--generator", choices=["mt", "edgf_lcg", "edgf_grid"], default="mt"); p.set_defaults(fn=cmd_deploy)

    p = sub.add_parser("cluster", help="cluster a deployment"); _add_common(p); _add_cluster(p); p.set_defaults(fn=cmd_cluster)

    p = sub.add_parser("simulate", help="run a lifetime simulation"); _add_common(p); _add_cluster(p)
    p.add_argument("--policy", choices=["fitness", "energy", "random", "static"], default="fitness")
    p.add_argument("--weights", type=float, nargs=3, default=[0.4, 0.4, 0.2], metavar=("W_E", "W_D", "W_B"))
    p.add_argument("--threshold", type=float, default=0.5)
    p.add_argument("--adaptive", action="store_true", help="threshold relative to energy at election")
    p.add_argument("--rounds", type=int, default=4000)
    p.add_argument("--rate", type=float, default=6.0, help="Poisson packets per node per round")
    p.add_argument("--sink", choices=["static", "mobile"], default="static")
    p.add_argument("--relay", action="store_true", help="enable the CH relay queue")
    p.add_argument("--relay-capacity", type=int, default=200)
    p.add_argument("--relay-service", type=int, default=150)
    p.set_defaults(fn=cmd_simulate)

    p = sub.add_parser("plan", help="one-shot MOPSO-RPS + ACO plan"); _add_common(p); _add_cluster(p)
    p.add_argument("--max-hops", type=int, default=3); p.add_argument("--speed", type=float, default=5.0)
    p.set_defaults(fn=cmd_plan)

    p = sub.add_parser("experiments", help="reproduce all tables and figures")
    p.add_argument("--out", default="results"); p.add_argument("--quick", action="store_true")
    p.add_argument("--workers", type=int, default=None); p.set_defaults(fn=cmd_experiments)

    p = sub.add_parser("dashboard", help="interactive dashboard")
    p.add_argument("-n", "--nodes", type=int, default=100); p.add_argument("--seed", type=int, default=1)
    p.set_defaults(fn=cmd_dashboard)

    a = ap.parse_args(argv)
    a.fn(a)


if __name__ == "__main__":
    main()
