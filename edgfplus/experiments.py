"""Reproduce every table and figure of the report (and the new Objective 5-6 results).

    python -m edgfplus experiments            # full run (matches the report)
    python -m edgfplus experiments --quick    # fewer seeds/rounds, about a minute

Each experiment writes ``<out>/<name>.csv`` and ``<out>/<name>.md``; figures go
to ``<out>/figures``.
"""
from __future__ import annotations

import csv
import os
import time
from concurrent.futures import ProcessPoolExecutor
import multiprocessing as mp
from dataclasses import replace

import numpy as np

from .config import ScenarioConfig
from .deployment import GENERATORS, relocate_isolated, mt_deploy, randomness_tests, passes, degrees, deploy
from .clustering import cluster, summarise
from .simulation import simulate
from .aco import aco_tour, nearest_neighbour_tour
from .mopso_rps import two_opt, tour_length

# ---------------------------------------------------------------- helpers


def write_table(rows: list[dict], path_stem: str, title: str = ""):
    os.makedirs(os.path.dirname(path_stem) or ".", exist_ok=True)
    keys = []
    for r in rows:
        keys += [k for k in r if k not in keys]
    rows = [{k: r.get(k, "") for k in keys} for r in rows]
    with open(path_stem + ".csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)
    with open(path_stem + ".md", "w") as f:
        if title:
            f.write(f"### {title}\n\n")
        f.write("| " + " | ".join(keys) + " |\n|" + "---|" * len(keys) + "\n")
        for r in rows:
            f.write("| " + " | ".join(str(r[k]) for k in keys) + " |\n")


def mean(vals):
    return round(float(np.mean(vals)), 1)


def _sim_job(args):
    """Worker: (n, seed, area, cluster kwargs, cfg overrides) -> summary dict + alive curve."""
    n, seed, area, ckw, over = args
    dep = deploy(n, seed, area, over.get("radio_range", 50.0))
    labels = cluster(dep.positions, **ckw)
    cfg = replace(ScenarioConfig(n_nodes=n, seed=seed, area=area), **over)
    res = simulate(dep.positions, labels, cfg)
    return res.summary(cfg.rounds), res.alive


def _run_many(jobs, workers):
    if workers <= 1:
        return [_sim_job(j) for j in jobs]
    # 'spawn' avoids fork deadlocks with BLAS/OpenMP threads used by NumPy and scikit-learn
    with ProcessPoolExecutor(max_workers=workers, mp_context=mp.get_context("spawn")) as ex:
        return list(ex.map(_sim_job, jobs, chunksize=max(1, len(jobs) // (workers * 2))))


def _avg(summaries, keys=("FND", "HND", "LND", "CH_changes", "PDR_%", "relay_drop_%", "delivered_k")):
    out = {}
    for k in keys:
        v = [s[k] for s in summaries if s.get(k) is not None]
        out[k] = mean(v) if v else None
    lat = [s["latency_s"] for s in summaries if s.get("latency_s") is not None]
    if lat:
        out["latency_s"] = mean(lat)
    return out

# ---------------------------------------------------------------- Objective 1


def exp1_randomness(out, seeds=20, sizes=(100, 300, 500, 1000)):
    rows = []
    for gen in ("edgf_lcg", "edgf_grid", "mt"):
        for n in sizes:
            ps, dup = [], []
            for s in range(1, seeds + 1):
                P = GENERATORS[gen](n, s)
                ps.append(passes(randomness_tests(P)))
                dup.append(n - len(np.unique(np.round(P, 6), axis=0)))
            rows.append({"generator": gen, "N": n,
                         "KS_%": round(100 * np.mean([p["ks"] for p in ps])),
                         "chi2_%": round(100 * np.mean([p["chi"] for p in ps])),
                         "autocorr_%": round(100 * np.mean([p["ac"] for p in ps])),
                         "chi2_2D_%": round(100 * np.mean([p["chi2d"] for p in ps])),
                         "duplicate_positions": mean(dup)})
    write_table(rows, f"{out}/exp1_randomness", f"Randomness pass rate over {seeds} seeds")
    iso = []
    for r in (10, 15, 20, 50):
        before, after = [], []
        for s in range(1, seeds + 1):
            P = mt_deploy(100, s)
            before.append(int((degrees(P, r) == 0).sum()))
            Q, _ = relocate_isolated(P, s, radio_range=r)
            after.append(int((degrees(Q, r) == 0).sum()))
        iso.append({"range_m": r, "isolated_before": mean(before), "isolated_after": mean(after)})
    write_table(iso, f"{out}/exp1_isolated", "Isolated nodes before/after relocation (N = 100)")
    return rows, iso

# ---------------------------------------------------------------- Objective 3


def exp3_clustering(out, seeds=10, sizes=(100, 300, 500, 1000)):
    rows = []
    for n in sizes:
        acc = {k: [] for k in ("db", "dbn", "ms", "msr", "dbk", "dbkn", "t_ms", "t_db")}
        for s in range(1, seeds + 1):
            P, _ = relocate_isolated(mt_deploy(n, s), s)
            t0 = time.perf_counter(); ms = cluster(P, "meanshift", "fixed"); t1 = time.perf_counter()
            db = cluster(P, "dbscan", "fixed"); t2 = time.perf_counter()
            msr = cluster(P, "meanshift", "range")
            dbk = cluster(P, "dbscan", "kdist")
            acc["db"].append(summarise(db)["clusters"]); acc["dbn"].append(summarise(db)["noise_pct"])
            acc["ms"].append(summarise(ms)["clusters"]); acc["msr"].append(summarise(msr)["clusters"])
            acc["dbk"].append(summarise(dbk)["clusters"]); acc["dbkn"].append(summarise(dbk)["noise_pct"])
            acc["t_ms"].append(t1 - t0); acc["t_db"].append(t2 - t1)
        rows.append({"N": n, "DBSCAN_clusters": mean(acc["db"]),
                     "DBSCAN_noise_%": f"{mean(acc['dbn'])} ± {round(float(np.std(acc['dbn'])), 1)}",
                     "MeanShift_est_h": mean(acc["ms"]), "MeanShift_h=R/2": mean(acc["msr"]),
                     "DBSCAN_kdist_clusters": mean(acc["dbk"]), "DBSCAN_kdist_noise_%": mean(acc["dbkn"]),
                     "time_MS_s": round(float(np.mean(acc["t_ms"])), 3),
                     "time_DBSCAN_s": round(float(np.mean(acc["t_db"])), 4)})
    write_table(rows, f"{out}/exp3_clustering", f"Clustering results, mean of {seeds} seeds")
    return rows

# ---------------------------------------------------------------- Objective 4


def exp4_lifetime(out, seeds=5, rounds=4000, workers=4, sizes=(100, 300)):
    rows, curves = [], {}
    ms_range = dict(method="meanshift", mode="range")
    for n in sizes:
        for pol in ("static", "random", "energy", "fitness"):
            jobs = [(n, s, 100.0, ms_range, {"ch_policy": pol, "rounds": rounds}) for s in range(1, seeds + 1)]
            res = _run_many(jobs, workers)
            rows.append({"N": n, "policy": pol, **_avg([r[0] for r in res])})
            curves[(n, pol)] = [r[1] for r in res]
    # DBSCAN (fixed) with and without noise attachment
    for attach in (False, True):
        ck = dict(method="dbscan", mode="fixed", attach_noise=attach)
        res = _run_many([(100, s, 100.0, ck, {"rounds": rounds}) for s in range(1, seeds + 1)], workers)
        rows.append({"N": 100, "policy": "fitness, DBSCAN fixed" + (" + noise attached" if attach else ""),
                     **_avg([r[0] for r in res])})
    write_table(rows, f"{out}/exp4_lifetime", f"Lifetime by CH policy, mean of {seeds} seeds")
    return rows, curves


def exp4_sensitivity(out, seeds=5, rounds=4000, workers=4):
    rows = []
    ms_range = dict(method="meanshift", mode="range")
    for w in ((1.0, 0.0, 0.0), (0.6, 0.3, 0.1), (0.4, 0.4, 0.2), (0.4, 0.2, 0.4), (0.2, 0.6, 0.2)):
        res = _run_many([(100, s, 100.0, ms_range, {"weights": w, "rounds": rounds}) for s in range(1, seeds + 1)], workers)
        rows.append({"setting": f"w={w}", **_avg([r[0] for r in res], ("FND", "HND", "LND", "CH_changes"))})
    for th in (0.3, 0.5, 0.7, 0.9):
        res = _run_many([(100, s, 100.0, ms_range, {"reelect_threshold": th, "rounds": rounds}) for s in range(1, seeds + 1)], workers)
        rows.append({"setting": f"trigger {th}E0", **_avg([r[0] for r in res], ("FND", "HND", "LND", "CH_changes"))})
    res = _run_many([(100, s, 100.0, ms_range, {"adaptive_trigger": True, "rounds": rounds}) for s in range(1, seeds + 1)], workers)
    rows.append({"setting": "adaptive trigger 0.5 x E(at election)", **_avg([r[0] for r in res], ("FND", "HND", "LND", "CH_changes"))})
    write_table(rows, f"{out}/exp4_sensitivity", "Weight and threshold sensitivity (N = 100)")
    return rows

# ---------------------------------------------------------------- Objective 5


def exp5_tours(out, instances=10, sizes=(10, 20, 40)):
    rows = []
    for m in sizes:
        nn, opt, aco = [], [], []
        for s in range(instances):
            pts = np.random.default_rng(s).uniform(0, 300, (m, 2))
            D = np.linalg.norm(pts[:, None] - pts[None], axis=2)
            t = nearest_neighbour_tour(D)
            nn.append(tour_length(t, D))
            opt.append(tour_length(two_opt(t, D), D))
            aco.append(aco_tour(pts, iters=100, seed=s).length)
        rows.append({"points": m, "nearest_neighbour_m": mean(nn), "NN+2opt_m": mean(opt), "improved_ACO_m": mean(aco),
                     "ACO_gain_vs_NN_%": round(100 * (1 - np.mean(aco) / np.mean(nn)), 1)})
    write_table(rows, f"{out}/exp5_tours", f"Tour length on random 300 m instances, mean of {instances}")
    return rows


def exp5_mobile(out, seeds=3, rounds=3000, workers=4):
    rows, curves = [], {}
    ms_range = dict(method="meanshift", mode="range")
    for n, area in ((100, 100.0), (300, 300.0)):
        for mode in ("static", "mobile"):
            jobs = [(n, s, area, ms_range, {"sink_mode": mode, "rounds": rounds, "area": area}) for s in range(1, seeds + 1)]
            res = _run_many(jobs, workers)
            rows.append({"N": n, "field_m": int(area), "sink": mode, **_avg([r[0] for r in res])})
            curves[(n, mode)] = [r[1] for r in res]
    write_table(rows, f"{out}/exp5_mobile_sink", f"Static vs mobile sink (MOPSO-RPS + ACO), mean of {seeds} seeds")
    return rows, curves

# ---------------------------------------------------------------- Objective 6


def exp6_relay(out, seeds=5, rounds=4000, workers=4):
    rows = []
    ms_range = dict(method="meanshift", mode="range")
    for cap, srv in ((60, 50), (120, 100), (200, 150)):
        for pol in ("energy", "fitness"):
            over = {"relay_queue": True, "relay_capacity": cap, "relay_service": srv, "ch_policy": pol, "rounds": rounds}
            res = _run_many([(100, s, 100.0, ms_range, over) for s in range(1, seeds + 1)], workers)
            rows.append({"capacity": cap, "service": srv, "policy": pol,
                         **_avg([r[0] for r in res], ("FND", "HND", "LND", "PDR_%", "relay_drop_%", "delivered_k"))})
    write_table(rows, f"{out}/exp6_relay_queue", f"CH relay queue, N = 100, mean of {seeds} seeds")
    return rows

# ---------------------------------------------------------------- figures


def make_figures(out, curves_life, curves_mobile):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from .plotting import plot_deployment, plot_lag, plot_clusters, plot_alive, plot_rp_tour
    from .deployment import edgf_grid, edgf_lcg
    from .mobile_sink import plan_collection
    from .ch_selection import CHManager
    fd = f"{out}/figures"
    os.makedirs(fd, exist_ok=True)

    fig, ax = plt.subplots(1, 3, figsize=(12, 4))
    plot_deployment(edgf_grid(300, 3), ax=ax[0], title="EDGF grid")
    plot_lag(edgf_lcg(300, 3), ax=ax[1], title="EDGF LCG, lag-1")
    plot_lag(mt_deploy(300, 3), ax=ax[2], title="Mersenne Twister, lag-1")
    fig.tight_layout(); fig.savefig(f"{fd}/fig1_deployment.png", dpi=200); plt.close(fig)

    P, _ = relocate_isolated(mt_deploy(100, 1), 1)
    fig, ax = plt.subplots(1, 3, figsize=(12, 4.2))
    for a, (t, lab) in zip(ax, [("DBSCAN, eps = 0.25", cluster(P, "dbscan", "fixed")),
                                ("Mean-Shift, estimated h", cluster(P, "meanshift", "fixed")),
                                ("Mean-Shift, h = R/2", cluster(P, "meanshift", "range"))]):
        s = summarise(lab)
        plot_clusters(P, lab, ax=a, title=f"{t}\n{s['clusters']} clusters, {s['noise_pct']:.0f}% noise")
    fig.tight_layout(); fig.savefig(f"{fd}/fig2_clustering.png", dpi=200); plt.close(fig)

    if curves_life:
        fig, ax = plt.subplots(1, 2, figsize=(12, 4), sharey=True)
        for a, n in zip(ax, (100, 300)):
            class R:  # tiny adapter so plot_alive can reuse stored curves
                def __init__(self, al): self.alive = al
            data = {p: [R(c) for c in curves_life[(n, p)]] for p in ("static", "random", "energy", "fitness") if (n, p) in curves_life}
            if data:
                plot_alive(data, n, ax=a, title=f"N = {n}")
                a.set_xlim(0, 2200)
        fig.tight_layout(); fig.savefig(f"{fd}/fig3_alive_policies.png", dpi=200); plt.close(fig)

    if curves_mobile:
        fig, ax = plt.subplots(1, 2, figsize=(12, 4), sharey=True)
        for a, n in zip(ax, (100, 300)):
            class R:
                def __init__(self, al): self.alive = al
            data = {m: [R(c) for c in curves_mobile[(n, m)]] for m in ("static", "mobile") if (n, m) in curves_mobile}
            if data:
                plot_alive(data, n, ax=a, title=f"N = {n}, {n} m field")
        fig.tight_layout(); fig.savefig(f"{fd}/fig4_alive_sink.png", dpi=200); plt.close(fig)

    dep = deploy(300, 1, 300.0, 50.0)
    lab = cluster(dep.positions, "meanshift", "range")
    cfg = ScenarioConfig(n_nodes=300, area=300.0, seed=1, sink_mode="mobile")
    chm = CHManager(dep.positions, lab)
    E = np.full(300, 2.0); eff = np.full(300, cfg.traffic_rate)
    chm.initial_election(E, eff)
    active = chm.update(E, eff)
    cfg.mopso_iters = 250          # one-off plan with the paper's iteration budget
    plan = plan_collection(dep.positions, active, eff, cfg, energy=E)
    fig, ax = plt.subplots(figsize=(6, 6))
    plot_rp_tour(dep.positions, lab, plan, active, ax=ax, area=300.0)
    fig.tight_layout(); fig.savefig(f"{fd}/fig5_rp_tour.png", dpi=200); plt.close(fig)

    # Pareto archive of MOPSO-RPS: latency vs number of RPs, colour = load std
    A = np.array([f for _, f in plan.solution.archive])
    A = A[A[:, 0] < 1e5]
    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    sc = ax[0].scatter(-A[:, 1], A[:, 0], c=A[:, 2] / 1000, cmap="viridis", s=40)
    ax[0].scatter(-plan.objectives[1], plan.objectives[0], marker="*", s=260, facecolors="none",
                  edgecolors="#c0392b", linewidths=1.8, label="chosen (knee)")
    ax[0].set(xlabel="Number of RPs (-O)", ylabel="Latency T (s)", title="MOPSO-RPS Pareto archive (300 nodes)")
    ax[0].legend(frameon=False)
    fig.colorbar(sc, ax=ax[0], label="RP load std dl (kbit/round)")
    ax[1].plot(plan.solution.w_history, color="#0E7C86")
    ax[1].set(xlabel="Iteration", ylabel="Inertia weight w", title="Adaptive inertia weight, Eq. (10)")
    fig.tight_layout(); fig.savefig(f"{fd}/fig6_pareto_inertia.png", dpi=200); plt.close(fig)

    # Tour quality: NN vs NN+2opt vs improved ACO across sizes, and convergence of plain vs improved ACO
    sizes, nn_l, opt_l, aco_l = (10, 20, 40), [], [], []
    for m in sizes:
        a, b, c = [], [], []
        for s in range(10):
            pts = np.random.default_rng(s).uniform(0, 300, (m, 2))
            D = np.linalg.norm(pts[:, None] - pts[None], axis=2)
            t = nearest_neighbour_tour(D)
            a.append(tour_length(t, D)); b.append(tour_length(two_opt(t, D), D))
            c.append(aco_tour(pts, iters=100, seed=s).length)
        nn_l.append(np.mean(a)); opt_l.append(np.mean(b)); aco_l.append(np.mean(c))
    pts = np.random.default_rng(7).uniform(0, 300, (40, 2))
    plain = aco_tour(pts, iters=150, seed=1, heuristic="distance", local_search=False, warm_start=False)
    impr = aco_tour(pts, iters=150, seed=1, heuristic="mopso")
    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    x = np.arange(len(sizes)); w = 0.26
    for k, (vals, lab, col) in enumerate([(nn_l, "nearest neighbour", "#b8c2c9"), (opt_l, "NN + 2-opt", "#6C7A89"), (aco_l, "improved ACO", "#0E7C86")]):
        ax[0].bar(x + (k - 1) * w, vals, w * 0.92, color=col, label=lab)
    ax[0].set_xticks(x, [f"{m} points" for m in sizes]); ax[0].set(ylabel="Mean tour length (m)", title="Tour length, 10 random 300 m instances each")
    ax[0].legend(frameon=False)
    ax[1].plot(plain.history, color="#eb6834", lw=1.5, ls="--", label="plain ACO (eta = 1/d, no 2-opt)")
    ax[1].plot(impr.history, color="#0E7C86", lw=2, label="improved ACO")
    ax[1].set(xlabel="Iteration", ylabel="Best tour length (m)", title="Convergence on a 40-point instance")
    ax[1].legend(frameon=False)
    fig.tight_layout(); fig.savefig(f"{fd}/fig7_aco_convergence.png", dpi=200); plt.close(fig)


def run_all(out="results", quick=False, workers=None):
    import functools, builtins
    print = functools.partial(builtins.print, flush=True)  # noqa: A001 - live progress
    workers = workers or max(1, min(8, (os.cpu_count() or 2)))
    t0 = time.time()
    k = dict(seeds=3, rounds=1500) if quick else {}
    print("[1/7] randomness ..."); exp1_randomness(out, seeds=5 if quick else 20)
    print("[2/7] clustering ..."); exp3_clustering(out, seeds=3 if quick else 10)
    print("[3/7] lifetime ..."); _, cl = exp4_lifetime(out, workers=workers, **k)
    print("[4/7] sensitivity ..."); exp4_sensitivity(out, workers=workers, **k)
    print("[5/7] tours ..."); exp5_tours(out, instances=3 if quick else 10)
    print("[6/7] mobile sink ..."); _, cm = exp5_mobile(out, workers=workers, seeds=1 if quick else 3, rounds=1000 if quick else 3000)
    print("[7/7] relay queue ..."); exp6_relay(out, workers=workers, **k)
    print("figures ..."); make_figures(out, cl, cm)
    print(f"done in {time.time() - t0:.0f} s -> {out}/")
