"""Unit and regression tests: python -m pytest -q"""
import numpy as np
import pytest

from edgfplus import (ScenarioConfig, RadioModel, mt_deploy, edgf_lcg, edgf_grid, relocate_isolated,
                      randomness_tests, cluster, summarise, fitness, CHManager, TrafficEngine,
                      RelayQueue, simulate, RPProblem, mopso_rps, aco_tour, plan_collection)
from edgfplus.deployment import degrees, is_connected, deploy, passes
from edgfplus.energy import tx_energy, rx_energy
from edgfplus.mopso_rps import two_opt, tour_length
from edgfplus.aco import nearest_neighbour_tour


# ---------------- energy
def test_radio_crossover_distance():
    assert RadioModel().d0 == pytest.approx(87.7, abs=0.1)


def test_tx_energy_free_space_and_multipath():
    r = RadioModel()
    assert tx_energy(4000, 30, r) == pytest.approx(4000 * (50e-9 + 10e-12 * 900))
    assert tx_energy(4000, 100, r) == pytest.approx(4000 * (50e-9 + 0.0013e-12 * 1e8))
    assert rx_energy(4000, r) == pytest.approx(2e-4)


# ---------------- Objective 1
def test_mt_deploy_reproducible_and_in_field():
    a, b = mt_deploy(200, 7), mt_deploy(200, 7)
    assert np.array_equal(a, b)
    assert a.min() >= 0 and a.max() <= 100
    assert not np.array_equal(a, mt_deploy(200, 8))


def test_relocation_removes_isolated_nodes():
    P = mt_deploy(100, 3)
    assert (degrees(P, 10) == 0).sum() > 0
    Q, moved = relocate_isolated(P, 3, radio_range=10)
    assert moved > 0 and (degrees(Q, 10) == 0).sum() == 0


def test_mt_passes_more_often_than_edgf_lcg():
    mt = np.mean([passes(randomness_tests(mt_deploy(1000, s)))["ks"] for s in range(1, 11)])
    lcg = np.mean([passes(randomness_tests(edgf_lcg(1000, s)))["ks"] for s in range(1, 11)])
    assert mt >= 0.7 and lcg <= 0.1


def test_edgf_grid_repeats_quadrants():
    G = edgf_grid(100, 3)
    q = G[:25]
    assert np.allclose(G[25:50] - q, 50.0)


def test_deploy_is_connected():
    assert deploy(100, 1).connected


# ---------------- Objective 3
def test_dbscan_fixed_discards_most_sparse_nodes():
    P, _ = relocate_isolated(mt_deploy(100, 1), 1)
    assert summarise(cluster(P, "dbscan", "fixed"))["noise_pct"] > 40


def test_range_aware_meanshift_is_density_stable():
    counts = [summarise(cluster(relocate_isolated(mt_deploy(n, 1), 1)[0], "meanshift", "range"))["clusters"]
              for n in (100, 1000)]
    assert all(3 <= c <= 7 for c in counts)


def test_attach_noise_leaves_no_noise():
    P, _ = relocate_isolated(mt_deploy(100, 1), 1)
    lab = cluster(P, "dbscan", "fixed", attach_noise=True)
    assert (lab == -1).sum() == 0


# ---------------- Objective 2 / 6
def test_traffic_buffer_limit():
    eng = TrafficEngine(500, rate=12, buffer_size=10, burst_prob=0, rng=np.random.default_rng(0))
    T, eff, drop = eng.step(np.ones(500, bool))
    assert eff.max() <= 10 and np.array_equal(T, eff + drop) and drop.sum() > 0


def test_dead_nodes_generate_nothing():
    eng = TrafficEngine(10, rng=np.random.default_rng(0))
    T, _, _ = eng.step(np.zeros(10, bool))
    assert T.sum() == 0


def test_relay_queue_capacity_and_service():
    q = RelayQueue(capacity=100, service=60)
    assert q.offer(150) == 100 and q.dropped_total == 50
    assert q.serve() == 60 and q.backlog == 40
    assert q.offer(100) == 60


# ---------------- Objective 4
def test_fitness_prefers_high_energy_central_node():
    P = np.array([[0, 0], [10, 0], [5, 0]], float)
    E = np.array([2.0, 2.0, 2.0])
    f = fitness(P, E, np.zeros(3), np.arange(3))
    assert np.argmax(f) == 2
    E[2] = 0
    assert np.isneginf(fitness(P, E, np.zeros(3), np.arange(3))[2])


def test_reproduces_report_lifetime_numbers():
    """Regression: mean of 5 seeds, N = 100, range-aware Mean-Shift (report Table 6.3)."""
    out = {}
    for pol in ("static", "fitness"):
        fnd = []
        for s in range(1, 6):
            P, _ = relocate_isolated(mt_deploy(100, s), s)
            lab = cluster(P, "meanshift", "range")
            fnd.append(simulate(P, lab, ScenarioConfig(seed=s, ch_policy=pol, rounds=700)).fnd)
        out[pol] = np.mean(fnd)
    assert out["static"] == pytest.approx(46.6)
    assert out["fitness"] == pytest.approx(525.0)


# ---------------- Objective 5
def test_two_opt_never_worse_than_nn():
    pts = np.random.default_rng(1).uniform(0, 100, (20, 2))
    D = np.linalg.norm(pts[:, None] - pts[None], axis=2)
    t = nearest_neighbour_tour(D)
    assert tour_length(two_opt(t, D), D) <= tour_length(t, D) + 1e-9


def test_aco_tour_is_valid_and_competitive():
    pts = np.random.default_rng(2).uniform(0, 300, (15, 2))
    res = aco_tour(pts, iters=40, seed=0)
    assert res.order[0] == 0 and sorted(res.order) == list(range(15))
    D = np.linalg.norm(pts[:, None] - pts[None], axis=2)
    assert res.length <= tour_length(nearest_neighbour_tour(D), D) + 1e-9


def test_spv_decoding():
    prob = RPProblem(np.random.default_rng(0).uniform(0, 100, (5, 2)), np.ones(5), np.zeros(2))
    rps = prob.decode(np.array([1.56, 0.9, 0.1, 0.5, 0.3, 0.7]))
    assert list(rps) == [1, 3]      # k = 1 + floor(1.56/4*5) = 2; smallest keys -> candidates 1, 3


def test_mopso_respects_hop_constraint():
    pos = np.random.default_rng(3).uniform(0, 300, (20, 2))
    prob = RPProblem(pos, np.full(20, 1000.0), np.zeros(2), radio_range=50, max_hops=2)
    sol = mopso_rps(prob, n_particles=20, iters=30, seed=0)
    assert sol.violation == 0 and 1 <= len(sol.rps) <= 20 and len(sol.archive) >= 1


def test_mobile_sink_beats_static_on_large_field():
    dep = deploy(150, 1, 300.0, 50.0)
    lab = cluster(dep.positions, "meanshift", "range")
    st = simulate(dep.positions, lab, ScenarioConfig(n_nodes=150, area=300.0, seed=1, rounds=300))
    mo = simulate(dep.positions, lab, ScenarioConfig(n_nodes=150, area=300.0, seed=1, rounds=300, sink_mode="mobile"))
    assert (mo.alive[-1] if len(mo.alive) else 0) > (st.alive[-1] if len(st.alive) else 0)
    assert mo.mean_latency is not None and mo.mean_latency > 0
