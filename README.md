# EDGF+

Connectivity-assured, buffer-aware clustering, cluster head rotation and mobile-sink rendezvous planning for wireless sensor networks.

Capstone project CPG 265, CSED, Thapar Institute of Engineering and Technology, Patiala.
Team: Akshat Goyal, Samarth Pandey, Harshendra Badal, Vaibhav Srivastva, Omkar Kumar.
Mentors: Dr. Anjula Mehto, Dr. Saif Nalband.

## Objectives and where they live

| # | Objective | Module | Key functions / classes |
|---|---|---|---|
| 1 | Stochastic deployment that passes KS, chi-square and autocorrelation tests, with no isolated node | `edgfplus/deployment.py` | `mt_deploy`, `relocate_isolated`, `randomness_tests`, `deploy`; EDGF baseline `edgf_lcg`, `edgf_grid` |
| 2 | Traffic engine with a 10-packet buffer per node | `edgfplus/traffic.py` | `TrafficEngine` |
| 3 | DBSCAN vs Mean-Shift clustering (fixed, range-aware h = R/2, k-distance) | `edgfplus/clustering.py` | `cluster`, `attach_noise_to_nearest`, `summarise` |
| 4 | Multi-objective CH selection (0.4 energy, 0.4 centrality, 0.2 free buffer) with re-election at 50% energy | `edgfplus/ch_selection.py` | `fitness`, `CHManager` |
| 5 | Mobile sink: rendezvous point selection with MOPSO-RPS (SPV encoding) and tour planning with an improved ACO | `edgfplus/mopso_rps.py`, `edgfplus/aco.py`, `edgfplus/mobile_sink.py` | `RPProblem`, `mopso_rps`, `aco_tour`, `plan_collection` |
| 6 | Relay queue at the cluster head (and an adaptive re-election trigger) | `edgfplus/traffic.py`, `edgfplus/ch_selection.py` | `RelayQueue`, `CHManager(adaptive=True)` |

`edgfplus/simulation.py` ties everything into one round-based simulator; `config.py` holds every parameter with the report's defaults.

## Install

Python 3.10 or newer.

```bash
pip install -r requirements.txt      # numpy, scipy, scikit-learn, matplotlib
pip install -e .                     # optional: installs the `edgfplus` command
python -m pytest -q                  # 20 tests, about 15 s
```

## Quick start

```bash
# Objective 1: deploy 100 nodes, relocate isolated ones, run the randomness tests
python -m edgfplus deploy -n 100 --seed 1
python -m edgfplus deploy -n 1000 --generator edgf_lcg      # the EDGF baseline, for comparison

# Objective 3: cluster
python -m edgfplus cluster -n 1000 --method dbscan --mode fixed        # collapses to 1 cluster
python -m edgfplus cluster -n 1000 --method meanshift --mode range     # 4-5 clusters

# Objectives 2 + 4: lifetime with the 40-40-20 rotation (static base station)
python -m edgfplus simulate -n 100 --policy fitness
python -m edgfplus simulate -n 100 --policy static

# Objective 5: mobile sink with MOPSO-RPS + ACO (use a larger field to see the benefit)
python -m edgfplus plan -n 300 --area 300
python -m edgfplus simulate -n 300 --area 300 --sink mobile --rounds 3000

# Objective 6: CH relay queue and adaptive trigger
python -m edgfplus simulate -n 100 --relay --relay-capacity 120 --relay-service 100
python -m edgfplus simulate -n 100 --adaptive

# Everything in the report, plus the new results
python -m edgfplus experiments                 # full run (~8 min on 2 cores)
python -m edgfplus experiments --quick         # ~2-3 min

# Interactive dashboard (needs a GUI matplotlib backend)
python -m edgfplus dashboard -n 100
```

Each command writes CSV files and a PNG into `--out` (default `output/`).

## Using it from Python

```python
from edgfplus import ScenarioConfig, run

cfg = ScenarioConfig(n_nodes=300, area=300.0, sink_mode="mobile", rounds=3000, seed=1)
result, positions, labels = run(cfg)
print(result.summary(cfg.rounds))     # FND, HND, LND, drop ratio, CH changes, tour latency
```

## Model summary

| Item | Value |
|---|---|
| Field, base station | 100 x 100 m (configurable), BS at (0, 0) |
| Initial energy, radio range | 2 J, R = 50 m |
| Radio model | First-order: E_elec 50 nJ/bit, eps_fs 10 pJ/bit/m^2, eps_mp 0.0013 pJ/bit/m^4, E_DA 5 nJ/bit, d0 = 87.7 m |
| Packet | 4000 bits |
| Traffic | Poisson, lambda = 6 packets/round; 10% chance per round of a 3x burst |
| Node buffer | 10 packets; extra packets are dropped and cost no energy |
| CH output | 10% of received bits (aggregation) |
| CH fitness | F = 0.4 E + 0.4 (1 - D) + 0.2 B, each min-max scaled within the cluster |
| Re-election | acting CH below 0.5 E0 (or 0.5 x its energy at election with `--adaptive`) |
| Relay queue | capacity 200, service 150 packets/round (configurable) |
| Mobile sink | 5 m/s, 2 s sojourn per RP, re-plan every 50 rounds, CH at most 3 hops from its RP |

### MOPSO-RPS details (Mehto et al., JNCA 195, 2021)

* **Candidates:** the current cluster heads (the paper uses the forwarding nodes of a directed spanning tree).
* **Objectives (minimised), paper Eqs. (1)-(3):** latency T = tour length / v (+ sojourn per RP); O = -(number of RPs), i.e. more RPs means less multi-hop forwarding; dl = standard deviation of RP data load.
* **Constraints, Eqs. (4)-(6):** an RP's per-round load must fit its buffer (`rp_buffer`, 200 packets); every CH within `max_rp_hops` hops of its RP.
* **Encoding / SPV:** position in [0, 4]^(K+1), velocity in [-4, 4]^(K+1) (paper Table 8). Gene 0 sets the number of RPs, k = 1 + floor(y0 / 4 * K); sorting the other K genes ascending (SPV rule) gives the order, and the first k candidates are RPs.
* **VPG:** invalid sets are repaired by adding the CH with the largest hop excess (or the farthest member of an overflowing RP), and the genes are rewritten to match.
* **Adaptive inertia weight, Eq. (10):** w_r = w_max - ((w_max - |log(((1/NFV)*0.6 + w_{r-1}*0.2)/2)|) / r_max) * r.
* **Leader:** roulette wheel over the archive (crowding-weighted); archive truncated by crowding distance; final pick = knee (closest to the ideal point).
* **Budget:** 40 particles; 250 iterations for one-off plans (`plan`, figures), 60 per re-plan inside the simulator (`mopso_iters`).
* **Re-selection:** every `rp_epoch` = 50 rounds, and on demand (>= 10 rounds apart) when an RP head drops below 50% of its energy at planning time.

### Improved ACO details

Heuristic from MOPSO-RPS Eq. (16), eta_ij = 1 / (d_ij + d_j0); MAX-MIN pheromone bounds; best-so-far pheromone update; 2-opt local search on each iteration's best tour; warm start from a nearest-neighbour tour. `aco_tour(..., heuristic="distance", local_search=False, warm_start=False)` gives a plain ACO for comparison.

## Reproducing the report

`python -m edgfplus experiments` writes these files to `results/`:

| File | Report table / figure |
|---|---|
| `exp1_randomness.*`, `exp1_isolated.*` | Table 6.1, connectivity numbers in 6.1 |
| `exp3_clustering.*` | Table 6.2 |
| `exp4_lifetime.*` | Table 6.3 (plus DBSCAN with and without noise attachment) |
| `exp4_sensitivity.*` | Table 6.4 (plus the adaptive trigger) |
| `exp5_tours.*` | New: ACO vs nearest neighbour vs 2-opt tour lengths |
| `exp5_mobile_sink.*` | New: static vs mobile sink on 100 m and 300 m fields |
| `exp6_relay_queue.*` | New: CH relay queue capacity sweep |
| `figures/fig1-7*.png` | Deployment, clustering, alive curves, RP tour, Pareto archive + inertia weight, ACO comparison |

All randomness is seeded, so the same command gives the same numbers. A regression test checks that FND for the static and 40-40-20 policies matches the report (46.6 and 525.0 rounds, N = 100, mean of 5 seeds).

## Simplifications to state in any write-up

* MAC-layer collisions, retransmissions and control-message energy are not modelled.
* Clustering runs once per deployment; heads rotate inside fixed clusters.
* In mobile-sink mode, a CH that is h hops from its RP is charged the energy of all h hops (relay energy is booked to the sender, not to the relay nodes).
* The EDGF baseline uses a re-created constant table, because the EDGF paper does not publish its full table.

## References

1. A. Mehto, S. Tapaswi, K. K. Pattanaik, "Multi-objective particle swarm optimization based rendezvous point selection for the energy and delay efficient networked wireless sensor data acquisition," *J. Netw. Comput. Appl.*, vol. 195, 103234, 2021.
2. D. K. Sah et al., "EDGF: Empirical dataset generation framework for wireless sensor networks," *Comput. Commun.*, vol. 180, pp. 48-56, 2021.
3. G. Sulakshana, G. R. Kamatam, "Energy-aware mobile sink visiting nodes selection using a mean-shift clustering strategy for data accumulation in WSNs," *Telecommun. Syst.*, vol. 84, no. 2, pp. 215-233, 2023.
4. M. Ester et al., "A density-based algorithm for discovering clusters in large spatial databases with noise," *Proc. KDD*, 1996.
5. D. Comaniciu, P. Meer, "Mean shift: A robust approach toward feature space analysis," *IEEE TPAMI*, vol. 24, no. 5, 2002.
6. W. B. Heinzelman et al., "An application-specific protocol architecture for wireless microsensor networks," *IEEE TWC*, vol. 1, no. 4, 2002.
7. C. A. Coello Coello et al., "Handling multiple objectives with particle swarm optimization," *IEEE TEVC*, vol. 8, no. 3, 2004.
8. M. Dorigo et al., "Ant colony optimization," *IEEE Comput. Intell. Mag.*, vol. 1, no. 4, 2006.
9. M. Matsumoto, T. Nishimura, "Mersenne twister," *ACM TOMACS*, vol. 8, no. 1, 1998.
