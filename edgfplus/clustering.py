"""Objective 3: unsupervised spatial clustering (DBSCAN vs Mean-Shift).

Modes
-----
* ``fixed``  - mid-semester settings on standardised coordinates
               (DBSCAN eps = 0.25, minPts = 4; Mean-Shift bandwidth estimated
               by scikit-learn with quantile 0.3)
* ``range``  - range-aware: Mean-Shift on raw coordinates with h = range_factor * R
               (default 0.5, i.e. h = R/2; for DBSCAN eps = range_factor * R in metres)
* ``kdist``  - DBSCAN eps from the knee of the sorted k-distance curve
"""
from __future__ import annotations

import numpy as np
from sklearn.cluster import DBSCAN, MeanShift, estimate_bandwidth
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler

NOISE = -1


def kdist_eps(Z: np.ndarray, k: int) -> float:
    """Knee of the sorted k-distance curve (point farthest from the chord)."""
    d = NearestNeighbors(n_neighbors=k + 1).fit(Z).kneighbors(Z)[0][:, -1]
    d = np.sort(d)
    if len(d) <= 2:
        return float(d[-1])
    x = np.linspace(0, 1, len(d))
    y = (d - d[0]) / (d[-1] - d[0] + 1e-12)
    return float(d[np.argmax(x - y)])


def cluster(P: np.ndarray, method: str = "meanshift", mode: str = "range",
            radio_range: float = 50.0, eps: float = 0.25, min_samples: int = 4,
            quantile: float = 0.3, attach_noise: bool = False,
            range_factor: float = 0.5) -> np.ndarray:
    """Cluster node positions. Returns one integer label per node (-1 = noise)."""
    method = method.lower()
    if method == "dbscan":
        if mode == "range":
            labels = DBSCAN(eps=radio_range * range_factor, min_samples=min_samples).fit_predict(P)
        else:
            Z = StandardScaler().fit_transform(P)
            if mode == "kdist":
                eps = kdist_eps(Z, min_samples)
            labels = DBSCAN(eps=eps, min_samples=min_samples).fit_predict(Z)
    elif method in ("meanshift", "ms", "mean-shift"):
        if mode == "range":
            labels = MeanShift(bandwidth=radio_range * range_factor, bin_seeding=True).fit_predict(P)
        else:
            Z = StandardScaler().fit_transform(P)
            bw = estimate_bandwidth(Z, quantile=quantile, random_state=0)
            labels = MeanShift(bandwidth=bw, bin_seeding=True).fit_predict(Z)
    else:
        raise ValueError(f"unknown clustering method: {method}")
    if attach_noise:
        labels = attach_noise_to_nearest(P, labels)
    return labels


def attach_noise_to_nearest(P: np.ndarray, labels: np.ndarray) -> np.ndarray:
    """Give each noise node the label of its nearest clustered node."""
    labels = labels.copy()
    clustered = np.where(labels != NOISE)[0]
    noise = np.where(labels == NOISE)[0]
    if len(clustered) == 0 or len(noise) == 0:
        return labels
    d = np.linalg.norm(P[noise][:, None] - P[clustered][None], axis=2)
    labels[noise] = labels[clustered[np.argmin(d, axis=1)]]
    return labels


def summarise(labels: np.ndarray) -> dict:
    """Number of clusters, noise share (%), and cluster sizes."""
    ids = sorted(set(labels) - {NOISE})
    return {
        "clusters": len(ids),
        "noise_pct": float((labels == NOISE).mean() * 100),
        "sizes": [int((labels == c).sum()) for c in ids],
    }
