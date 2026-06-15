"""
large_generator.py
==================
Memory-efficient TSP instances for the **large-scale regime** (Part 2),
where storing an explicit n × n distance matrix is no longer affordable.

Why a separate class?
---------------------
The small-scale ``TSPInstance`` in ``generator.py`` materialises a dense
``dist_matrix`` because that's what LKH and our small-n baselines /
GNN-heatmap pipeline want. That's fine up to ~5 000 nodes (dense float64
is 200 MB at n = 5 000, 800 MB at n = 10 000) and unworkable beyond.

For Part 2 we need to scale to **n in the 10 k – 100 k range**. At those
sizes:

* The dense matrix doesn't fit. We store only the (n × 2) coordinate
  array and recompute distances on the fly.
* Distance queries come in three patterns and ``LargeTSPInstance.dist``
  vectorises all three:
    - scalar (i, j) → scalar
    - parallel arrays (i[k], j[k]) → array of length k  (used by
      ``tour_length`` and per-segment cost)
    - one source, many destinations (i, j[:]) → broadcast
      (used by greedy NN heuristics)
* Decomposition heuristics like POPMUSIC and Or-opt only ever look at a
  node's local neighbourhood. We cache that neighbourhood as a k-NN
  index built once with a kd-tree (``self.knn(k)``).

Public API
----------
* ``LargeTSPInstance``    — dataclass with ``coords``, ``dist(i, j)``,
                            ``tour_length(tour)``, ``knn(k)``,
                            ``sub_dist(nodes)``.
* ``random_uniform_large``    — uniform points in a square.
* ``random_clustered_large``  — Gaussian-blob mixture (city-like).
* ``random_mixture_large``    — uniform background + dense hotspots,
                                a stress test for any clustering-based
                                decomposition.
* ``nearest_neighbor_tour_large`` — kd-tree-based greedy NN tour,
                                    workable up to n ~ 10^5.
* ``to_dense_instance``       — convert to the small-scale
                                ``TSPInstance`` (only safe for small n).
"""

from __future__ import annotations

import dataclasses
from dataclasses import dataclass, field
from typing import Any, Dict, Optional, Union

import numpy as np

from .generator import TSPInstance


# --------------------------------------------------------------------------- #
# Core large-scale data structure
# --------------------------------------------------------------------------- #

@dataclass
class LargeTSPInstance:
    """A TSP instance designed for n in the thousands or higher.

    Stores only the ``(n, 2)`` coordinates plus optional metadata.
    Distances are computed lazily on demand, so the memory footprint is
    O(n) instead of O(n²).

    Attributes
    ----------
    coords : np.ndarray, shape (n, 2)
        Point coordinates. Currently we assume Euclidean geometry — the
        heuristics in this file don't care about geographic projection.
    name : str
        Human-readable identifier.
    extra : dict
        Free-form metadata bucket (mirrors ``TSPInstance.extra``).
    """

    coords: np.ndarray
    name: str = "large_tsp"
    extra: Dict[str, Any] = field(default_factory=dict)

    # Lazy caches (not part of the dataclass init signature)
    _kdtree: Any = field(default=None, init=False, repr=False, compare=False)
    _knn_cache: Dict[int, np.ndarray] = field(
        default_factory=dict, init=False, repr=False, compare=False
    )

    @property
    def n(self) -> int:
        return self.coords.shape[0]

    # ------------------------------------------------------------------ #
    # Distance access (vectorised; handles scalar / parallel / broadcast)
    # ------------------------------------------------------------------ #

    def dist(
        self,
        i: Union[int, np.ndarray],
        j: Union[int, np.ndarray],
    ) -> Union[float, np.ndarray]:
        """Euclidean distance between node(s) ``i`` and node(s) ``j``.

        Supports three usage patterns:

        * ``dist(i, j)`` with both scalar → scalar float
        * ``dist(arr_i, arr_j)`` with same-shape arrays → element-wise
          array (e.g. consecutive tour edges)
        * ``dist(i, arr_j)`` or ``dist(arr_i, j)`` → broadcasted
          one-to-many (e.g. NN search from a single source)
        """
        a = self.coords[i]
        b = self.coords[j]
        diff = a - b
        if diff.ndim == 0:                          # impossible but defensive
            return float(abs(diff))
        if diff.ndim == 1:                          # both were scalar
            return float(np.sqrt((diff ** 2).sum()))
        return np.sqrt((diff ** 2).sum(axis=-1))    # parallel / broadcast

    def tour_length(self, tour: np.ndarray) -> float:
        """Total length of the closed tour, computed without materialising
        the full distance matrix."""
        tour = np.asarray(tour)
        nxt = np.roll(tour, -1)
        return float(self.dist(tour, nxt).sum())

    def sub_dist(self, nodes: np.ndarray) -> np.ndarray:
        """Dense distance matrix over a *subset* of nodes.

        This is the only place where we deliberately materialise a small
        dense matrix — it's how POPMUSIC feeds a subproblem to an exact
        sub-solver (Held-Karp DP). Caller is responsible for keeping the
        subset small (typically R ≤ 20).
        """
        nodes = np.asarray(nodes, dtype=np.int64)
        diff = self.coords[nodes][:, None, :] - self.coords[nodes][None, :, :]
        return np.sqrt((diff ** 2).sum(axis=-1))

    # ------------------------------------------------------------------ #
    # k-NN index (cached). Used by neighbour-list heuristics.
    # ------------------------------------------------------------------ #

    def knn(self, k: int) -> np.ndarray:
        """Indices of the k closest other nodes for every node.

        Returns
        -------
        np.ndarray, shape (n, k)
            ``out[i, :]`` lists the ``k`` nearest neighbours of node
            ``i``, excluding ``i`` itself, in increasing-distance order.
        """
        if k in self._knn_cache:
            return self._knn_cache[k]

        if self._kdtree is None:
            from scipy.spatial import cKDTree
            self._kdtree = cKDTree(self.coords)

        # query k+1 so we can drop the self-hit (always the first result)
        _, idx = self._kdtree.query(self.coords, k=k + 1)
        idx = idx[:, 1:]                            # (n, k)
        self._knn_cache[k] = idx
        return idx

    def summary(self) -> str:
        return (
            f"LargeTSPInstance(name={self.name!r}, n={self.n}, "
            f"extra_keys={list(self.extra.keys())})"
        )


# --------------------------------------------------------------------------- #
# Generators
# --------------------------------------------------------------------------- #

def random_uniform_large(
    n: int,
    seed: Optional[int] = None,
    low: float = 0.0,
    high: float = 1_000.0,
    name: Optional[str] = None,
) -> LargeTSPInstance:
    """Uniform random points in a [low, high] × [low, high] square.

    The large-n analogue of ``random_uniform_instance``. Useful as a
    "no spatial structure" stress test for decomposition heuristics —
    they have no clustering to exploit, so improvement comes purely
    from local edge swaps.
    """
    rng = np.random.default_rng(seed)
    coords = rng.uniform(low, high, size=(n, 2))
    return LargeTSPInstance(
        coords=coords,
        name=name or f"uniform_n{n}_s{seed}",
        extra={"seed": seed, "low": low, "high": high, "kind": "uniform"},
    )


def random_clustered_large(
    n: int,
    n_clusters: int = 20,
    cluster_std: float = 25.0,
    seed: Optional[int] = None,
    low: float = 0.0,
    high: float = 1_000.0,
    name: Optional[str] = None,
) -> LargeTSPInstance:
    """A balanced mixture of Gaussian blobs ("city-like" density).

    Good test bed for clustering-based decomposition: a smart heuristic
    should detect the blobs and rip-and-reorder them, whereas a naive
    one should still work but waste effort crossing blob boundaries.
    ``extra["cluster_labels"]`` holds the generating cluster for each
    node (ground truth).
    """
    rng = np.random.default_rng(seed)

    centers = rng.uniform(low + cluster_std, high - cluster_std,
                          size=(n_clusters, 2))
    labels = rng.integers(0, n_clusters, size=n)
    coords = centers[labels] + rng.normal(scale=cluster_std, size=(n, 2))
    coords = np.clip(coords, low, high)

    return LargeTSPInstance(
        coords=coords,
        name=name or f"clustered_n{n}_k{n_clusters}_s{seed}",
        extra={
            "seed": seed, "low": low, "high": high,
            "cluster_labels": labels, "cluster_centers": centers,
            "kind": "clustered",
        },
    )


def random_mixture_large(
    n: int,
    n_hotspots: int = 8,
    hotspot_fraction: float = 0.6,
    hotspot_std: float = 20.0,
    seed: Optional[int] = None,
    low: float = 0.0,
    high: float = 1_000.0,
    name: Optional[str] = None,
) -> LargeTSPInstance:
    """Uniform "rural" background + dense Gaussian "city" hotspots.

    Mirrors the structure of real-world routing problems (sparse rural
    cities, dense urban ones). The fraction of nodes drawn from the
    hotspots is ``hotspot_fraction``; the rest are uniform.
    Stresses any decomposition that assumes uniform density.
    """
    rng = np.random.default_rng(seed)

    n_hot = int(round(hotspot_fraction * n))
    n_uniform = n - n_hot

    centers = rng.uniform(low + hotspot_std, high - hotspot_std,
                          size=(n_hotspots, 2))
    hot_labels = rng.integers(0, n_hotspots, size=n_hot)
    hot_coords = centers[hot_labels] + rng.normal(scale=hotspot_std,
                                                  size=(n_hot, 2))

    uniform_coords = rng.uniform(low, high, size=(n_uniform, 2))

    coords = np.concatenate([hot_coords, uniform_coords], axis=0)
    coords = np.clip(coords, low, high)
    labels = np.concatenate([hot_labels, np.full(n_uniform, -1)])

    # Shuffle so that the hotspot/uniform split isn't index-correlated
    perm = rng.permutation(n)
    coords = coords[perm]
    labels = labels[perm]

    return LargeTSPInstance(
        coords=coords,
        name=name or f"mixture_n{n}_h{n_hotspots}_s{seed}",
        extra={
            "seed": seed, "low": low, "high": high,
            "hotspot_centers": centers, "hotspot_labels": labels,
            "hotspot_fraction": hotspot_fraction, "kind": "mixture",
        },
    )


# --------------------------------------------------------------------------- #
# Greedy nearest-neighbour tour (kd-tree based, O(n log n) amortised)
# --------------------------------------------------------------------------- #

def nearest_neighbor_tour_large(
    inst: LargeTSPInstance,
    start: int = 0,
    candidates_per_step: int = 16,
) -> np.ndarray:
    """Greedy NN tour using a kd-tree, suitable for very large n.

    Algorithm
    ---------
    At each step we ask the kd-tree for the ``candidates_per_step``
    nearest neighbours of the current node and step to the closest
    *unvisited* one. If they're all visited (happens late in the tour
    when the local neighbourhood is exhausted), we widen the search.

    Time
    ----
    Average case ~O(n log n) for a uniform distribution. Worst case
    O(n²) if the neighbour widening cascades, but this is very rare in
    practice for k ≥ 16.

    Parameters
    ----------
    candidates_per_step : int
        Initial neighbour widow. The widow doubles until an unvisited
        neighbour is found.
    """
    from scipy.spatial import cKDTree

    n = inst.n
    if inst._kdtree is None:
        inst._kdtree = cKDTree(inst.coords)
    tree = inst._kdtree

    visited = np.zeros(n, dtype=bool)
    tour = np.empty(n, dtype=np.int64)
    tour[0] = start
    visited[start] = True
    cur = start

    for step in range(1, n):
        k = min(candidates_per_step, n)
        nxt = -1
        while True:
            _, idx = tree.query(inst.coords[cur], k=k)
            idx = np.atleast_1d(idx)
            for cand in idx:
                if not visited[cand]:
                    nxt = int(cand)
                    break
            if nxt != -1:
                break
            # All k nearest were visited — widen search.
            if k >= n:
                # Should be unreachable but guard against pathological cases.
                unvisited = np.where(~visited)[0]
                nxt = int(unvisited[0])
                break
            k = min(k * 2, n)

        tour[step] = nxt
        visited[nxt] = True
        cur = nxt

    return tour


# --------------------------------------------------------------------------- #
# Bridge to the small-scale TSPInstance (for sanity-checking on small n)
# --------------------------------------------------------------------------- #

def to_dense_instance(inst: LargeTSPInstance, name: Optional[str] = None) -> TSPInstance:
    """Materialise the dense distance matrix and return a ``TSPInstance``.

    **Only call this when n is small enough that the dense matrix fits.**
    Useful for comparing a POPMUSIC tour against the LKH oracle on a
    small subproblem.
    """
    coords = inst.coords
    diff = coords[:, None, :] - coords[None, :, :]
    dist = np.sqrt((diff ** 2).sum(axis=-1))
    return TSPInstance(
        coords=coords,
        dist_matrix=dist,
        name=name or inst.name,
        kind="planar",
        extra=dict(inst.extra),
    )


# --------------------------------------------------------------------------- #
# Self-test
# --------------------------------------------------------------------------- #

if __name__ == "__main__":
    import time

    for gen, kw in [
        (random_uniform_large,   {"n": 5_000}),
        (random_clustered_large, {"n": 5_000, "n_clusters": 30}),
        (random_mixture_large,   {"n": 5_000, "n_hotspots": 12}),
    ]:
        inst = gen(seed=0, **kw)
        t0 = time.time()
        tour = nearest_neighbor_tour_large(inst)
        nn_t = time.time() - t0
        length = inst.tour_length(tour)
        print(f"{inst.summary():70s}  NN-tour len={length:10.1f}  ({nn_t:.2f}s)")
