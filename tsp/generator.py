"""
generator.py
============
Efficient, extensible generation of Travelling Salesman Problem (TSP)
instances.

Design goals
------------
- A single `TSPInstance` dataclass represents *any* TSP instance,
  whether it's purely random points in a unit square, or coordinates
  pulled from a real geography (cities, lat/lon, etc).
- Generators are simple functions that return a `TSPInstance`. This
  keeps things composable: a "geography" generator can call the
  "random" generator internally, perturb it, add extra features, etc.
- The `extra` dict on `TSPInstance` is a free-form bucket for any
  additional per-node or per-instance metadata you want to carry
  through to later stages (e.g. ML feature engineering, plotting,
  cluster labels, road-type info...). This is the main extension point
  for increased complexity later (Part 2 / Part 3 of the assignment).

Distance matrix
----------------
By default we use Euclidean distance. For geography-based instances,
we optionally use the Haversine (great-circle) distance on lat/lon
coordinates, which is what you'd want for real-world distances.
"""

from __future__ import annotations

import dataclasses
from dataclasses import dataclass, field
from typing import Optional, Dict, Any, Callable

import numpy as np


# --------------------------------------------------------------------------- #
# Core data structure
# --------------------------------------------------------------------------- #

@dataclass
class TSPInstance:
    """A single TSP instance.

    Attributes
    ----------
    coords : np.ndarray, shape (n, 2)
        Node coordinates. For "planar" instances these are (x, y) in
        arbitrary units. For "geo" instances these are (lon, lat) in
        degrees.
    dist_matrix : np.ndarray, shape (n, n)
        Symmetric matrix of pairwise distances/costs used by the solver.
    name : str
        A human-readable identifier for the instance.
    kind : str
        "planar" (Euclidean unit-square style) or "geo" (lat/lon, real
        world). Used by downstream code (plotting, solvers) to decide
        how to interpret `coords`.
    extra : dict
        Free-form metadata. Useful keys you might add later:
          - "labels": cluster / district labels per node
          - "names": human-readable place names per node
          - "weights": per-node demand/priority (for future VRP-style
            extensions)
          - "seed": the RNG seed used to generate this instance
    """

    coords: np.ndarray
    dist_matrix: np.ndarray
    name: str = "tsp_instance"
    kind: str = "planar"
    extra: Dict[str, Any] = field(default_factory=dict)

    @property
    def n(self) -> int:
        return self.coords.shape[0]

    def tour_length(self, tour: np.ndarray) -> float:
        """Compute the total length of a closed tour.

        Parameters
        ----------
        tour : array-like of int
            A permutation of [0, n-1] representing visit order. The
            tour is assumed to return to its starting node.
        """
        tour = np.asarray(tour)
        nxt = np.roll(tour, -1)
        return float(self.dist_matrix[tour, nxt].sum())

    def summary(self) -> str:
        return (
            f"TSPInstance(name={self.name!r}, kind={self.kind!r}, "
            f"n={self.n}, extra_keys={list(self.extra.keys())})"
        )


# --------------------------------------------------------------------------- #
# Distance helpers
# --------------------------------------------------------------------------- #

def euclidean_distance_matrix(coords: np.ndarray) -> np.ndarray:
    """Pairwise Euclidean distance matrix, shape (n, n)."""
    diff = coords[:, None, :] - coords[None, :, :]
    return np.sqrt((diff ** 2).sum(axis=-1))


def haversine_distance_matrix(coords: np.ndarray) -> np.ndarray:
    """Pairwise great-circle distance matrix (in km).

    Parameters
    ----------
    coords : np.ndarray, shape (n, 2)
        Columns are (lon, lat) in degrees.
    """
    lon = np.radians(coords[:, 0])
    lat = np.radians(coords[:, 1])

    lat1 = lat[:, None]
    lat2 = lat[None, :]
    dlat = lat2 - lat1
    dlon = lon[None, :] - lon[:, None]

    a = np.sin(dlat / 2.0) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin(dlon / 2.0) ** 2
    c = 2 * np.arcsin(np.sqrt(np.clip(a, 0, 1)))

    earth_radius_km = 6371.0088
    return earth_radius_km * c


# --------------------------------------------------------------------------- #
# Generators
# --------------------------------------------------------------------------- #

def random_uniform_instance(
    n: int,
    seed: Optional[int] = None,
    low: float = 0.0,
    high: float = 1000.0,
    name: Optional[str] = None,
) -> TSPInstance:
    """Generate `n` points uniformly at random in a [low, high]^2 square.

    This is the simplest possible "base case" generator: pure random
    Euclidean TSP, the standard benchmark setup used in most TSP-ML
    papers (e.g. Kool et al., Joshi et al.).

    Parameters
    ----------
    n : int
        Number of nodes (cities).
    seed : int, optional
        RNG seed for reproducibility.
    low, high : float
        Coordinates are drawn uniformly from [low, high].
    name : str, optional
        Override the auto-generated instance name.

    Returns
    -------
    TSPInstance
    """
    rng = np.random.default_rng(seed)
    coords = rng.uniform(low, high, size=(n, 2))
    dist = euclidean_distance_matrix(coords)

    return TSPInstance(
        coords=coords,
        dist_matrix=dist,
        name=name or f"random_n{n}_seed{seed}",
        kind="planar",
        extra={"seed": seed, "low": low, "high": high},
    )


def random_clustered_instance(
    n: int,
    n_clusters: int = 5,
    cluster_std: float = 30.0,
    seed: Optional[int] = None,
    low: float = 0.0,
    high: float = 1000.0,
    name: Optional[str] = None,
) -> TSPInstance:
    """Generate `n` points drawn from `n_clusters` Gaussian blobs.

    Useful as a quick proxy for "city-like" spatial structure (dense
    centres with sparser surroundings) without needing real geographic
    data. Good for stress-testing clustering-based decomposition
    approaches (k-means / strip / POPMUSIC-style) before moving to a
    full geography.

    Returns
    -------
    TSPInstance
        `extra["cluster_labels"]` gives the generating cluster index
        for each node (ground truth, useful for sanity-checking your
        own clustering later).
    """
    rng = np.random.default_rng(seed)

    centers = rng.uniform(low + cluster_std, high - cluster_std, size=(n_clusters, 2))
    # Assign each node to a cluster (roughly balanced)
    labels = rng.integers(0, n_clusters, size=n)

    coords = centers[labels] + rng.normal(scale=cluster_std, size=(n, 2))
    coords = np.clip(coords, low, high)

    dist = euclidean_distance_matrix(coords)

    return TSPInstance(
        coords=coords,
        dist_matrix=dist,
        name=name or f"clustered_n{n}_k{n_clusters}_seed{seed}",
        kind="planar",
        extra={
            "seed": seed,
            "low": low,
            "high": high,
            "cluster_labels": labels,
            "cluster_centers": centers,
        },
    )


def batch_generate(
    generator_fn: Callable[..., TSPInstance],
    n_instances: int,
    base_seed: int = 0,
    **kwargs,
) -> list[TSPInstance]:
    """Generate a batch of instances with `generator_fn`, varying the seed.

    Handy for producing training sets, e.g.::

        train_set = batch_generate(random_uniform_instance, 1000, n=50, base_seed=42)
    """
    instances = []
    for i in range(n_instances):
        inst = generator_fn(seed=base_seed + i, **kwargs)
        instances.append(inst)
    return instances


# --------------------------------------------------------------------------- #
# Convenience: quick sanity check when run directly
# --------------------------------------------------------------------------- #

if __name__ == "__main__":
    inst = random_uniform_instance(n=10, seed=0)
    print(inst.summary())
    print("coords:\n", inst.coords)
    print("dist_matrix:\n", inst.dist_matrix.round(1))

    trivial_tour = np.arange(inst.n)
    print("naive tour length:", inst.tour_length(trivial_tour))
