"""
baselines.py
============
Simple, fast baseline tour-construction heuristics, used as a sanity
check / lower bar that any ML approach should beat.

These deliberately avoid any external dependencies (no LKH, no ML) -
they're pure numpy and O(n^2) at worst, so they're useful even at a
few thousand nodes.
"""

from __future__ import annotations

import numpy as np

from .generator import TSPInstance


def nearest_neighbor_tour(inst: TSPInstance, start: int = 0) -> np.ndarray:
    """Classic greedy nearest-neighbor construction.

    Starting from `start`, repeatedly move to the closest unvisited
    node. O(n^2) time, O(n) space.
    """
    n = inst.n
    dist = inst.dist_matrix
    visited = np.zeros(n, dtype=bool)
    tour = np.empty(n, dtype=int)

    current = start
    visited[current] = True
    tour[0] = current

    for i in range(1, n):
        d = dist[current].copy()
        d[visited] = np.inf
        nxt = int(np.argmin(d))
        tour[i] = nxt
        visited[nxt] = True
        current = nxt

    return tour


def two_opt(inst: TSPInstance, tour: np.ndarray, max_iters: int = 1000) -> np.ndarray:
    """A basic full 2-opt local search (first-improvement).

    O(n^2) per pass. Fine up to a few hundred / low-thousands nodes for
    a handful of passes; for larger instances restrict to a candidate
    neighbour list instead of scanning all pairs.

    Parameters
    ----------
    max_iters : int
        Maximum number of full improvement passes over the tour.
    """
    n = inst.n
    dist = inst.dist_matrix
    tour = tour.copy()

    for _ in range(max_iters):
        improved = False
        for i in range(n - 1):
            a, b = tour[i], tour[i + 1]
            for j in range(i + 2, n):
                c = tour[j]
                d_node = tour[(j + 1) % n]
                if d_node == a:
                    continue
                old = dist[a, b] + dist[c, d_node]
                new = dist[a, c] + dist[b, d_node]
                if new < old - 1e-9:
                    tour[i + 1:j + 1] = tour[i + 1:j + 1][::-1]
                    improved = True
        if not improved:
            break

    return tour


if __name__ == "__main__":
    from .generator import random_uniform_instance

    inst = random_uniform_instance(n=50, seed=0, name="selftest_n50")
    nn_tour = nearest_neighbor_tour(inst)
    print("NN tour length:", inst.tour_length(nn_tour))

    opt_tour = two_opt(inst, nn_tour)
    print("NN + 2-opt tour length:", inst.tour_length(opt_tour))
