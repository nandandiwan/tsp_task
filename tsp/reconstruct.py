"""
reconstruct.py
==============
Turn a per-edge probability heatmap (output of `EdgeMLP` / `TSPGNN`)
into a valid Hamiltonian cycle (a tour visiting every node exactly
once).

Algorithm: greedy edge insertion
---------------------------------
1. Sort all candidate edges by predicted probability, descending.
2. Walk down the list, adding an edge (i, j) if:
     - neither i nor j already has degree 2, and
     - adding it wouldn't close a cycle of length < n (i.e. i and j
       aren't already in the same component) - UNLESS it's the very
       last edge needed to close the full tour.
3. After this pass, most nodes are connected into one or more paths.
   Any remaining "loose ends" (nodes with degree < 2) are stitched
   together greedily by nearest-neighbour distance, respecting the
   same degree/cycle constraints, until a single Hamiltonian cycle
   remains.

This is the same idea used in GNN-based TSP papers (e.g. Joshi et al.
2019) - the heatmap gives you *candidates*, a cheap constructive
heuristic turns them into a feasible tour. Optionally follow up with
2-opt (see `baselines.py`) to clean up the stitched edges.
"""

from __future__ import annotations

import numpy as np
import torch

from .generator import TSPInstance


class _UnionFind:
    def __init__(self, n: int):
        self.parent = list(range(n))

    def find(self, x: int) -> int:
        while self.parent[x] != x:
            self.parent[x] = self.parent[self.parent[x]]
            x = self.parent[x]
        return x

    def union(self, a: int, b: int):
        self.parent[self.find(a)] = self.find(b)


def greedy_reconstruct(graph: dict, logits: torch.Tensor) -> np.ndarray:
    """Reconstruct a tour from edge logits.

    Parameters
    ----------
    graph : dict
        A graph dict from `instance_to_graph` (needs `n` and `edge_index`).
    logits : torch.Tensor, shape (E,)
        Raw model outputs (pre-sigmoid) for each candidate edge.

    Returns
    -------
    np.ndarray, shape (n,)
        A permutation of [0, n-1] representing the reconstructed tour.
    """
    n = graph["n"]
    edge_index = graph["edge_index"].cpu().numpy()
    probs = torch.sigmoid(logits).detach().cpu().numpy()

    adj = [[] for _ in range(n)]
    degree = np.zeros(n, dtype=int)
    uf = _UnionFind(n)
    edges_added = 0

    # --- Pass 1: greedily add high-probability candidate edges --- #
    order = np.argsort(-probs)
    for e in order:
        i, j = int(edge_index[0, e]), int(edge_index[1, e])
        if i == j or degree[i] >= 2 or degree[j] >= 2:
            continue
        same_component = uf.find(i) == uf.find(j)
        if same_component and edges_added < n - 1:
            continue  # would close a sub-cycle too early
        if same_component and edges_added == n - 1:
            pass  # this would be the final closing edge - handled in pass 2
        adj[i].append(j)
        adj[j].append(i)
        degree[i] += 1
        degree[j] += 1
        if not same_component:
            uf.union(i, j)
        edges_added += 1
        if edges_added == n:
            break

    # --- Pass 2: stitch remaining loose ends by nearest distance --- #
    inst: TSPInstance = graph["instance"]
    dist = inst.dist_matrix

    while edges_added < n:
        endpoints = [v for v in range(n) if degree[v] < 2]
        best = None  # (dist, a, b)
        for a in endpoints:
            for b in endpoints:
                if a >= b or degree[a] >= 2 or degree[b] >= 2:
                    continue
                same_component = uf.find(a) == uf.find(b)
                if same_component and edges_added < n - 1:
                    continue
                d = dist[a, b]
                if best is None or d < best[0]:
                    best = (d, a, b)

        if best is None:
            # Shouldn't happen for a connected candidate graph, but
            # guard against pathological cases.
            break

        _, a, b = best
        adj[a].append(b)
        adj[b].append(a)
        degree[a] += 1
        degree[b] += 1
        uf.union(a, b)
        edges_added += 1

    # --- Walk the adjacency list to produce a visiting order --- #
    tour = [0]
    visited = {0}
    prev, cur = -1, 0
    while len(tour) < n:
        candidates = [v for v in adj[cur] if v != prev]
        nxt = None
        for v in candidates:
            if v not in visited:
                nxt = v
                break
        if nxt is None:
            # Dead end (shouldn't normally happen) - pick any unvisited node
            remaining = [v for v in range(n) if v not in visited]
            nxt = remaining[0]
        tour.append(nxt)
        visited.add(nxt)
        prev, cur = cur, nxt

    return np.array(tour, dtype=int)
