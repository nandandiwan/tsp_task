"""
data.py
=======
Turns `TSPInstance` + LKH solution pairs into PyTorch-ready graphs for
the "predict which edges are in the optimal tour" framing.

Pipeline
--------
1. For each instance, build a sparse k-nearest-neighbour candidate
   graph (this is the same trick LKH itself uses for candidate edges).
2. For each candidate edge (i, j), compute a small set of geometric
   features (distance, neighbour rank, relative position).
3. Label each candidate edge 1 if it appears in the LKH-optimal tour,
   0 otherwise.

This gives a graph per instance:
    node_features : (n, 2)   normalized coordinates
    edge_index    : (2, E)   candidate edges (i -> j), E = n * k
    edge_features : (E, 4)   [dist, rank, dx, dy]  (all normalized)
    edge_labels   : (E,)     1 if (i, j) is a tour edge, else 0

`TSPGraphDataset` wraps a list of these. `EdgeMLP` consumes
`edge_features` directly (graph-agnostic); `TSPGNN` consumes the full
graph.

`generate_labeled_dataset` is the one-stop function for producing
training data: generate random instances, solve with LKH, build
graphs.
"""

from __future__ import annotations

from typing import List, Optional

import numpy as np
import torch
from scipy.spatial import cKDTree
from torch.utils.data import Dataset

from .generator import TSPInstance, random_uniform_instance
from .lkh_solver import solve_with_lkh


# --------------------------------------------------------------------------- #
# k-NN candidate graph
# --------------------------------------------------------------------------- #

def build_knn(coords: np.ndarray, k: int):
    """Return (neighbor_idx, neighbor_dist), each shape (n, k).

    Excludes self-loops (the nearest "neighbour" of a point is itself
    at distance 0, so we query k+1 and drop the first column).
    """
    tree = cKDTree(coords)
    dist, idx = tree.query(coords, k=k + 1)
    return idx[:, 1:], dist[:, 1:]


def tour_edge_set(tour: np.ndarray) -> set:
    """Set of directed edges (i, j) and (j, i) present in a closed tour."""
    n = len(tour)
    edges = set()
    for i in range(n):
        a, b = int(tour[i]), int(tour[(i + 1) % n])
        edges.add((a, b))
        edges.add((b, a))
    return edges


# --------------------------------------------------------------------------- #
# Instance -> graph
# --------------------------------------------------------------------------- #

def instance_to_graph(
    inst: TSPInstance,
    tour: Optional[np.ndarray] = None,
    k: int = 10,
) -> dict:
    """Convert a TSPInstance (+ optional ground-truth tour) into a graph dict.

    If `tour` is None, `edge_labels` is also None (useful at inference
    time when you don't have a label).
    """
    coords = inst.coords
    n = inst.n
    k = min(k, n - 1)

    nn_idx, nn_dist = build_knn(coords, k)
    scale = inst.dist_matrix.max()
    coord_min, coord_max = coords.min(axis=0), coords.max(axis=0)
    coord_range = np.clip(coord_max - coord_min, 1e-9, None)

    src, dst, feats = [], [], []
    tour_edges = tour_edge_set(tour) if tour is not None else None
    labels = [] if tour is not None else None

    for i in range(n):
        for rank in range(k):
            j = int(nn_idx[i, rank])
            d = nn_dist[i, rank] / scale
            dx, dy = (coords[j] - coords[i]) / scale
            src.append(i)
            dst.append(j)
            feats.append([d, rank / max(k - 1, 1), dx, dy])
            if labels is not None:
                labels.append(1.0 if (i, j) in tour_edges else 0.0)

    edge_index = torch.tensor([src, dst], dtype=torch.long)
    edge_features = torch.tensor(feats, dtype=torch.float32)
    edge_labels = torch.tensor(labels, dtype=torch.float32) if labels is not None else None

    node_features = torch.tensor(
        (coords - coord_min) / coord_range, dtype=torch.float32
    )

    return {
        "node_features": node_features,
        "edge_index": edge_index,
        "edge_features": edge_features,
        "edge_labels": edge_labels,
        "n": n,
        "k": k,
        "instance": inst,
        "tour": tour,
    }


# --------------------------------------------------------------------------- #
# Dataset
# --------------------------------------------------------------------------- #

class TSPGraphDataset(Dataset):
    """A list of per-instance graphs, as produced by `instance_to_graph`.

    Each item is a dict (see `instance_to_graph`). Because graphs have
    different numbers of nodes/edges, we don't batch/collate - models
    and training loops iterate one graph at a time (effective batch
    size 1). This keeps everything simple; for larger experiments you'd
    switch to a proper graph-batching library (e.g. PyG).
    """

    def __init__(self, graphs: List[dict]):
        self.graphs = graphs

    def __len__(self):
        return len(self.graphs)

    def __getitem__(self, idx):
        return self.graphs[idx]


def generate_labeled_dataset(
    n_instances: int,
    n_nodes: int,
    k: int = 10,
    base_seed: int = 0,
    lkh_time_limit: float = 5.0,
    verbose: bool = False,
) -> TSPGraphDataset:
    """Generate `n_instances` random TSP instances of size `n_nodes`,
    solve each with LKH, and build the resulting graph dataset.

    This is the main entry point for producing training/validation/test
    data for the edge-classification models.
    """
    graphs = []
    for i in range(n_instances):
        inst = random_uniform_instance(n=n_nodes, seed=base_seed + i, name=f"inst_{i}")
        result = solve_with_lkh(inst, runs=1, seed=1, time_limit=lkh_time_limit)
        graphs.append(instance_to_graph(inst, result.tour, k=k))
        if verbose and (i + 1) % 50 == 0:
            print(f"  generated {i + 1}/{n_instances}")
    return TSPGraphDataset(graphs)


# --------------------------------------------------------------------------- #
# Quick self-test
# --------------------------------------------------------------------------- #

if __name__ == "__main__":
    ds = generate_labeled_dataset(n_instances=3, n_nodes=20, k=5, base_seed=0, lkh_time_limit=2.0)
    g = ds[0]
    print("node_features:", g["node_features"].shape)
    print("edge_index:", g["edge_index"].shape)
    print("edge_features:", g["edge_features"].shape)
    print("edge_labels:", g["edge_labels"].shape, "positives:", g["edge_labels"].sum().item())
