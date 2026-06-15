"""
wildfire_data.py
================
Converts a ``WildfireInstance`` plus an oracle-proxy tour into the
PyTorch graph dict the existing ``TSPGNN`` understands.

Why a separate file (instead of reusing ``data.py``)?
-----------------------------------------------------
The Part-1 ``instance_to_graph`` uses 2-dim node features
(normalised coords) and 4-dim edge features (dist, rank, dx, dy).
That's perfect for Euclidean TSP because spatial proximity is the
only signal — and we showed in the calibration phase that spatial
top-20 already covers 99% of optimal edges.

The wildfire problem adds two **node-level** signals (priority,
smoke) and one **edge-level** signal (average-of-endpoint smoke,
which is what multiplies the travel cost). Without these the GNN
literally cannot predict why a high-priority hotspot should be
visited *early* rather than just *nearby*.

Feature layout
--------------
* ``node_features``  (n, 4) — [norm_x, norm_y, priority, smoke]
* ``edge_features``  (E, 7) — [smoke_weighted_dist, raw_dist,
                                knn_rank, dx, dy, edge_smoke,
                                priority_endpoint_max]
* ``edge_labels``    (E,)   — 1 if (i, j) is in the oracle tour
                                (both directions), else 0

All numerical features are normalised to roughly O(1) so the GNN's
input projection doesn't have to undo a large scale by itself.

The labels come from ``multi_restart_strong`` (defined in
``wildfire_baselines.py``) — a strong-heuristic oracle proxy, since
LKH cannot solve this problem's position-dependent cost.
"""

from __future__ import annotations

from typing import List, Optional

import numpy as np
import torch
from torch.utils.data import Dataset

from .wildfire_generator import WildfireInstance

WILDFIRE_NODE_DIM = 4
WILDFIRE_EDGE_DIM = 7


def wildfire_instance_to_graph(
    inst: WildfireInstance,
    tour: Optional[np.ndarray] = None,
    k: int = 20,
) -> dict:
    """Convert a ``WildfireInstance`` (+ optional oracle tour) into a graph dict.

    Parameters
    ----------
    inst : WildfireInstance
    tour : np.ndarray, optional
        The oracle-proxy tour. If provided, ``edge_labels`` is populated
        (1 for tour edges in either direction, 0 otherwise). If None,
        ``edge_labels`` is None (inference time).
    k : int
        Spatial-NN candidate set size. We use a larger default (20) than
        the Part-1 GNN's 10 because in calibration we saw that 99% of
        oracle edges live within spatial-top-20 — sticking to top-10
        would cap recall at ~95%.

    Returns
    -------
    dict with keys: node_features, edge_index, edge_features, edge_labels,
                    n, k, instance, tour
    """
    coords  = inst.coords
    n       = inst.n
    k       = min(k, n - 1)
    priority = inst.priority
    smoke    = inst.smoke
    alpha    = inst.smoke_alpha

    # Spatial k-NN candidate edges (uses cached kd-tree on the instance).
    knn = inst.knn(k)                                # (n, k)
    # Per-edge raw distances (so we don't recompute via inst.dist scalarly).
    # rows i; for each j = knn[i, r], distance = ||coords[i] - coords[j]||
    diffs   = coords[knn] - coords[:, None, :]       # (n, k, 2)
    raw_d   = np.sqrt((diffs ** 2).sum(-1))          # (n, k)

    # Smoke-weighted distance (the travel cost in the wildfire objective).
    edge_smoke   = 0.5 * (smoke[:, None] + smoke[knn])    # (n, k)
    smoke_w_d    = raw_d * (1.0 + alpha * edge_smoke)     # (n, k)

    # Priority "is at least one endpoint important" — use max so a
    # high-priority destination shows up even if source is background.
    edge_priority = np.maximum(priority[:, None], priority[knn])     # (n, k)

    # Scale features into ~O(1).
    coord_min   = coords.min(axis=0)
    coord_range = np.clip(coords.max(axis=0) - coord_min, 1e-9, None)
    norm_coords = (coords - coord_min) / coord_range                  # (n, 2)
    norm_factor = float(raw_d.max() + 1e-9)
    norm_raw    = raw_d / norm_factor                                 # (n, k)
    norm_sw     = smoke_w_d / (norm_factor * (1.0 + alpha))           # (n, k)
    norm_dx     = diffs[..., 0] / norm_factor                         # (n, k)
    norm_dy     = diffs[..., 1] / norm_factor                         # (n, k)
    norm_rank   = np.tile(np.arange(k, dtype=np.float32),
                          (n, 1)) / max(k - 1, 1)                     # (n, k)

    # Flatten into edge arrays.
    src = np.repeat(np.arange(n), k)                  # (E,)
    dst = knn.reshape(-1)                              # (E,)
    edge_feats = np.stack([
        norm_sw.reshape(-1),
        norm_raw.reshape(-1),
        norm_rank.reshape(-1),
        norm_dx.reshape(-1),
        norm_dy.reshape(-1),
        edge_smoke.reshape(-1),
        edge_priority.reshape(-1),
    ], axis=-1).astype(np.float32)                    # (E, 7)

    # Labels.
    if tour is not None:
        tour_set = set()
        for i in range(n):
            a, b = int(tour[i]), int(tour[(i + 1) % n])
            tour_set.add((a, b))
            tour_set.add((b, a))
        labels = np.fromiter(
            (1.0 if (int(s), int(d)) in tour_set else 0.0
             for s, d in zip(src, dst)),
            count=src.size,
            dtype=np.float32,
        )
        edge_labels = torch.from_numpy(labels)
    else:
        edge_labels = None

    node_features = torch.from_numpy(
        np.concatenate([norm_coords,
                        priority[:, None].astype(np.float32),
                        smoke[:, None].astype(np.float32)], axis=1)
        .astype(np.float32)
    )

    return {
        "node_features": node_features,
        "edge_index":    torch.tensor(np.stack([src, dst]), dtype=torch.long),
        "edge_features": torch.from_numpy(edge_feats),
        "edge_labels":   edge_labels,
        "n":             n,
        "k":             k,
        "instance":      inst,
        "tour":          tour,
    }


class WildfireGraphDataset(Dataset):
    """Wraps a list of wildfire graphs (one per instance)."""

    def __init__(self, graphs: List[dict]):
        self.graphs = graphs

    def __len__(self):
        return len(self.graphs)

    def __getitem__(self, idx):
        return self.graphs[idx]


if __name__ == "__main__":
    from .wildfire_generator import generate_wildfire_complex
    from .wildfire_baselines  import multi_restart_strong

    inst = generate_wildfire_complex(n=300, seed=0)
    tour, _ = multi_restart_strong(inst, n_restarts=8, seed=0)
    g = wildfire_instance_to_graph(inst, tour, k=20)
    print("node_features:", g["node_features"].shape, "dim:", WILDFIRE_NODE_DIM)
    print("edge_index   :", g["edge_index"].shape)
    print("edge_features:", g["edge_features"].shape, "dim:", WILDFIRE_EDGE_DIM)
    print("edge_labels  :", g["edge_labels"].shape,
          " pos rate:", g["edge_labels"].mean().item())
