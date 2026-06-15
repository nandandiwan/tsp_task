"""
geo_data.py
===========
Connects the geo generator to the model training pipeline.

Extends `data.py`'s `instance_to_graph` with richer node/edge features
from geo instances — POI type, priority, time windows, road factor,
bearing — so the GNN can learn from city structure, not just geometry.

The key design decision: geo graphs have DIFFERENT feature dimensions
than the plain TSP graphs (6 edge features vs 4, 6 node features vs 2),
so models trained here need to know which input dim to use. Both
`EdgeMLP` and `TSPGNN` already accept `in_dim`/`node_dim`/`edge_dim`
as constructor arguments, so no model changes are needed.

Node features (6-dim):
  [x_norm, y_norm, poi_type_norm, priority, open_h_norm, close_h_norm]

Edge features (6-dim):
  [road_dist_norm, knn_rank_norm, dx, dy, road_factor, bearing_norm]
"""

from __future__ import annotations

import pickle
from pathlib import Path
from typing import List, Optional

import numpy as np
import torch
from torch.utils.data import Dataset

from .cities import CityConfig, ALL_CITIES
from .data import tour_edge_set, build_knn
from .generator import TSPInstance, haversine_distance_matrix
from .geo_generator import (
    synthetic_city_instance, real_city_instance,
    geo_extra_node_features, _bearing_matrix,
    CostConfig,
)
from .lkh_solver import solve_with_lkh


def solve_geo_with_lkh(inst: TSPInstance, **kwargs):
    """Wrapper around solve_with_lkh with correct scale for geo instances.
    Geo distances are in metres already, so scale=1.0 avoids LKH precision errors."""
    kwargs.setdefault("scale", 1.0)
    kwargs.setdefault("runs", 1)
    kwargs.setdefault("seed", 1)
    return solve_with_lkh(inst, **kwargs)


GEO_NODE_DIM = 6
GEO_EDGE_DIM = 6


# --------------------------------------------------------------------------- #
# Graph construction for geo instances
# --------------------------------------------------------------------------- #

def geo_instance_to_graph(
    inst: TSPInstance,
    tour: Optional[np.ndarray] = None,
    k: int = 10,
) -> dict:
    """Build a k-NN graph from a geo TSPInstance with rich geo features.

    Node features (6):
        [lat_norm, lon_norm, poi_type_norm, priority, open_h_norm, close_h_norm]

    Edge features (6):
        [road_dist_norm, knn_rank_norm, dx_norm, dy_norm,
         road_factor_vs_haversine, bearing_norm]
    """
    coords = inst.coords     # (lat, lon)
    n = inst.n
    k = min(k, n - 1)

    nn_idx, nn_dist = build_knn(coords, k)
    road_scale = inst.dist_matrix.max()

    # --- Node features --- #
    lat_norm = (coords[:, 0] - coords[:, 0].min()) / max(coords[:, 0].max() - coords[:, 0].min(), 1e-9)
    lon_norm = (coords[:, 1] - coords[:, 1].min()) / max(coords[:, 1].max() - coords[:, 1].min(), 1e-9)
    geo_feats = geo_extra_node_features(inst)   # (n, 4)
    node_features = np.column_stack([lat_norm, lon_norm, geo_feats]).astype(np.float32)

    # Pre-compute Haversine matrix (for road_factor edge feature)
    hav = haversine_distance_matrix(coords[:, [1, 0]]) * 1000  # metres
    bearing = _bearing_matrix(coords)
    # Use asymmetric matrix for edge features if available, else symmetric
    asym_dist = inst.extra.get("asym_dist_m", inst.dist_matrix)

    # --- Edges --- #
    src, dst, edge_feats = [], [], []
    tour_edges = tour_edge_set(tour) if tour is not None else None
    labels = [] if tour is not None else None

    for i in range(n):
        for rank in range(k):
            j = int(nn_idx[i, rank])

            road_d = inst.dist_matrix[i, j] / road_scale
            hav_d  = hav[i, j]
            road_factor = (asym_dist[i, j] / hav_d) if hav_d > 0 else 1.0
            road_factor = float(np.clip(road_factor, 0.5, 3.0)) / 3.0  # normalise

            dx = (coords[j, 0] - coords[i, 0]) / max(coords[:, 0].max() - coords[:, 0].min(), 1e-9)
            dy = (coords[j, 1] - coords[i, 1]) / max(coords[:, 1].max() - coords[:, 1].min(), 1e-9)
            b  = bearing[i, j] / 360.0

            src.append(i); dst.append(j)
            edge_feats.append([road_d, rank / max(k - 1, 1), dx, dy, road_factor, b])

            if labels is not None:
                labels.append(1.0 if (i, j) in tour_edges else 0.0)

    return {
        "node_features": torch.tensor(node_features, dtype=torch.float32),
        "edge_index":    torch.tensor([src, dst],   dtype=torch.long),
        "edge_features": torch.tensor(edge_feats,   dtype=torch.float32),
        "edge_labels":   torch.tensor(labels,       dtype=torch.float32) if labels else None,
        "n":             n,
        "k":             k,
        "instance":      inst,
        "tour":          tour,
    }


# --------------------------------------------------------------------------- #
# Dataset
# --------------------------------------------------------------------------- #

class GeoTSPDataset(Dataset):
    def __init__(self, graphs: List[dict]):
        self.graphs = graphs

    def __len__(self):
        return len(self.graphs)

    def __getitem__(self, idx):
        return self.graphs[idx]


# --------------------------------------------------------------------------- #
# Labeled dataset generation
# --------------------------------------------------------------------------- #

def generate_geo_dataset(
    city: CityConfig,
    n_instances: int,
    n_nodes: int,
    k: int = 10,
    base_seed: int = 0,
    lkh_time_limit: float = 5.0,
    real: bool = False,
    cost: CostConfig = CostConfig(),
    verbose: bool = False,
) -> GeoTSPDataset:
    """Generate, LKH-solve, and graph-build a geo dataset.

    Parameters
    ----------
    city  : CityConfig
    cost  : CostConfig  — what gets optimised (distance, travel_time, priority…)
    real  : bool        — True = real OSMnx, False = synthetic
    """
    graphs = []
    gen_fn = real_city_instance if real else synthetic_city_instance

    for i in range(n_instances):
        inst   = gen_fn(city, n_nodes, seed=base_seed + i, cost=cost)
        result = solve_geo_with_lkh(inst, time_limit=lkh_time_limit)
        graphs.append(geo_instance_to_graph(inst, result.tour, k=k))

        if verbose and (i + 1) % 20 == 0:
            print(f"  {i + 1}/{n_instances}")

    return GeoTSPDataset(graphs)


# --------------------------------------------------------------------------- #
# Save / load helpers
# --------------------------------------------------------------------------- #

def save_geo_dataset(ds: GeoTSPDataset, path: str):
    with open(path, "wb") as f:
        pickle.dump(ds, f)
    print(f"Saved {len(ds)} graphs -> {path}")


def load_geo_dataset(path: str) -> GeoTSPDataset:
    with open(path, "rb") as f:
        return pickle.load(f)


# --------------------------------------------------------------------------- #
# Self-test
# --------------------------------------------------------------------------- #

if __name__ == "__main__":
    from .cities import LONDON

    ds = generate_geo_dataset(LONDON, n_instances=3, n_nodes=20,
                               k=5, base_seed=0, lkh_time_limit=2.0, verbose=True)
    g = ds[0]
    print("node_features:", g["node_features"].shape)
    print("edge_features:", g["edge_features"].shape)
    print("edge_labels:", g["edge_labels"].shape,
          "positives:", g["edge_labels"].sum().item())