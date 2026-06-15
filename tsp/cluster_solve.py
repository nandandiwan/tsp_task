"""
cluster_solve.py
================
Large-scale TSP via the **cluster + per-cluster neural solver + stitch**
pipeline (Part 3, option 1 of the brainstorm).

Algorithm
---------
1. **Partition** the n nodes into k spatial clusters of ~``target_size``
   each. We use scipy's k-means as the default; an optional balancing
   sweep keeps no cluster bigger than the GNN's training distribution
   so the heatmap stays in-distribution.
2. **Per-cluster solver.** Each cluster becomes a small dense TSP and is
   solved by the trained Part-1 ``TSPGNN`` (heatmap + greedy
   reconstruction) with a 2-opt polish. Clusters smaller than 4 nodes
   are handled trivially.
3. **Meta-tour.** Compute cluster centroids, solve TSP on those k
   points (NN + full 2-opt; k is small) to get the order in which we'll
   visit the clusters.
4. **Stitch.** Walk the meta-tour and sequentially merge each new
   cluster's cycle into the running tour. For every pair of cycles we
   brute-force the O(|A|·|B|) choice of "which edge to break in each",
   minimising the added cost. Both gluing orientations are tried.
5. **Polish.** Final neighbour-list 2-opt on the stitched tour repairs
   cross-cluster crossings. POPMUSIC is optional and almost never adds
   anything on top of NL-2-opt after stitching.

Public API
----------
* ``cluster_solve(inst, model, target_cluster_size=30, ...) ->
   ClusterSolveResult``
* low-level helpers ``kmeans_partition``, ``solve_cluster_with_gnn``,
  ``meta_tour``, ``merge_two_cycles``
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
from scipy.cluster.vq import kmeans2

from .baselines import nearest_neighbor_tour, two_opt
from .data import instance_to_graph
from .generator import TSPInstance, euclidean_distance_matrix
from .large_generator import LargeTSPInstance, nearest_neighbor_tour_large
from .lkh_solver import solve_with_lkh
from .models.gnn_heatmap import TSPGNN
from .popmusic import neighbor_list_two_opt, popmusic
from .reconstruct import greedy_reconstruct


# --------------------------------------------------------------------------- #
# Step 1 — clustering
# --------------------------------------------------------------------------- #

def kmeans_partition(
    coords: np.ndarray,
    k: int,
    seed: int = 0,
    max_iter: int = 50,
    balance: bool = True,
    max_per_cluster: Optional[int] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """k-means partition with optional balancing pass.

    Standard k-means tends to produce wildly uneven cluster sizes on
    clustered data (one huge cluster catches a whole blob). For TSP that
    matters because oversized clusters push the GNN out of its training
    distribution. The balancing pass below greedily moves the points
    furthest from their centroid into their next-best cluster until no
    cluster exceeds ``max_per_cluster``.

    Parameters
    ----------
    coords : np.ndarray, shape (n, 2)
    k : int
        Number of clusters.
    balance : bool
        If True, run the post-k-means balancing pass.
    max_per_cluster : int, optional
        Upper bound used by the balancing pass. Default
        ``ceil(1.5 * n / k)``.

    Returns
    -------
    labels : np.ndarray, shape (n,)
        Cluster id for each node.
    centroids : np.ndarray, shape (k, 2)
    """
    n = coords.shape[0]
    coords64 = np.ascontiguousarray(coords, dtype=np.float64)

    centroids, labels = kmeans2(coords64, k, iter=max_iter, minit="++", seed=seed)

    if balance:
        if max_per_cluster is None:
            max_per_cluster = int(np.ceil(1.5 * n / k))

        # All-pairs distance node -> centroid, used to rank "least-bad" moves.
        d = np.sqrt(((coords64[:, None] - centroids[None]) ** 2).sum(-1))  # (n, k)
        order = np.argsort(d, axis=1)                                       # nearest first

        for _ in range(max(1, k)):                  # bounded passes
            sizes = np.bincount(labels, minlength=k)
            over = np.where(sizes > max_per_cluster)[0]
            if len(over) == 0:
                break
            moved_any = False
            for c in over:
                members = np.where(labels == c)[0]
                # Evict points furthest from cluster centroid first.
                evict_order = members[np.argsort(d[members, c])[::-1]]
                for idx in evict_order:
                    if sizes[c] <= max_per_cluster:
                        break
                    for cand in order[idx]:
                        if cand == c:
                            continue
                        if sizes[cand] < max_per_cluster:
                            labels[idx] = cand
                            sizes[c]    -= 1
                            sizes[cand] += 1
                            moved_any = True
                            break
            if not moved_any:
                break

        # Recompute centroids of the rebalanced clusters
        for c in range(k):
            members = (labels == c)
            if members.any():
                centroids[c] = coords64[members].mean(axis=0)

    return labels, centroids


# --------------------------------------------------------------------------- #
# Step 2 — per-cluster solver (GNN heatmap + greedy + 2-opt polish)
# --------------------------------------------------------------------------- #

def solve_cluster_with_lkh(
    coords_sub: np.ndarray,
    time_limit: float = 2.0,
) -> np.ndarray:
    """Per-cluster oracle solver — useful as an upper bound on what the
    cluster-and-stitch framework can possibly achieve, isolating the
    quality lost to stitching vs the quality lost to using a GNN
    instead of LKH inside each cluster.
    """
    m = coords_sub.shape[0]
    if m <= 3:
        return np.arange(m, dtype=np.int64)
    dist = euclidean_distance_matrix(coords_sub)
    inst = TSPInstance(coords=coords_sub, dist_matrix=dist,
                       name=f"cluster_lkh_n{m}", kind="planar")
    return solve_with_lkh(inst, runs=1, time_limit=time_limit).tour


def solve_cluster_with_gnn(
    coords_sub: np.ndarray,
    model: TSPGNN,
    k_knn: int = 10,
    polish_2opt: bool = True,
    two_opt_iters: int = 30,
) -> np.ndarray:
    """Solve one cluster's TSP using the trained ``TSPGNN``.

    Parameters
    ----------
    coords_sub : np.ndarray, shape (m, 2)
        Coordinates of the cluster's members.
    model : TSPGNN
        Trained Part-1 heatmap network. Must accept ``node_dim=2``
        coords and ``edge_dim=4`` features (as built by
        ``instance_to_graph``).
    k_knn : int
        k-NN candidate edges per node (must match the model's training
        regime, default 10).
    polish_2opt : bool
        If True, run a quick 2-opt polish on the greedy reconstruction.

    Returns
    -------
    tour : np.ndarray, shape (m,)
        Visit order in *local* indices (0..m-1). Translate via the
        cluster's node-id mapping if you need global indices.
    """
    m = coords_sub.shape[0]
    if m <= 1:
        return np.arange(m, dtype=np.int64)
    if m == 2:
        return np.array([0, 1], dtype=np.int64)
    if m == 3:
        return np.array([0, 1, 2], dtype=np.int64)

    dist = euclidean_distance_matrix(coords_sub)
    inst = TSPInstance(
        coords=coords_sub,
        dist_matrix=dist,
        name=f"cluster_n{m}",
        kind="planar",
    )
    graph = instance_to_graph(inst, tour=None, k=min(k_knn, m - 1))

    model.eval()
    with torch.no_grad():
        logits = model(graph)
    tour = greedy_reconstruct(graph, logits)

    if polish_2opt:
        tour = two_opt(inst, tour, max_iters=two_opt_iters)
    return tour


# --------------------------------------------------------------------------- #
# Step 3 — meta-tour on the cluster centroids
# --------------------------------------------------------------------------- #

def meta_tour(centroids: np.ndarray) -> np.ndarray:
    """TSP on the centroids, returned as a visit order over cluster ids.

    Plain NN + full 2-opt; k is small (k ≤ 100-ish in our regime) so
    O(k²) is fine and we don't need to call LKH for this little
    sub-problem.
    """
    k = centroids.shape[0]
    if k <= 2:
        return np.arange(k, dtype=np.int64)

    dist = euclidean_distance_matrix(centroids)
    meta_inst = TSPInstance(coords=centroids, dist_matrix=dist,
                            name=f"meta_k{k}", kind="planar")
    nn = nearest_neighbor_tour(meta_inst)
    return two_opt(meta_inst, nn, max_iters=50)


# --------------------------------------------------------------------------- #
# Step 4 — merge two Hamiltonian cycles into one
# --------------------------------------------------------------------------- #

def merge_two_cycles(
    cycle_a: np.ndarray,
    cycle_b: np.ndarray,
    coords: np.ndarray,
) -> Tuple[np.ndarray, float]:
    """Merge two disjoint cycles into a single cycle, minimising added cost.

    Geometric picture
    -----------------
    A and B are Hamiltonian cycles on disjoint node sets. To stitch them
    into one cycle we *break one edge in each* and add two cross-edges:

      * break (A[i], A[i+1]) and (B[j], B[j+1])
      * add two new edges; there are two valid choices ("orientations"):
          - O1: add (A[i], B[j])    and (A[i+1], B[j+1])
                ⇒ resulting cycle reads B backward through that arc.
          - O2: add (A[i], B[j+1])  and (A[i+1], B[j])
                ⇒ resulting cycle reads B forward.

    We brute force all (|A|·|B|) edge-pairs × 2 orientations and pick
    the cheapest (lowest *added* cost, which can be negative when the
    cross-edges are shorter than the broken intra-cluster edges).

    Returns
    -------
    merged_cycle : np.ndarray, length |A|+|B|
    added_cost : float
        Increase in tour length due to the merge (after subtracting the
        two intra-cluster edges that were broken).
    """
    A = np.asarray(cycle_a, dtype=np.int64)
    B = np.asarray(cycle_b, dtype=np.int64)
    nA, nB = len(A), len(B)

    cA = coords[A]                                  # (nA, 2)
    cB = coords[B]                                  # (nB, 2)

    # Pairwise distances A↔B (re-used 4 times below).
    diff = cA[:, None, :] - cB[None, :, :]
    dAB = np.sqrt((diff * diff).sum(-1))             # (nA, nB)

    # Internal cycle edge lengths.
    dA = np.sqrt(((cA - np.roll(cA, -1, axis=0)) ** 2).sum(-1))   # (nA,)
    dB = np.sqrt(((cB - np.roll(cB, -1, axis=0)) ** 2).sum(-1))   # (nB,)

    # Cross-edge costs for both orientations, shape (nA, nB).
    # For orientation 1: add edges (A[i], B[j]) + (A[i+1], B[j+1])
    # For orientation 2: add edges (A[i], B[j+1]) + (A[i+1], B[j])
    next_a = (np.arange(nA) + 1) % nA
    next_b = (np.arange(nB) + 1) % nB
    cross1 = dAB + dAB[next_a][:, next_b]
    cross2 = dAB[:, next_b] + dAB[next_a, :]

    added1 = cross1 - dA[:, None] - dB[None, :]
    added2 = cross2 - dA[:, None] - dB[None, :]

    m1, m2 = added1.min(), added2.min()
    if m1 <= m2:
        i, j = np.unravel_index(int(np.argmin(added1)), added1.shape)
        # Orientation 1: A_path forward, then B_path reversed.
        A_path = np.roll(A, -(i + 1))                # starts at A[i+1], ends at A[i]
        B_path = np.roll(B, -(j + 1))[::-1]          # starts at B[j],   ends at B[j+1]
        added = float(m1)
    else:
        i, j = np.unravel_index(int(np.argmin(added2)), added2.shape)
        # Orientation 2: A_path forward, then B_path forward.
        A_path = np.roll(A, -(i + 1))
        B_path = np.roll(B, -(j + 1))                # starts at B[j+1], ends at B[j]
        added = float(m2)

    merged = np.concatenate([A_path, B_path])
    return merged, added


# --------------------------------------------------------------------------- #
# Step 5 — orchestrator
# --------------------------------------------------------------------------- #

@dataclass
class ClusterSolveResult:
    """Bookkeeping for one ``cluster_solve`` run."""
    tour: np.ndarray
    tour_length: float
    cluster_labels: np.ndarray                       # (n,) cluster id per node
    cluster_tours: Dict[int, np.ndarray]             # cluster_id -> tour (global ids)
    meta_order: np.ndarray                           # cluster visit order
    stitched_length: float                           # before polish
    polished_length: float                           # after NL-2-opt polish
    timings: Dict[str, float] = field(default_factory=dict)
    cluster_sizes: List[int] = field(default_factory=list)

    def summary(self) -> str:
        return (
            f"ClusterSolve: stitched={self.stitched_length:.1f} → "
            f"polished={self.polished_length:.1f} "
            f"(k={len(self.cluster_tours)}, "
            f"sizes {min(self.cluster_sizes)}-{max(self.cluster_sizes)}, "
            f"total {sum(self.timings.values()):.2f}s)"
        )


def cluster_solve(
    inst: LargeTSPInstance,
    model: Optional[TSPGNN] = None,
    cluster_solver: str = "gnn",
    polish: str = "nl_2opt",
    target_cluster_size: int = 30,
    k_knn: int = 10,
    polish_passes: int = 25,
    popmusic_R: int = 14,
    balance: bool = True,
    lkh_time_limit: float = 2.0,
    seed: int = 0,
) -> ClusterSolveResult:
    """End-to-end large-scale TSP solver: cluster → per-cluster solve → stitch → polish.

    Parameters
    ----------
    inst : LargeTSPInstance
    model : TSPGNN, optional
        Trained Part-1 heatmap network. Required when
        ``cluster_solver="gnn"``.
    cluster_solver : str
        ``"gnn"`` — use the per-cluster ``TSPGNN`` heatmap (the ML
        path; this is the headline experiment).
        ``"lkh"`` — use LKH per cluster (oracle baseline; tells us how
        much quality the stitch + polish steps lose, isolating that
        loss from the ML-vs-LKH gap inside each cluster).
        ``"nn_2opt"`` — cheapest baseline: nearest-neighbour + 2-opt
        per cluster.
    polish : str
        Final polish stage. ``"none"``, ``"nl_2opt"`` (default), or
        ``"popmusic"`` (POPMUSIC then NL-2-opt — strongest but slowest).
    target_cluster_size : int
        Target cluster size for the k-means partition. Should match the
        GNN's training regime when ``cluster_solver="gnn"``.
    k_knn : int
        k-NN candidate edges per node inside each cluster's GNN graph.
    polish_passes : int
        NL-2-opt pass cap (used inside both polish modes).
    popmusic_R : int
        Subproblem size for the POPMUSIC polish (when selected).
    balance : bool
        Run the post-k-means balancing pass (recommended for
        ``cluster_solver="gnn"`` so cluster sizes stay in-distribution).
    lkh_time_limit : float
        Per-cluster LKH time budget (only relevant if
        ``cluster_solver="lkh"``).
    seed : int
        RNG seed for the k-means initialisation.
    """
    if cluster_solver == "gnn" and model is None:
        raise ValueError("cluster_solver='gnn' requires a trained model")
    if cluster_solver not in ("gnn", "lkh", "nn_2opt"):
        raise ValueError(f"unknown cluster_solver: {cluster_solver!r}")
    if polish not in ("none", "nl_2opt", "popmusic"):
        raise ValueError(f"unknown polish: {polish!r}")

    n = inst.n
    k = max(2, int(np.ceil(n / target_cluster_size)))

    timings: Dict[str, float] = {}

    # ---- 1. Partition ---- #
    t0 = time.time()
    labels, centroids = kmeans_partition(inst.coords, k=k, seed=seed, balance=balance)
    timings["cluster"] = time.time() - t0

    # ---- 2. Per-cluster solver ---- #
    t0 = time.time()
    cluster_tours: Dict[int, np.ndarray] = {}
    cluster_sizes: List[int] = []
    for c in range(k):
        members = np.where(labels == c)[0]
        if len(members) == 0:
            continue
        sub_coords = inst.coords[members]
        if cluster_solver == "gnn":
            local = solve_cluster_with_gnn(sub_coords, model, k_knn=k_knn, polish_2opt=True)
        elif cluster_solver == "lkh":
            local = solve_cluster_with_lkh(sub_coords, time_limit=lkh_time_limit)
        else:                                       # nn_2opt baseline
            sub_inst = TSPInstance(
                coords=sub_coords,
                dist_matrix=euclidean_distance_matrix(sub_coords),
                name=f"cluster_baseline_n{len(members)}", kind="planar",
            )
            local = two_opt(sub_inst, nearest_neighbor_tour(sub_inst), max_iters=30)
        cluster_tours[c] = members[local]           # translate to global ids
        cluster_sizes.append(len(members))
    timings["per_cluster"] = time.time() - t0

    # ---- 3. Meta-tour over (non-empty) cluster centroids ---- #
    t0 = time.time()
    active = sorted(cluster_tours.keys())
    active_centroids = centroids[active]
    meta_perm = meta_tour(active_centroids)
    meta_order = np.array([active[p] for p in meta_perm], dtype=np.int64)
    timings["meta_tour"] = time.time() - t0

    # ---- 4. Stitch in meta-tour order ---- #
    t0 = time.time()
    merged = cluster_tours[int(meta_order[0])]
    for c_id in meta_order[1:]:
        merged, _ = merge_two_cycles(merged, cluster_tours[int(c_id)], inst.coords)
    stitched_length = inst.tour_length(merged)
    timings["stitch"] = time.time() - t0

    # ---- 5. Polish ---- #
    if polish == "none":
        polished_length = stitched_length
        final_tour = merged
    elif polish == "nl_2opt":
        t0 = time.time()
        final_tour, _ = neighbor_list_two_opt(inst, merged, k=20, max_passes=polish_passes)
        timings["polish"] = time.time() - t0
        polished_length = inst.tour_length(final_tour)
    else:                                           # popmusic
        t0 = time.time()
        pop_tour, _ = popmusic(inst, R=popmusic_R, init_tour=merged)
        final_tour, _ = neighbor_list_two_opt(inst, pop_tour, k=20, max_passes=polish_passes)
        timings["polish"] = time.time() - t0
        polished_length = inst.tour_length(final_tour)

    return ClusterSolveResult(
        tour=final_tour,
        tour_length=inst.tour_length(final_tour),
        cluster_labels=labels,
        cluster_tours=cluster_tours,
        meta_order=meta_order,
        stitched_length=stitched_length,
        polished_length=polished_length,
        timings=timings,
        cluster_sizes=cluster_sizes,
    )


# --------------------------------------------------------------------------- #
# End-to-end demo
# --------------------------------------------------------------------------- #

if __name__ == "__main__":
    import argparse
    from pathlib import Path

    from .large_generator import (
        random_uniform_large, random_clustered_large, random_mixture_large,
    )

    p = argparse.ArgumentParser()
    p.add_argument("--n",                    type=int, default=2_000)
    p.add_argument("--kind", choices=["uniform", "clustered", "mixture"],
                                            default="clustered")
    p.add_argument("--target-cluster-size", type=int, default=30)
    p.add_argument("--k-knn",                type=int, default=10)
    p.add_argument("--seed",                 type=int, default=0)
    p.add_argument("--model-path",           type=str,
                   default="final/nb_cache/tspgnn_n30_k10_m120.pt")
    args = p.parse_args()

    gen_fn = {
        "uniform":   random_uniform_large,
        "clustered": random_clustered_large,
        "mixture":   random_mixture_large,
    }[args.kind]
    inst = gen_fn(n=args.n, seed=args.seed)
    print(f"Instance: {inst.summary()}")

    # Load the trained Part-1 GNN (same architecture as the notebook 1d cell).
    model = TSPGNN(node_dim=2, edge_dim=4, hidden=64, n_layers=4)
    weights_path = Path(args.model_path)
    if not weights_path.is_absolute():
        weights_path = Path(__file__).resolve().parent.parent / weights_path
    model.load_state_dict(torch.load(weights_path, map_location="cpu"))
    model.eval()

    res = cluster_solve(inst, model,
                        target_cluster_size=args.target_cluster_size,
                        k_knn=args.k_knn, seed=args.seed)
    print(res.summary())
    print("  timings (s): "
          + ",  ".join(f"{k}={v:.2f}" for k, v in res.timings.items()))
