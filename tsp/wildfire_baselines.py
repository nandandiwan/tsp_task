"""
wildfire_baselines.py
=====================
Classical (non-ML) baselines for the wildfire reconnaissance TSP.

These are intentionally the analogues of the Part-2 ``LargeTSPInstance``
baselines (``nearest_neighbor_tour_large`` + ``neighbor_list_two_opt``)
but rebuilt around the wildfire travel cost — smoke-weighted Euclidean.

Important: priority-delay is *not* considered during either NN
construction or NL-2-opt swap evaluation. The split is deliberate:

  * Travel cost (smoke-weighted) is **edge-local** → cheap to evaluate
    inside an O(n·k) per-pass NL-2-opt.
  * Priority-delay cost is **position-dependent** → a 2-opt swap
    reversing tour[i+1..j] changes the cum-time of *every* waypoint
    in that segment, making the swap evaluation O(j-i) instead of O(1).
    That would push NL-2-opt to O(n²) per pass at the upper end and
    kill its scaling story.

So priority is something the **construction stage** has to get right.
That is exactly the gap an ML model has room to close: a spatial-NN
heuristic cannot see priority by construction; a GNN that takes
priority as a node feature can. That is the central premise of
Phase B (training).

Three NN variants are provided:
  * ``nn_smoke_weighted``  — greedy NN on smoke-weighted travel only
                              (priority-blind, like the Part-2 baseline)
  * ``nn_priority_first``  — sort all waypoints by priority (descending),
                              then visit each by smoke-weighted-NN among
                              the unvisited highest-priority cluster.
                              A naive "priority matters" baseline.
  * ``nn_priority_weighted`` — at each step pick the unvisited waypoint
                              minimising ``smoke_dist - β · priority``
                              for some β. The strongest hand-crafted
                              priority+travel trade-off; sets the bar
                              for ML to beat.
"""

from __future__ import annotations

from typing import Tuple

import numpy as np
from numba import njit

from .wildfire_generator import WildfireInstance


# --------------------------------------------------------------------------- #
# Greedy NN constructions
# --------------------------------------------------------------------------- #

def _smoke_weighted_dist_one_to_many(
    inst: WildfireInstance,
    src:  int,
    candidates: np.ndarray,        # (m,) integer node indices
) -> np.ndarray:
    d_eu = inst.dist(src, candidates)
    s    = 0.5 * (inst.smoke[src] + inst.smoke[candidates])
    return d_eu * (1.0 + inst.smoke_alpha * s)


def nn_smoke_weighted(inst: WildfireInstance, start: int = 0) -> np.ndarray:
    """Greedy nearest-neighbour using smoke-weighted travel cost.

    Priority-blind. Equivalent to the Part-2 baseline on a problem
    where the metric is "travel time through smoke" rather than
    Euclidean distance.

    Implementation: kd-tree-based incremental search — at each step
    we expand the spatial-k of the current node and pick the closest
    *unvisited* candidate by smoke-weighted cost. We grow ``k``
    geometrically if all of a node's spatial top-k are already
    visited, which keeps the average case near O(n log n) even though
    the worst case is O(n²).
    """
    n = inst.n
    visited = np.zeros(n, dtype=bool)
    tour = np.empty(n, dtype=np.int64)
    tour[0] = start
    visited[start] = True

    # Build a KD-tree once via inst.knn cache (forces tree construction).
    _ = inst.knn(min(32, n - 1))
    from scipy.spatial import cKDTree
    tree: cKDTree = inst._kdtree

    current = start
    for step in range(1, n):
        # Try progressively larger spatial neighbourhoods.
        k = 16
        nxt = -1
        while True:
            k_eff = min(k, n)
            _, idx = tree.query(inst.coords[current], k=k_eff)
            # idx may be a scalar when k_eff==1; coerce
            idx = np.atleast_1d(idx)
            mask = ~visited[idx]
            if not mask.any():
                k *= 2
                if k > n:
                    # Fall back to global search over remaining.
                    remaining = np.flatnonzero(~visited)
                    d = _smoke_weighted_dist_one_to_many(inst, current, remaining)
                    nxt = int(remaining[np.argmin(d)])
                    break
                continue
            cand = idx[mask]
            d    = _smoke_weighted_dist_one_to_many(inst, current, cand)
            nxt = int(cand[np.argmin(d)])
            break
        tour[step] = nxt
        visited[nxt] = True
        current = nxt
    return tour


def nn_priority_first(
    inst: WildfireInstance,
    start: int = 0,
    priority_bucket: float = 0.1,
) -> np.ndarray:
    """Priority-greedy with spatial tie-breaking.

    Bucket waypoints into priority bands of width ``priority_bucket``.
    Visit the highest-priority bucket first (in smoke-NN order),
    then the next, etc. Within a bucket, follow a smoke-weighted-NN
    tour to keep the travel cost reasonable.

    This is the "priority dominates everything" extreme — it should
    beat ``nn_smoke_weighted`` on priority-delay (by a lot) but lose
    badly on travel cost (long jumps between buckets). Good as a
    contrast point.
    """
    n = inst.n
    # Sort waypoints into buckets by descending priority
    bucket_id = np.floor(inst.priority / priority_bucket).astype(int)
    order = []
    for b in sorted(np.unique(bucket_id), reverse=True):
        members = np.flatnonzero(bucket_id == b)
        if members.size == 0:
            continue
        if len(order) == 0:
            cur = int(members[0])
        else:
            # Pick the member spatially nearest to last-visited so the
            # transition between buckets isn't catastrophic.
            d = _smoke_weighted_dist_one_to_many(inst, order[-1], members)
            cur = int(members[np.argmin(d)])
        # Smoke-NN walk within the bucket
        remaining = set(members.tolist())
        remaining.discard(cur)
        order.append(cur)
        while remaining:
            cand = np.fromiter(remaining, dtype=np.int64)
            d = _smoke_weighted_dist_one_to_many(inst, cur, cand)
            nxt = int(cand[np.argmin(d)])
            remaining.discard(nxt)
            order.append(nxt)
            cur = nxt
    tour = np.asarray(order, dtype=np.int64)
    assert tour.size == n
    return tour


def nn_priority_weighted(
    inst: WildfireInstance,
    start: int = 0,
    beta: float = 5.0,
) -> np.ndarray:
    """Greedy NN with a *priority bonus* in the per-step objective.

    At each step pick the unvisited waypoint ``v`` minimising
    ``smoke_dist(current, v) - β · priority[v]``.

    This is the strongest hand-crafted baseline — it sees both
    travel cost and priority at every step. ``β`` is a hand-tuned
    knob; setting it well requires knowing the relative scale of
    distance and priority, which a learned model would discover from
    data. We sweep over β in the benchmark to pick the best per
    instance — *that already gives the baseline an unfair advantage*,
    so beating it is a meaningful signal for the GNN.

    Implementation matches ``nn_smoke_weighted``: kd-tree-based
    candidate expansion, with the priority bonus folded into the
    score after spatial filtering.
    """
    n = inst.n
    visited = np.zeros(n, dtype=bool)
    tour = np.empty(n, dtype=np.int64)
    tour[0] = start
    visited[start] = True

    _ = inst.knn(min(32, n - 1))
    from scipy.spatial import cKDTree
    tree: cKDTree = inst._kdtree

    current = start
    for step in range(1, n):
        k = 32
        nxt = -1
        while True:
            k_eff = min(k, n)
            _, idx = tree.query(inst.coords[current], k=k_eff)
            idx = np.atleast_1d(idx)
            mask = ~visited[idx]
            if not mask.any():
                k *= 2
                if k > n:
                    remaining = np.flatnonzero(~visited)
                    d = _smoke_weighted_dist_one_to_many(inst, current, remaining)
                    score = d - beta * inst.priority[remaining]
                    nxt = int(remaining[np.argmin(score)])
                    break
                continue
            cand = idx[mask]
            d    = _smoke_weighted_dist_one_to_many(inst, current, cand)
            score = d - beta * inst.priority[cand]
            nxt = int(cand[np.argmin(score)])
            break
        tour[step] = nxt
        visited[nxt] = True
        current = nxt
    return tour


# --------------------------------------------------------------------------- #
# Neighbour-list 2-opt on smoke-weighted edges
# --------------------------------------------------------------------------- #

@njit(cache=True)
def _nl_2opt_smoke_inner(
    tour:        np.ndarray,    # (n,) int64
    pos_in_tour: np.ndarray,    # (n,) int64
    coords:      np.ndarray,    # (n, 2) float64
    smoke:       np.ndarray,    # (n,)   float64
    alpha:       float,
    knn:         np.ndarray,    # (n, K) int64 — spatial-NN (priority-blind)
    max_passes:  int,
) -> int:
    """JIT inner loop for ``nl_2opt_smoke_weighted``.

    Mirrors ``popmusic._neighbor_list_two_opt_inner`` exactly except that
    every edge length is multiplied by the smoke factor
    ``(1 + alpha · ½(smoke[u] + smoke[v]))``. The candidate set is still
    the *spatial* k-NN — that's a deliberate choice: spatial proximity
    is a reasonable proxy for "near in cost" because the smoke factor
    is bounded (≤ 1 + α), so a spatially-distant edge is at most a
    constant factor cheaper than a spatially-near one. The polish
    handles the slack.
    """
    n = tour.shape[0]
    K = knn.shape[1]
    n_swaps = 0

    for _ in range(max_passes):
        improved = False
        for pi in range(n - 1):
            a = tour[pi]
            b = tour[pi + 1]
            dx = coords[a, 0] - coords[b, 0]
            dy = coords[a, 1] - coords[b, 1]
            d_ab_eu = (dx * dx + dy * dy) ** 0.5
            f_ab    = 1.0 + alpha * 0.5 * (smoke[a] + smoke[b])
            d_ab    = d_ab_eu * f_ab

            for ki in range(K):
                c = knn[a, ki]
                pc = pos_in_tour[c]
                if pc <= pi + 1 or pc == n - 1:
                    continue

                dx = coords[a, 0] - coords[c, 0]
                dy = coords[a, 1] - coords[c, 1]
                d_ac_eu = (dx * dx + dy * dy) ** 0.5
                d_ac    = d_ac_eu * (1.0 + alpha * 0.5 * (smoke[a] + smoke[c]))

                d = tour[pc + 1]
                dx = coords[c, 0] - coords[d, 0]
                dy = coords[c, 1] - coords[d, 1]
                d_cd_eu = (dx * dx + dy * dy) ** 0.5
                d_cd    = d_cd_eu * (1.0 + alpha * 0.5 * (smoke[c] + smoke[d]))

                dx = coords[b, 0] - coords[d, 0]
                dy = coords[b, 1] - coords[d, 1]
                d_bd_eu = (dx * dx + dy * dy) ** 0.5
                d_bd    = d_bd_eu * (1.0 + alpha * 0.5 * (smoke[b] + smoke[d]))

                if d_ac + d_bd < d_ab + d_cd - 1e-9:
                    lo, hi = pi + 1, pc
                    while lo < hi:
                        tmp = tour[lo]
                        tour[lo] = tour[hi]
                        tour[hi] = tmp
                        pos_in_tour[tour[lo]] = lo
                        pos_in_tour[tour[hi]] = hi
                        lo += 1
                        hi -= 1
                    if lo == hi:
                        pos_in_tour[tour[lo]] = lo
                    n_swaps += 1
                    improved = True
                    b = tour[pi + 1]
                    dx = coords[a, 0] - coords[b, 0]
                    dy = coords[a, 1] - coords[b, 1]
                    d_ab_eu = (dx * dx + dy * dy) ** 0.5
                    d_ab    = d_ab_eu * (1.0 + alpha * 0.5 * (smoke[a] + smoke[b]))
        if not improved:
            break
    return n_swaps


def nl_2opt_smoke_weighted(
    inst:       WildfireInstance,
    tour:       np.ndarray,
    k:          int = 20,
    max_passes: int = 25,
) -> Tuple[np.ndarray, int]:
    """Polish a wildfire tour with smoke-weighted neighbour-list 2-opt.

    Parameters
    ----------
    inst : WildfireInstance
    tour : np.ndarray
        Starting tour (a permutation of [0, n)).
    k : int
        Spatial-NN candidates per node.
    max_passes : int
        Hard cap on full sweeps.

    Returns
    -------
    polished_tour, n_swaps
    """
    n = inst.n
    tour = np.asarray(tour, dtype=np.int64).copy()
    pos_in_tour = np.empty(n, dtype=np.int64)
    pos_in_tour[tour] = np.arange(n)
    knn = np.ascontiguousarray(inst.knn(k), dtype=np.int64)
    coords = np.ascontiguousarray(inst.coords, dtype=np.float64)
    smoke  = np.ascontiguousarray(inst.smoke,  dtype=np.float64)
    n_swaps = _nl_2opt_smoke_inner(
        tour, pos_in_tour, coords, smoke, float(inst.smoke_alpha),
        knn, max_passes,
    )
    return tour, int(n_swaps)


# --------------------------------------------------------------------------- #
# Multi-restart "strong heuristic" — proxy for an oracle (LKH can't be
# used here because the cost is position-dependent).
# --------------------------------------------------------------------------- #

def multi_restart_strong(
    inst:       WildfireInstance,
    n_restarts: int   = 16,
    beta_grid:  Tuple[float, ...] = (0.0, 2.0, 5.0, 10.0, 25.0),
    polish_k:   int   = 20,
    polish_passes: int = 25,
    seed:       int   = 0,
    verbose:    bool  = False,
) -> Tuple[np.ndarray, dict]:
    """Best tour over a battery of NN starts + smoke-weighted polishes.

    For each restart:
      * pick a random start node and a random β from ``beta_grid``
      * build initial tour with ``nn_priority_weighted(start, beta)``
      * polish with ``nl_2opt_smoke_weighted``

    Returns the tour with the lowest *full* wildfire ``tour_cost``
    (travel + λ · priority-delay) plus a small dict of provenance
    info. This is what we'll use as the *training label oracle* for
    the GNN — not the true optimum, but the strongest tour we can
    compute in a few seconds per instance.
    """
    rng = np.random.default_rng(seed)
    best_tour = None
    best_cost = np.inf
    best_info = {}

    for r in range(n_restarts):
        start = int(rng.integers(0, inst.n))
        beta  = float(rng.choice(np.asarray(beta_grid, dtype=np.float64)))

        if beta == 0.0:
            t0 = nn_smoke_weighted(inst, start=start)
        else:
            t0 = nn_priority_weighted(inst, start=start, beta=beta)

        t1, _ = nl_2opt_smoke_weighted(inst, t0,
                                       k=polish_k,
                                       max_passes=polish_passes)
        c = inst.tour_cost(t1)
        if c < best_cost:
            best_cost = c
            best_tour = t1
            best_info = {"restart": r, "start": start, "beta": beta}
        if verbose:
            print(f"  restart {r:2d}: start={start:5d} β={beta:5.1f}  "
                  f"cost={c:.1f}  best={best_cost:.1f}")
    return best_tour, {"best_cost": best_cost,
                       "n_restarts": n_restarts,
                       **best_info}


# --------------------------------------------------------------------------- #
# CLI — quick comparison + spatial-NN coverage diagnostic
# --------------------------------------------------------------------------- #

if __name__ == "__main__":
    import time
    from .wildfire_generator import generate_wildfire_complex

    print("=" * 78)
    print("Wildfire baseline calibration — gap to oracle (multi-restart strong)")
    print("=" * 78)
    print()

    for n in (500, 1000, 2500):
        print(f"--- n = {n} ---")
        gaps_nn = []; gaps_pri = []; gaps_pri_w = []
        coverage = []
        priority_share = []
        oracle_betas = []
        for seed in (0, 1, 2):
            inst = generate_wildfire_complex(n=n, seed=seed)

            # Spatial-NN + polish
            t = nn_smoke_weighted(inst)
            t, _ = nl_2opt_smoke_weighted(inst, t)
            br_nn = inst.tour_cost(t, breakdown=True)

            # Priority-first (extreme) + polish
            t = nn_priority_first(inst)
            t, _ = nl_2opt_smoke_weighted(inst, t)
            br_pf = inst.tour_cost(t, breakdown=True)

            # Priority-weighted at β=5 + polish
            t = nn_priority_weighted(inst, beta=5.0)
            t, _ = nl_2opt_smoke_weighted(inst, t)
            br_pw = inst.tour_cost(t, breakdown=True)

            # Multi-restart oracle proxy
            oracle, info = multi_restart_strong(
                inst, n_restarts=24, seed=seed)
            br_or = inst.tour_cost(oracle, breakdown=True)

            gap_nn   = 100 * (br_nn["total"]  - br_or["total"]) / br_or["total"]
            gap_pri  = 100 * (br_pf["total"]  - br_or["total"]) / br_or["total"]
            gap_pri_w= 100 * (br_pw["total"]  - br_or["total"]) / br_or["total"]
            gaps_nn.append(gap_nn); gaps_pri.append(gap_pri); gaps_pri_w.append(gap_pri_w)
            priority_share.append(br_or["priority_share"])
            oracle_betas.append(info.get("beta"))

            # Spatial-top-20 coverage of oracle edges
            knn = inst.knn(20)
            tour_edges = set()
            for i in range(inst.n):
                a, b = oracle[i], oracle[(i + 1) % inst.n]
                tour_edges.add((min(a, b), max(a, b)))
            in_knn = sum(1 for a, b in tour_edges
                         if b in knn[a] or a in knn[b])
            coverage.append(100 * in_knn / len(tour_edges))

        print(f"  oracle priority-share (mean): {np.mean(priority_share)*100:.1f}%")
        print(f"  oracle best β across seeds:   {oracle_betas}")
        print(f"  gap to oracle (mean across 3 seeds):")
        print(f"     nn_smoke_weighted    +polish:  +{np.mean(gaps_nn):.2f}%")
        print(f"     nn_priority_first    +polish:  +{np.mean(gaps_pri):.2f}%")
        print(f"     nn_priority_weighted +polish:  +{np.mean(gaps_pri_w):.2f}%   (β=5 fixed)")
        print(f"  spatial-top-20 coverage of oracle edges: "
              f"{np.mean(coverage):.1f}%")
        print()
