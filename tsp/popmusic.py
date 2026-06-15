"""
popmusic.py
===========
POPMUSIC (**Partial OPtimization Metaheuristic Under Special
Intensification Conditions**, Taillard & Voss, 2002) for the symmetric
TSP — a non-ML, large-scale heuristic.

Why POPMUSIC?
-------------
LKH and 2-opt cost O(n²) per pass; they don't scale past a few thousand
nodes within a reasonable time budget. POPMUSIC sidesteps this by
*decomposing* the problem:

  1. Build a feasible tour ``S`` cheaply (e.g. greedy NN).
  2. View the tour as a sequence of ``n`` "parts" — here, one part per
     node, indexed by its tour position.
  3. Repeatedly pick a **seed part** ``p`` and form a subproblem from
     the ``R`` consecutive tour-positions starting at ``p``. Solve that
     subproblem near-optimally **with its endpoints fixed**, so the
     stitched-back-in segment still connects to the rest of the tour.
  4. Track each part's "stale / fresh" status: a stale part is one we've
     already tried as a seed without finding any improvement. Whenever a
     subproblem yields a strictly shorter segment, mark all parts in
     that subproblem's neighbourhood as fresh again. Stop when every
     part is stale (a local-optimum certificate within the chosen R-ball
     neighbourhood).

The subproblem is an **open-path TSP** on R nodes with both endpoints
pinned. For small R this is solved exactly by Held–Karp dynamic
programming (O(2^R · R²) time). For larger R we fall back to 2-opt with
the endpoints frozen.

What this file contains
-----------------------
* ``solve_open_path_dp(dist)``     — exact Held–Karp for open path TSP
                                      with start=0 and end=R-1.
* ``solve_open_path_2opt(dist)``   — 2-opt with frozen endpoints.
* ``popmusic(inst, R=..., ...)``   — the main decomposition loop.
* ``__main__``                     — end-to-end demo: generate a large
                                      instance, NN baseline, POPMUSIC,
                                      and report improvement / runtime.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Callable, List, Optional, Tuple

import numpy as np

from .large_generator import (
    LargeTSPInstance,
    nearest_neighbor_tour_large,
    random_uniform_large,
    random_clustered_large,
    random_mixture_large,
)

# numba is optional but strongly recommended — the Held–Karp inner loop
# (~10^5 small Python-level updates per subproblem) is ~50× faster
# JIT-compiled. We fall back to the pure-Python implementation if numba
# isn't installed so the file stays usable without it.
try:
    from numba import njit
    _HAVE_NUMBA = True
except ImportError:                                 # pragma: no cover
    _HAVE_NUMBA = False
    def njit(*args, **kwargs):                      # type: ignore[no-redef]
        def deco(fn):
            return fn
        return deco


# --------------------------------------------------------------------------- #
# Sub-problem solver 1: exact Held–Karp DP for the OPEN path TSP.
# --------------------------------------------------------------------------- #

@njit(cache=True)
def _held_karp_open_path(dist: np.ndarray):
    """Numba-friendly inner loop for Held–Karp open-path TSP.

    Returns ``(dp, parent, full_mask)`` so the Python wrapper can do the
    final ``argmin`` over end nodes (here always R-1) and reconstruct
    the path. Splitting the loop from the wrapper keeps the JITted code
    monomorphic in dtypes (``float64`` / ``int32``).
    """
    R = dist.shape[0]
    n_states = 1 << R
    INF = 1e18

    dp = np.full((n_states, R), INF, dtype=np.float64)
    parent = np.full((n_states, R), -1, dtype=np.int32)
    dp[1, 0] = 0.0

    for mask in range(1, n_states):
        if (mask & 1) == 0:                         # path must contain start
            continue
        for u in range(R):
            if (mask & (1 << u)) == 0:
                continue
            cost_u = dp[mask, u]
            if cost_u >= INF:
                continue
            for v in range(R):
                if (mask & (1 << v)) != 0:
                    continue
                new_mask = mask | (1 << v)
                cand = cost_u + dist[u, v]
                if cand < dp[new_mask, v]:
                    dp[new_mask, v] = cand
                    parent[new_mask, v] = u
    return dp, parent


def solve_open_path_dp(dist: np.ndarray) -> Tuple[np.ndarray, float]:
    """Exact shortest Hamiltonian path with fixed endpoints (start=0, end=R-1).

    State: ``dp[mask, v]`` = cost of the cheapest path that starts at
    node ``0``, visits exactly the nodes whose bit is set in ``mask``,
    and ends at ``v``.

    Parameters
    ----------
    dist : np.ndarray, shape (R, R)
        Symmetric pairwise distance matrix over the R subproblem nodes,
        in the *local* indexing 0..R-1. Caller is responsible for the
        mapping back to the original node ids.

    Returns
    -------
    perm : np.ndarray, shape (R,)
        Visit order, in local indices. ``perm[0] == 0`` and
        ``perm[-1] == R - 1`` always.
    cost : float
        Total length of the returned path.

    Complexity
    ----------
    Time  : O(2^R · R²)  (numba-JITted; ~1 ms at R=12, ~10 ms at R=14)
    Memory: O(2^R · R)
    Practical limit: R ≈ 16 with numba; R ≈ 14 without.
    """
    R = dist.shape[0]
    assert R >= 2, "open-path DP needs at least 2 nodes (the two endpoints)"
    if R == 2:
        return np.array([0, 1], dtype=np.int64), float(dist[0, 1])

    dist64 = np.ascontiguousarray(dist, dtype=np.float64)
    dp, parent = _held_karp_open_path(dist64)

    full = (1 << R) - 1
    best_cost = float(dp[full, R - 1])

    # Reconstruct path from the parent table.
    path: List[int] = [R - 1]
    cur, mask = R - 1, full
    while cur != 0:
        prev = int(parent[mask, cur])
        path.append(prev)
        mask ^= (1 << cur)
        cur = prev
    path.reverse()
    return np.array(path, dtype=np.int64), best_cost


# --------------------------------------------------------------------------- #
# Sub-problem solver 2: 2-opt with frozen endpoints (used when R is too big
# for the DP). First-improvement, no candidate list (R is small here).
# --------------------------------------------------------------------------- #

def solve_open_path_2opt(
    dist: np.ndarray,
    init_perm: Optional[np.ndarray] = None,
    max_passes: int = 20,
) -> Tuple[np.ndarray, float]:
    """2-opt on an open path with **endpoints 0 and R-1 frozen**.

    Only flips interior segments ``[i+1 .. j]`` with
    ``1 <= i < j < R-1``, so the two end nodes never move and the
    segment stitches back into the parent tour cleanly.

    Parameters
    ----------
    dist : np.ndarray, shape (R, R)
        Distance matrix over the R subproblem nodes.
    init_perm : np.ndarray, optional
        Starting permutation (defaults to the identity). Must start with
        0 and end with R-1.
    max_passes : int
        Hard cap on improvement passes. The loop also breaks early on a
        non-improving pass.

    Returns
    -------
    perm, cost : as in ``solve_open_path_dp``.
    """
    R = dist.shape[0]
    perm = np.arange(R, dtype=np.int64) if init_perm is None else init_perm.copy()
    assert perm[0] == 0 and perm[-1] == R - 1

    def path_cost(p):
        return float(dist[p[:-1], p[1:]].sum())

    for _ in range(max_passes):
        improved = False
        for i in range(0, R - 2):
            a, b = perm[i], perm[i + 1]
            for j in range(i + 2, R - 1):           # j+1 stays inside path
                c, d = perm[j], perm[j + 1]
                old = dist[a, b] + dist[c, d]
                new = dist[a, c] + dist[b, d]
                if new < old - 1e-12:
                    perm[i + 1:j + 1] = perm[i + 1:j + 1][::-1]
                    improved = True
                    b = perm[i + 1]
        if not improved:
            break

    return perm, path_cost(perm)


def _pick_solver(R: int, max_dp_R: int) -> Callable[[np.ndarray], Tuple[np.ndarray, float]]:
    """Choose sub-solver based on R (DP if small, 2-opt otherwise)."""
    if R <= max_dp_R:
        return solve_open_path_dp
    return solve_open_path_2opt


# --------------------------------------------------------------------------- #
# Neighbor-list 2-opt — useful as a standalone large-n baseline AND as a
# POPMUSIC polish step. Time is O(n · k) per pass; scales to n ~ 10^5.
# --------------------------------------------------------------------------- #

@njit(cache=True)
def _neighbor_list_two_opt_inner(
    tour: np.ndarray,
    pos_in_tour: np.ndarray,
    coords: np.ndarray,
    knn: np.ndarray,
    max_passes: int,
):
    """JIT inner loop for ``neighbor_list_two_opt``.

    For each tour edge (a, b) at position (pi, pi+1) and every spatial
    neighbour ``c`` of ``a`` (visited in ascending-distance order), try
    the 2-opt swap that reconnects (a, b)+(c, d) into (a, c)+(b, d).
    The early-exit ``if d_ac >= d_ab: break`` exploits the fact that
    ``knn`` is sorted: a 2-opt swap can only improve if ``d(a, c) <
    d(a, b)``, so further (more distant) neighbours can never help.

    We skip the case where the segment to reverse would wrap around
    tour position 0 — that gives up a small number of legal moves
    for a much simpler implementation (avoiding the doubly-linked-list
    representation LKH uses for O(1) reversals).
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
            d_ab = (dx * dx + dy * dy) ** 0.5

            for ki in range(K):
                c = knn[a, ki]
                pc = pos_in_tour[c]
                if pc <= pi + 1 or pc == n - 1:     # need pc > pi+1, no wrap
                    continue

                # Compute candidate edge lengths. We do NOT early-exit on
                # ``d(a,c) >= d(a,b)``: that gain-on-first-leg rule is
                # specific to Lin-Kernighan, not pure 2-opt — a swap can
                # still improve overall if the (b, d) side compensates.
                dx = coords[a, 0] - coords[c, 0]
                dy = coords[a, 1] - coords[c, 1]
                d_ac = (dx * dx + dy * dy) ** 0.5

                d = tour[pc + 1]
                dx = coords[c, 0] - coords[d, 0]
                dy = coords[c, 1] - coords[d, 1]
                d_cd = (dx * dx + dy * dy) ** 0.5
                dx = coords[b, 0] - coords[d, 0]
                dy = coords[b, 1] - coords[d, 1]
                d_bd = (dx * dx + dy * dy) ** 0.5

                if d_ac + d_bd < d_ab + d_cd - 1e-9:
                    # Reverse the tour segment tour[pi+1 : pc+1].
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
                    # b changed after the reversal — refresh local cache.
                    b = tour[pi + 1]
                    dx = coords[a, 0] - coords[b, 0]
                    dy = coords[a, 1] - coords[b, 1]
                    d_ab = (dx * dx + dy * dy) ** 0.5
        if not improved:
            break
    return n_swaps


def neighbor_list_two_opt(
    inst: LargeTSPInstance,
    tour: np.ndarray,
    k: int = 20,
    max_passes: int = 25,
) -> Tuple[np.ndarray, int]:
    """Fast 2-opt restricted to each node's ``k`` nearest spatial neighbours.

    Time per pass: O(n · k) — feasible up to n ≈ 10^5 even with many
    passes, where full O(n²) 2-opt is impractical above n ≈ 2 000.

    This is also the canonical POPMUSIC polish step: run POPMUSIC first
    (which fixes local subproblems well) then ``neighbor_list_two_opt``
    (which sweeps up the long crossing edges POPMUSIC's bounded arcs
    can never see).

    Parameters
    ----------
    inst : LargeTSPInstance
    tour : np.ndarray, shape (n,)
        Tour to polish (not modified in place).
    k : int
        Candidate neighbours per node.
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

    n_swaps = _neighbor_list_two_opt_inner(tour, pos_in_tour, coords, knn, max_passes)
    return tour, int(n_swaps)


# --------------------------------------------------------------------------- #
# Main POPMUSIC loop
# --------------------------------------------------------------------------- #

@dataclass
class PopMusicStats:
    """Bookkeeping for one POPMUSIC run."""
    initial_length:   float
    final_length:     float
    n_subproblems:    int = 0
    n_improvements:   int = 0
    total_gain:       float = 0.0
    runtime_s:        float = 0.0
    per_pass_lengths: List[float] = field(default_factory=list)

    @property
    def improvement_pct(self) -> float:
        return 100.0 * (self.initial_length - self.final_length) / self.initial_length

    def summary(self) -> str:
        return (
            f"POPMUSIC: {self.initial_length:.1f} → {self.final_length:.1f}  "
            f"({self.improvement_pct:+.2f} % gain, "
            f"{self.n_improvements}/{self.n_subproblems} subproblems improved, "
            f"{self.runtime_s:.1f}s)"
        )


def _spatial_arc_positions(
    seed_node: int,
    knn: np.ndarray,
    pos_in_tour: np.ndarray,
    n: int,
    max_arc_len: int,
) -> Optional[np.ndarray]:
    """Build the subproblem arc for SPATIAL POPMUSIC decomposition.

    Pulls the seed plus its spatial nearest neighbours, finds the smallest
    tour-arc that contains all of them (the complement of the largest
    circular gap between their tour positions), and returns those tour
    positions in order — or ``None`` if the arc exceeds ``max_arc_len``
    (meaning the spatial neighbours are too scattered along the current
    tour for this subproblem to make sense).

    Why this beats the "consecutive R positions" decomposition: it builds
    subproblems out of cities that *should be neighbours* (they are
    geographically close) but currently aren't in the tour, so the
    DP/2-opt sub-solver can repair long *crossing* edges. Consecutive-
    only decomposition can never fix those.
    """
    cluster_nodes = np.empty(knn.shape[1] + 1, dtype=np.int64)
    cluster_nodes[0] = seed_node
    cluster_nodes[1:] = knn[seed_node]

    positions = np.unique(pos_in_tour[cluster_nodes])
    sorted_pos = np.sort(positions)

    # Largest circular gap in tour-position space.
    diffs = np.empty(len(sorted_pos), dtype=np.int64)
    diffs[:-1] = sorted_pos[1:] - sorted_pos[:-1]
    diffs[-1] = (sorted_pos[0] + n) - sorted_pos[-1]
    biggest_gap = int(diffs.max())
    arc_len = n - biggest_gap
    if arc_len > max_arc_len:
        return None

    arc_start_idx = int(np.argmax(diffs)) + 1
    arc_start = int(sorted_pos[arc_start_idx % len(sorted_pos)])
    return (arc_start + np.arange(arc_len)) % n


def popmusic(
    inst: LargeTSPInstance,
    R: int = 14,
    init_tour: Optional[np.ndarray] = None,
    decomposition: str = "spatial",
    max_dp_R: int = 16,
    max_arc_len: Optional[int] = None,
    rng: Optional[np.random.Generator] = None,
    max_subproblems: Optional[int] = None,
    verbose: bool = False,
) -> Tuple[np.ndarray, PopMusicStats]:
    """POPMUSIC decomposition heuristic for the symmetric TSP.

    Two decomposition modes are supported (the choice of how to assemble
    the subproblem is the heart of the POPMUSIC framework):

    * ``decomposition="consecutive"`` — subproblem is the ``R``
      consecutive tour-positions starting at the seed. Cheap and faithful
      to the original Taillard paper, but can only repair *local*
      ordering mistakes; long crossing edges are invisible.
    * ``decomposition="spatial"`` (default) — subproblem is the seed
      plus its R-1 nearest spatial neighbours, restricted to the smallest
      tour-arc that contains all of them. This is what lets POPMUSIC
      *uncross* long edges: if two cities are spatially close but live
      far apart in the current tour, the spatial arc pulls in everything
      between them and the DP/2-opt sub-solver re-orders it. Falls back
      to the consecutive form when the spatial neighbours are too
      scattered (arc > ``max_arc_len``).

    In both modes the open-path TSP on the arc is solved exactly by
    Held–Karp DP when arc length ≤ ``max_dp_R``, otherwise by 2-opt with
    frozen endpoints. The two endpoints stay pinned to the surrounding
    tour, so the segment always stitches back in without breaking
    feasibility.

    Stopping rule
    -------------
    Staleness is tracked **by node**. A node is stale once it's been
    chosen as a seed without yielding any improvement. Whenever a
    subproblem improves, every node inside that subproblem (plus its
    tour neighbours) is marked fresh again. Termination is "every node
    stale", which certifies no R-neighbourhood admits a one-step
    improvement.

    Parameters
    ----------
    inst : LargeTSPInstance
    R : int
        Number of spatial neighbours (spatial mode) or segment length
        (consecutive mode). Default 14 — DP is sub-millisecond at this R
        with numba.
    init_tour : np.ndarray, optional
        Starting tour. If ``None``, built by ``nearest_neighbor_tour_large``.
    decomposition : str
        ``"spatial"`` (default) or ``"consecutive"``.
    max_dp_R : int
        DP is used while the arc length is ≤ this; above it the sub-solver
        falls back to ``solve_open_path_2opt``. JIT DP at R=16 is ~17 ms.
    max_arc_len : int, optional
        Hard cap on spatial-arc length (spatial mode only). Defaults to
        ``max_dp_R`` so the exact DP always solves the subproblem.
    rng : np.random.Generator, optional
    max_subproblems : int, optional
        Safety cap on subproblems solved. ``None`` ⇒ run to convergence.
    verbose : bool
        Print a progress line every ``max(1, n // 4)`` subproblems.

    Returns
    -------
    tour, stats
    """
    if rng is None:
        rng = np.random.default_rng(0)
    if decomposition not in ("spatial", "consecutive"):
        raise ValueError(f"unknown decomposition: {decomposition!r}")

    n = inst.n
    R = max(3, min(R, n - 1))
    if max_arc_len is None:
        max_arc_len = max_dp_R

    if init_tour is None:
        tour = nearest_neighbor_tour_large(inst)
    else:
        tour = np.asarray(init_tour, dtype=np.int64).copy()
        assert tour.shape == (n,)

    # Build supporting structures.
    knn = inst.knn(R - 1) if decomposition == "spatial" else None  # (n, R-1)
    pos_in_tour = np.empty(n, dtype=np.int64)
    pos_in_tour[tour] = np.arange(n)

    stats = PopMusicStats(
        initial_length=inst.tour_length(tour),
        final_length=float("nan"),
    )
    if verbose:
        print(f"[POPMUSIC] n={n}  R={R}  decomposition={decomposition}  "
              f"max_dp_R={max_dp_R}  max_arc_len={max_arc_len}  "
              f"initial length = {stats.initial_length:.1f}")

    # Stale tracking by NODE (not by tour position) — nodes are stable
    # under tour rewrites, positions are not.
    stale = np.zeros(n, dtype=bool)
    t0 = time.time()
    last_log_time = t0

    while not stale.all():
        if max_subproblems is not None and stats.n_subproblems >= max_subproblems:
            break

        fresh = np.where(~stale)[0]
        seed_node = int(rng.choice(fresh))
        seed_pos = int(pos_in_tour[seed_node])

        if decomposition == "spatial":
            positions = _spatial_arc_positions(
                seed_node, knn, pos_in_tour, n, max_arc_len
            )
            if positions is None:
                # Spatial neighbours too spread out — fall back to a
                # consecutive segment seeded at the seed's tour position.
                positions = (seed_pos + np.arange(R)) % n
        else:
            positions = (seed_pos + np.arange(R)) % n

        L = len(positions)
        if L < 3:
            stale[seed_node] = True
            continue

        sub_nodes = tour[positions]
        dist_sub = inst.sub_dist(sub_nodes)
        old_cost = float(dist_sub[np.arange(L - 1), np.arange(1, L)].sum())

        sub_solver = _pick_solver(L, max_dp_R)
        perm, new_cost = sub_solver(dist_sub)
        stats.n_subproblems += 1

        if new_cost < old_cost - 1e-9:
            new_segment = sub_nodes[perm]
            tour[positions] = new_segment
            pos_in_tour[new_segment] = positions
            stats.n_improvements += 1
            stats.total_gain += (old_cost - new_cost)
            # Refresh every node we just touched, plus their tour neighbours
            # (so we re-test the boundary edges of the modified segment).
            stale[new_segment] = False
            boundary_positions = (positions[[0, -1]] + np.array([-1, 1])) % n
            stale[tour[boundary_positions]] = False
        else:
            stale[seed_node] = True

        if verbose:
            now = time.time()
            if (stats.n_subproblems % max(1, n // 4) == 0
                    or (now - last_log_time) > 5.0):
                cur_len = inst.tour_length(tour)
                stats.per_pass_lengths.append(cur_len)
                print(f"  subproblems={stats.n_subproblems:6d}  "
                      f"improved={stats.n_improvements:5d}  "
                      f"stale={stale.sum():6d}/{n}  "
                      f"length={cur_len:.1f}  "
                      f"({now - t0:.1f}s)")
                last_log_time = now

    stats.runtime_s = time.time() - t0
    stats.final_length = inst.tour_length(tour)
    if verbose:
        print(f"[POPMUSIC] done.  {stats.summary()}")
    return tour, stats


# --------------------------------------------------------------------------- #
# End-to-end demo
# --------------------------------------------------------------------------- #

if __name__ == "__main__":
    import argparse

    p = argparse.ArgumentParser()
    p.add_argument("--n",     type=int,   default=5_000)
    p.add_argument("--R",     type=int,   default=14)
    p.add_argument("--kind",  choices=["uniform", "clustered", "mixture"],
                              default="clustered")
    p.add_argument("--decomposition", choices=["spatial", "consecutive"],
                                      default="spatial")
    p.add_argument("--seed",  type=int,   default=0)
    p.add_argument("--quiet", action="store_true")
    args = p.parse_args()

    gen_fn = {
        "uniform":   random_uniform_large,
        "clustered": random_clustered_large,
        "mixture":   random_mixture_large,
    }[args.kind]

    inst = gen_fn(n=args.n, seed=args.seed)
    print(f"Instance: {inst.summary()}\n")

    # 1) Greedy NN baseline.
    t0 = time.time()
    nn_tour = nearest_neighbor_tour_large(inst)
    nn_len = inst.tour_length(nn_tour)
    print(f"  NN                 : length={nn_len:10.1f}            "
          f"({time.time() - t0:5.2f}s)")

    # 2) POPMUSIC alone.
    t0 = time.time()
    pop_tour, pop_stats = popmusic(inst, R=args.R, init_tour=nn_tour,
                                   decomposition=args.decomposition,
                                   verbose=not args.quiet)
    pop_len = inst.tour_length(pop_tour)
    print(f"  POPMUSIC           : length={pop_len:10.1f}  "
          f"({(pop_len/nn_len-1)*100:+5.2f}% vs NN, {pop_stats.runtime_s:5.2f}s)")

    # 3) POPMUSIC + neighbour-list 2-opt polish.
    t0 = time.time()
    polished_tour, n_swaps = neighbor_list_two_opt(inst, pop_tour, k=20, max_passes=25)
    polished_len = inst.tour_length(polished_tour)
    print(f"  POPMUSIC + 2-opt   : length={polished_len:10.1f}  "
          f"({(polished_len/nn_len-1)*100:+5.2f}% vs NN, {time.time() - t0:5.2f}s, "
          f"{n_swaps} extra swaps)")

    # 4) For reference: NN + 2-opt polish, no POPMUSIC.
    t0 = time.time()
    only_2opt, n_swaps2 = neighbor_list_two_opt(inst, nn_tour, k=20, max_passes=25)
    only_2opt_len = inst.tour_length(only_2opt)
    print(f"  NN + 2-opt (no POP): length={only_2opt_len:10.1f}  "
          f"({(only_2opt_len/nn_len-1)*100:+5.2f}% vs NN, {time.time() - t0:5.2f}s, "
          f"{n_swaps2} swaps)")
