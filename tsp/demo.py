"""
demo.py
=======
End-to-end demo for the "base case":

  1. Generate random Euclidean TSP instances of varying size.
  2. Solve each with LKH (ground truth).
  3. Compute the nearest-neighbor (+2-opt) baseline.
  4. Compare tour lengths & runtimes.
  5. Plot one instance with both tours overlaid.

This is meant to be the skeleton that gets pasted into the notebook -
each section below corresponds to a notebook cell.
"""

from __future__ import annotations

import time

import matplotlib.pyplot as plt
import numpy as np

from .generator import random_uniform_instance, random_clustered_instance
from .lkh_solver import solve_with_lkh
from .baselines import nearest_neighbor_tour, two_opt


def plot_tour(inst, tour, ax=None, title=None, color="C0"):
    ax = ax or plt.gca()
    coords = inst.coords
    order = np.append(tour, tour[0])
    ax.plot(coords[order, 0], coords[order, 1], "-o", color=color, markersize=3, linewidth=1)
    ax.set_title(title or inst.name)
    ax.set_aspect("equal")
    return ax


def run_comparison(n: int, seed: int = 0, lkh_time_limit: float = 10.0):
    """Generate one instance of size `n`, solve with LKH + NN/2-opt, report."""
    inst = random_uniform_instance(n=n, seed=seed, name=f"demo_n{n}")

    # --- Baseline ---
    t0 = time.time()
    nn_tour = nearest_neighbor_tour(inst)
    nn_len = inst.tour_length(nn_tour)
    t_nn = time.time() - t0

    t0 = time.time()
    two_opt_tour = two_opt(inst, nn_tour, max_iters=50)
    two_opt_len = inst.tour_length(two_opt_tour)
    t_2opt = time.time() - t0

    # --- LKH ---
    result = solve_with_lkh(inst, runs=1, seed=1, time_limit=lkh_time_limit)

    print(f"--- n={n} ---")
    print(f"Nearest Neighbor:     {nn_len:10.2f}  ({t_nn:.3f}s)")
    print(f"NN + 2-opt:           {two_opt_len:10.2f}  ({t_2opt:.3f}s)")
    print(f"LKH:                  {result.tour_length:10.2f}  ({result.runtime_s:.3f}s)")
    print(f"  NN gap vs LKH:      {(nn_len / result.tour_length - 1) * 100:5.1f}%")
    print(f"  2-opt gap vs LKH:   {(two_opt_len / result.tour_length - 1) * 100:5.1f}%")

    return inst, {
        "nn": (nn_tour, nn_len, t_nn),
        "two_opt": (two_opt_tour, two_opt_len, t_2opt),
        "lkh": (result.tour, result.tour_length, result.runtime_s),
    }


if __name__ == "__main__":
    # Sweep over a few sizes
    for n in (20, 50, 100, 200, 500):
        run_comparison(n, seed=0)
        print()

    # Plot a single instance for visual sanity check
    inst, results = run_comparison(50, seed=1)

    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    plot_tour(inst, results["nn"][0], ax=axes[0],
              title=f"Nearest Neighbor ({results['nn'][1]:.1f})", color="C1")
    plot_tour(inst, results["two_opt"][0], ax=axes[1],
              title=f"NN + 2-opt ({results['two_opt'][1]:.1f})", color="C2")
    plot_tour(inst, results["lkh"][0], ax=axes[2],
              title=f"LKH ({results['lkh'][1]:.1f})", color="C3")
    plt.tight_layout()
    plt.savefig("demo_comparison.png", dpi=120)
    print("Saved plot to demo_comparison.png")

    # Quick look at the clustered generator too
    clustered = random_clustered_instance(n=200, n_clusters=6, seed=0)
    print("\n", clustered.summary())
