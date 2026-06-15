"""
geo_comparison.py
=================
Three-part demo:

  Part 1 — Visualise cost configs
      Same 30 nodes, four different CostConfigs applied to London.
      Shows how the LKH-optimal tour changes when you optimise for
      travel time, priority, or rush-hour blends vs pure distance.

  Part 2 — Train two models
      GEO model:   TSPGNN(node_dim=6, edge_dim=6)
                   trained on a mix of cities (London, Manhattan, Paris)
                   and a mix of CostConfigs.
      PLAIN model: TSPGNN(node_dim=2, edge_dim=4)
                   trained on random uniform TSP instances (existing pipeline).

  Part 3 — Compare on geo test instances
      Both models are evaluated on held-out geo test instances
      (same cities, same cost mix as geo training set).
      LKH is the gold standard.
      The plain model sees a stripped graph (coords + dist only).
      The geo model sees the full 6-dim feature graph.
      Results are printed as a table and plotted.

Usage
-----
    python -m tsp.geo_comparison              # full run
    python -m tsp.geo_comparison --n 50 --n-train 60 --quick   # fast smoke test
"""

from __future__ import annotations

import argparse
import itertools
import time
from collections import defaultdict
from pathlib import Path

import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.lines import Line2D
import numpy as np
import torch

from .cities import LONDON, MANHATTAN, PARIS, ALL_CITIES
from .data import instance_to_graph, TSPGraphDataset
from .generator import random_uniform_instance
from .geo_data import (
    generate_geo_dataset, GeoTSPDataset, geo_instance_to_graph,
    solve_geo_with_lkh, GEO_NODE_DIM, GEO_EDGE_DIM,
)
from .geo_generator import (
    CostConfig, synthetic_city_instance,
    COST_DISTANCE, COST_TRAVEL_TIME, COST_PRIORITY, COST_MORNING_RUSH,
)
from .lkh_solver import solve_with_lkh
from .models.gnn_heatmap import TSPGNN
from .reconstruct import greedy_reconstruct
from .baselines import nearest_neighbor_tour, two_opt
from .train import train


# ------------------------------------------------------------------ #
# Cost configs used throughout
# ------------------------------------------------------------------ #

COST_CONFIGS = {
    "distance":     COST_DISTANCE,
    "travel_time":  COST_TRAVEL_TIME,
    "priority":     COST_PRIORITY,
    "morning_rush": COST_MORNING_RUSH,
}

CITIES = {
    "London":    LONDON,
    "Manhattan": MANHATTAN,
    "Paris":     PARIS,
}

_PRIORITY_CMAP = plt.cm.RdYlGn   # red = low priority, green = high


# =========================================================================== #
# Part 1: Visualise cost configs
# =========================================================================== #

def _plot_cost_instance(inst, tour, ax, title):
    coords  = inst.coords
    ex      = inst.extra
    n       = inst.n

    priorities = ex.get("priority", np.ones(n) * 0.5)
    sizes      = 50 + 150 * priorities           # bigger = more urgent

    # Tour path
    order = np.append(tour, tour[0])
    ax.plot(coords[order, 1], coords[order, 0],
            "-", color="steelblue", alpha=0.55, linewidth=1.2, zorder=2)

    # Visit order labels on first 5 stops
    for rank, node in enumerate(tour[:5]):
        ax.annotate(str(rank + 1),
                    (coords[node, 1], coords[node, 0]),
                    fontsize=7, ha="center", va="center",
                    color="white", fontweight="bold", zorder=5)

    # Nodes coloured by priority (red = low, green = high)
    sc = ax.scatter(coords[:, 1], coords[:, 0],
                    c=priorities, cmap=_PRIORITY_CMAP,
                    vmin=0, vmax=1, s=sizes, zorder=3,
                    edgecolors="k", linewidths=0.5)

    cost_val = inst.dist_matrix
    tour_cost = inst.tour_length(tour)
    ax.set_title(f"{title}\ntour cost = {tour_cost:.0f}", fontsize=9)
    ax.set_xlabel("lon", fontsize=7); ax.set_ylabel("lat", fontsize=7)
    ax.tick_params(labelsize=6)
    return sc


def visualise_cost_configs(city_cfg, n=30, seed=7, out_path="cost_config_comparison.png"):
    """Plot the same n nodes solved under each CostConfig."""
    print("Part 1: visualising cost configs...")
    fig, axes = plt.subplots(2, 2, figsize=(13, 10))
    sc = None

    for ax, (label, cost) in zip(axes.flat, COST_CONFIGS.items()):
        inst   = synthetic_city_instance(city_cfg, n=n, seed=seed, cost=cost)
        result = solve_geo_with_lkh(inst, time_limit=5.0)
        sc = _plot_cost_instance(inst, result.tour, ax, label)

    # Shared colourbar (priority)
    cbar = fig.colorbar(sc, ax=axes, orientation="vertical", fraction=0.02, pad=0.04)
    cbar.set_label("node priority (green = urgent)", fontsize=8)
    cbar.ax.tick_params(labelsize=7)

    # Legend: first-5-visits annotation
    legend_handles = [
        Line2D([0], [0], marker="o", color="steelblue",
               linestyle="-", markersize=6, label="tour path"),
        Line2D([0], [0], marker="o", color="gray", linestyle="None",
               markersize=8, label="node (size ∝ priority)"),
        mpatches.Patch(color="none",
                       label="numbers = first 5 stops"),
    ]
    fig.legend(handles=legend_handles, loc="lower center",
               ncol=3, fontsize=8, bbox_to_anchor=(0.5, -0.01))

    fig.suptitle(
        f"Same {n} London nodes — LKH tour under four cost metrics\n"
        "Node size & colour = priority score. "
        "Priority-weighted tours visit urgent (green) nodes early.",
        fontsize=10, y=1.01,
    )
    plt.tight_layout()
    plt.savefig(out_path, dpi=120, bbox_inches="tight")
    print(f"  Saved → {out_path}")
    plt.close()


# =========================================================================== #
# Part 2: Train models
# =========================================================================== #

def _build_geo_train_val(n_nodes, n_per_combo, k, lkh_time_limit):
    """Mix of cities × costs for geo model training."""
    train_graphs, val_graphs = [], []
    n_val = max(3, n_per_combo // 5)

    for city_name, city_cfg in CITIES.items():
        for cost_name, cost in COST_CONFIGS.items():
            print(f"    {city_name} / {cost_name}  (n_train={n_per_combo}, n_val={n_val})")
            ds_train = generate_geo_dataset(
                city_cfg, n_per_combo, n_nodes, k=k,
                base_seed=0, lkh_time_limit=lkh_time_limit, cost=cost,
            )
            ds_val = generate_geo_dataset(
                city_cfg, n_val, n_nodes, k=k,
                base_seed=50_000, lkh_time_limit=lkh_time_limit, cost=cost,
            )
            train_graphs.extend(ds_train.graphs)
            val_graphs.extend(ds_val.graphs)

    return GeoTSPDataset(train_graphs), GeoTSPDataset(val_graphs)


def _build_plain_train_val(n_nodes, n_train, k, lkh_time_limit):
    """Random uniform instances for plain model training."""
    from .data import generate_labeled_dataset
    train_set = generate_labeled_dataset(
        n_instances=n_train, n_nodes=n_nodes, k=k,
        base_seed=0, lkh_time_limit=lkh_time_limit,
    )
    val_set = generate_labeled_dataset(
        n_instances=max(10, n_train // 5), n_nodes=n_nodes, k=k,
        base_seed=100_000, lkh_time_limit=lkh_time_limit,
    )
    return train_set, val_set


def train_models(n_nodes, n_per_combo, epochs, k, lkh_time_limit):
    print("\nPart 2: training models...")
    n_geo_train = n_per_combo * len(CITIES) * len(COST_CONFIGS)
    n_plain_train = n_geo_train   # same total size for fair comparison

    print(f"  Geo training set:  {n_geo_train} graphs  "
          f"({n_per_combo} per city×cost combo)")
    print(f"  Plain training set: {n_plain_train} graphs")

    # --- Geo model --- #
    print("\n  Building geo datasets...")
    geo_train, geo_val = _build_geo_train_val(
        n_nodes, n_per_combo, k, lkh_time_limit
    )
    print(f"  Training GEO model (node_dim={GEO_NODE_DIM}, edge_dim={GEO_EDGE_DIM})...")
    geo_model = TSPGNN(node_dim=GEO_NODE_DIM, edge_dim=GEO_EDGE_DIM, hidden=64, n_layers=4)
    geo_history = train(geo_model, geo_train, geo_val, epochs=epochs,
                        lr=1e-3, verbose=True, early_stopping_patience=8)

    # --- Plain model --- #
    print("\n  Building plain datasets...")
    plain_train, plain_val = _build_plain_train_val(
        n_nodes, n_plain_train, k, lkh_time_limit
    )
    print("  Training PLAIN model (node_dim=2, edge_dim=4)...")
    plain_model = TSPGNN(node_dim=2, edge_dim=4, hidden=64, n_layers=4)
    plain_history = train(plain_model, plain_train, plain_val, epochs=epochs,
                          lr=1e-3, verbose=True, early_stopping_patience=8)

    return geo_model, plain_model, geo_history, plain_history


# =========================================================================== #
# Part 3: Evaluate and compare
# =========================================================================== #

def _eval_on_graph(model, graph):
    model.eval()
    with torch.no_grad():
        logits = model(graph)
    tour = greedy_reconstruct(graph, logits)
    opt  = two_opt(graph["instance"], tour, max_iters=20)
    return opt


def evaluate_models(geo_model, plain_model, n_nodes, n_test, k, lkh_time_limit):
    """Test both models + LKH on each city × cost combo. Return results dict."""
    print("\nPart 3: evaluating on geo test instances...")
    results = defaultdict(list)   # key: (city, cost) -> list of gap rows

    for city_name, city_cfg in CITIES.items():
        for cost_name, cost in COST_CONFIGS.items():
            print(f"  {city_name} / {cost_name}  (n_test={n_test})")

            for i in range(n_test):
                inst = synthetic_city_instance(city_cfg, n_nodes,
                                               seed=200_000 + i, cost=cost)
                lkh_result = solve_geo_with_lkh(inst, time_limit=lkh_time_limit)
                lkh_len    = lkh_result.tour_length

                # Build geo graph (full features) for geo model
                geo_graph   = geo_instance_to_graph(inst, k=k)
                geo_tour    = _eval_on_graph(geo_model, geo_graph)
                geo_len     = inst.tour_length(geo_tour)

                # Build plain graph (coords + dist only) for plain model
                plain_graph = instance_to_graph(inst, k=k)
                plain_tour  = _eval_on_graph(plain_model, plain_graph)
                plain_len   = inst.tour_length(plain_tour)

                # NN+2opt baseline
                nn_tour = nearest_neighbor_tour(inst)
                nn_opt  = two_opt(inst, nn_tour, max_iters=20)
                nn_len  = inst.tour_length(nn_opt)

                results[(city_name, cost_name)].append({
                    "lkh":    lkh_len,
                    "geo":    geo_len,
                    "plain":  plain_len,
                    "nn2opt": nn_len,
                    "gap_geo":   geo_len   / lkh_len - 1,
                    "gap_plain": plain_len / lkh_len - 1,
                    "gap_nn":    nn_len    / lkh_len - 1,
                })

    return results


# =========================================================================== #
# Print results table
# =========================================================================== #

def print_results_table(results):
    print("\n" + "=" * 75)
    print(f"{'City':<12} {'Cost config':<14} {'NN+2opt':>9} {'Plain GNN':>10} {'Geo GNN':>9} {'Winner':>8}")
    print("=" * 75)

    city_avgs = defaultdict(lambda: defaultdict(list))

    for (city, cost), rows in sorted(results.items()):
        gap_nn    = np.mean([r["gap_nn"]    for r in rows]) * 100
        gap_plain = np.mean([r["gap_plain"] for r in rows]) * 100
        gap_geo   = np.mean([r["gap_geo"]   for r in rows]) * 100
        winner = "Geo GNN" if gap_geo < gap_plain else "Plain GNN"
        print(f"{city:<12} {cost:<14} {gap_nn:>8.1f}%  {gap_plain:>8.1f}%  {gap_geo:>7.1f}%  {winner:>8}")
        city_avgs[city]["nn"].append(gap_nn)
        city_avgs[city]["plain"].append(gap_plain)
        city_avgs[city]["geo"].append(gap_geo)

    print("-" * 75)
    for city, avgs in sorted(city_avgs.items()):
        print(f"{city:<12} {'AVG':<14} "
              f"{np.mean(avgs['nn']):>8.1f}%  "
              f"{np.mean(avgs['plain']):>8.1f}%  "
              f"{np.mean(avgs['geo']):>7.1f}%")
    print("=" * 75)


# =========================================================================== #
# Plot results
# =========================================================================== #

def plot_results(results, out_path="geo_model_comparison.png"):
    cities   = sorted(CITIES.keys())
    costs    = sorted(COST_CONFIGS.keys())
    n_cities = len(cities)

    fig, axes = plt.subplots(1, n_cities, figsize=(5 * n_cities, 5), sharey=True)
    if n_cities == 1:
        axes = [axes]

    x = np.arange(len(costs))
    w = 0.25

    for ax, city in zip(axes, cities):
        gaps_nn, gaps_plain, gaps_geo = [], [], []
        for cost in costs:
            rows = results.get((city, cost), [])
            if rows:
                gaps_nn.append(np.mean([r["gap_nn"]    for r in rows]) * 100)
                gaps_plain.append(np.mean([r["gap_plain"] for r in rows]) * 100)
                gaps_geo.append(np.mean([r["gap_geo"]   for r in rows]) * 100)
            else:
                gaps_nn.append(0); gaps_plain.append(0); gaps_geo.append(0)

        ax.bar(x - w, gaps_nn,    w, label="NN + 2-opt", color="C2", alpha=0.8)
        ax.bar(x,     gaps_plain, w, label="Plain GNN",  color="C1", alpha=0.8)
        ax.bar(x + w, gaps_geo,   w, label="Geo GNN",    color="C0", alpha=0.8)
        ax.set_xticks(x); ax.set_xticklabels(costs, rotation=25, ha="right", fontsize=8)
        ax.set_title(city); ax.set_xlabel("Cost config")
        if ax is axes[0]:
            ax.set_ylabel("% gap vs LKH (lower = better)")

    axes[0].legend(loc="upper left", fontsize=8)
    fig.suptitle("Model comparison: NN+2opt  vs  Plain GNN  vs  Geo GNN\n"
                 "(% gap vs LKH on geo test instances, lower = better)",
                 y=1.02)
    plt.tight_layout()
    plt.savefig(out_path, dpi=120, bbox_inches="tight")
    print(f"  Saved → {out_path}")
    plt.close()


def plot_loss_curves(geo_history, plain_history, out_path="geo_loss_curves.png"):
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for ax, history, title in [
        (axes[0], geo_history,   "GEO model (London+Manhattan+Paris, mixed costs)"),
        (axes[1], plain_history, "PLAIN model (random uniform TSP)"),
    ]:
        epochs = range(1, len(history.train_loss) + 1)
        ax.plot(epochs, history.train_loss, label="train loss")
        ax.plot(epochs, history.val_loss,   label="val loss")
        ax.set_xlabel("epoch"); ax.set_ylabel("BCE loss")
        ax.set_title(title, fontsize=9); ax.legend(fontsize=8)
    plt.tight_layout()
    plt.savefig(out_path, dpi=120)
    print(f"  Saved → {out_path}")
    plt.close()


# =========================================================================== #
# Main
# =========================================================================== #

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--n",             type=int, default=50,
                        help="Nodes per instance")
    parser.add_argument("--n-train",       type=int, default=25,
                        help="Training instances per city×cost combination")
    parser.add_argument("--n-test",        type=int, default=15,
                        help="Test instances per city×cost combination")
    parser.add_argument("--epochs",        type=int, default=30)
    parser.add_argument("--k",             type=int, default=10)
    parser.add_argument("--lkh-time-limit", type=float, default=3.0)
    parser.add_argument("--quick", action="store_true",
                        help="Fast smoke test: tiny data, few epochs")
    parser.add_argument("--no-plot", action="store_true")
    args = parser.parse_args()

    if args.quick:
        args.n_train = 4
        args.n_test  = 3
        args.epochs  = 3
        args.lkh_time_limit = 1.0

    # ---- Part 1: visualise ---- #
    visualise_cost_configs(LONDON, n=min(args.n, 30), seed=7)

    # ---- Part 2: train ---- #
    geo_model, plain_model, geo_hist, plain_hist = train_models(
        n_nodes=args.n,
        n_per_combo=args.n_train,
        epochs=args.epochs,
        k=args.k,
        lkh_time_limit=args.lkh_time_limit,
    )

    if not args.no_plot:
        plot_loss_curves(geo_hist, plain_hist)

    # ---- Part 3: evaluate ---- #
    results = evaluate_models(
        geo_model, plain_model,
        n_nodes=args.n,
        n_test=args.n_test,
        k=args.k,
        lkh_time_limit=args.lkh_time_limit,
    )

    print_results_table(results)

    if not args.no_plot:
        plot_results(results)

    print("\nDone.")


if __name__ == "__main__":
    main()