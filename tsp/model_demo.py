"""
model_demo.py
=============
End-to-end demo for the edge-classification models:

  1. Generate a labeled training/validation set (random TSPs + LKH tours).
  2. Train `EdgeMLP` and `TSPGNN` on it.
  3. Evaluate edge-prediction accuracy/AUC.
  4. Reconstruct tours from the predicted heatmaps and compare tour
     length against Nearest Neighbor, NN+2-opt, and LKH.

Each section corresponds to a notebook cell.
"""

from __future__ import annotations

import time

import numpy as np
import torch

from .baselines import nearest_neighbor_tour, two_opt
from .data import generate_labeled_dataset, instance_to_graph
from .generator import random_uniform_instance
from .lkh_solver import solve_with_lkh
from .models.edge_mlp import EdgeMLP
from .models.gnn_heatmap import TSPGNN
from .reconstruct import greedy_reconstruct
from .train import evaluate, train


def build_datasets(n_train=200, n_val=40, n_nodes=50, k=10, lkh_time_limit=2.0):
    print(f"Generating {n_train} training instances (n={n_nodes})...")
    train_set = generate_labeled_dataset(
        n_instances=n_train, n_nodes=n_nodes, k=k, base_seed=0,
        lkh_time_limit=lkh_time_limit, verbose=True,
    )
    print(f"Generating {n_val} validation instances...")
    val_set = generate_labeled_dataset(
        n_instances=n_val, n_nodes=n_nodes, k=k, base_seed=10_000,
        lkh_time_limit=lkh_time_limit, verbose=False,
    )
    return train_set, val_set


def evaluate_reconstruction(model, dataset, label=""):
    """Reconstruct tours from a model's heatmap, optionally 2-opt them,
    and report the average gap vs LKH."""
    model.eval()
    gaps, gaps_2opt = [], []
    with torch.no_grad():
        for graph in dataset:
            inst = graph["instance"]
            logits = model(graph)
            tour = greedy_reconstruct(graph, logits)
            length = inst.tour_length(tour)

            lkh_result = solve_with_lkh(inst, runs=1, seed=1, time_limit=2.0)
            lkh_len = lkh_result.tour_length

            gaps.append(length / lkh_len - 1)

            opt_tour = two_opt(inst, tour, max_iters=20)
            gaps_2opt.append(inst.tour_length(opt_tour) / lkh_len - 1)

    print(f"{label}: heatmap-tour gap vs LKH = {np.mean(gaps) * 100:5.2f}%  "
          f"(+2-opt: {np.mean(gaps_2opt) * 100:5.2f}%)")


def baseline_gaps(dataset):
    gaps_nn, gaps_2opt = [], []
    for graph in dataset:
        inst = graph["instance"]
        lkh_result = solve_with_lkh(inst, runs=1, seed=1, time_limit=2.0)
        lkh_len = lkh_result.tour_length

        nn_tour = nearest_neighbor_tour(inst)
        gaps_nn.append(inst.tour_length(nn_tour) / lkh_len - 1)

        opt_tour = two_opt(inst, nn_tour, max_iters=20)
        gaps_2opt.append(inst.tour_length(opt_tour) / lkh_len - 1)

    print(f"Nearest Neighbor: gap vs LKH = {np.mean(gaps_nn) * 100:5.2f}%")
    print(f"NN + 2-opt:       gap vs LKH = {np.mean(gaps_2opt) * 100:5.2f}%")


if __name__ == "__main__":
    torch.manual_seed(0)

    N_NODES = 50
    K = 10

    train_set, val_set = build_datasets(n_train=200, n_val=40, n_nodes=N_NODES, k=K)

    # # --- EdgeMLP --- #
    # print("\n=== Training EdgeMLP ===")
    # mlp = EdgeMLP(in_dim=4, hidden=64, n_layers=2)
    # train(mlp, train_set, val_set, epochs=15, lr=1e-3)

    # --- TSPGNN --- #
    print("\n=== Training TSPGNN ===")
    gnn = TSPGNN(node_dim=2, edge_dim=4, hidden=64, n_layers=4)
    train(gnn, train_set, val_set, epochs=15, lr=1e-3)

    # --- Reconstruction quality vs LKH --- #
    print("\n=== Tour quality on validation set (n=%d) ===" % N_NODES)
    baseline_gaps(val_set)
    # evaluate_reconstruction(mlp, val_set, label="EdgeMLP heatmap")
    evaluate_reconstruction(gnn, val_set, label="TSPGNN heatmap")

    # --- Generalization check: bigger instances --- #
    print("\n=== Generalization to n=200 (zero-shot) ===")
    big_set = generate_labeled_dataset(n_instances=10, n_nodes=200, k=K, base_seed=99_999, lkh_time_limit=5.0)
    baseline_gaps(big_set)
    # evaluate_reconstruction(mlp, big_set, label="EdgeMLP heatmap")
    evaluate_reconstruction(gnn, big_set, label="TSPGNN heatmap")
