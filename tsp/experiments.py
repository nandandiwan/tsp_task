"""
experiments.py
==============
Comprehensive sweep over six trends:

  A. k vs quality          — does a larger candidate graph fix the n=200 wall?
  B. Data volume vs quality — diminishing returns on training instances?
  C. k × instance size     — is bigger k specifically a large-scale fix?
  D. Full capacity grid     — hidden/depth with properly-sized training data
  E. Width vs depth         — fixed parameter budget, vary shape
  F. Generalization         — every trained model tested on all test sizes

Each config is tagged with `experiment_group` so you can filter in analysis.
Configs that appear in multiple groups are deduplicated — they run once and
get tagged with all groups they belong to (comma-separated).

New columns vs old experiments.py
----------------------------------
  k                  — candidate graph size used for this config's datasets
  n_train_instances  — number of training graphs
  experiment_group   — which trend(s) this config was designed to measure
  actual_epochs      — epoch at which training stopped (early stopping or max)

Usage
-----
    python -m tsp.experiments --n-workers 16 --track-gradients
"""

from __future__ import annotations

import argparse
import csv
import itertools
import multiprocessing as mp
import pickle
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

from .baselines import two_opt
from .data import generate_labeled_dataset
from .models.gnn_heatmap import TSPGNN
from .reconstruct import greedy_reconstruct
from .train import train


# --------------------------------------------------------------------------- #
# Output paths
# --------------------------------------------------------------------------- #

CACHE_DIR   = Path(__file__).resolve().parent.parent / "experiment_cache"
RESULTS_CSV   = Path(__file__).resolve().parent.parent / "experiment_results.csv"
HISTORY_CSV   = Path(__file__).resolve().parent.parent / "experiment_history.csv"
GRADIENTS_CSV = Path(__file__).resolve().parent.parent / "experiment_gradients.csv"

TEST_SIZES = [20, 50, 100, 200]   # every model is evaluated on all of these


# --------------------------------------------------------------------------- #
# Experiment group definitions
# Each returns a list of (train_n, hidden, n_layers, k, n_instances) tuples.
# --------------------------------------------------------------------------- #

def _group_A():
    """k vs quality. Fix best model (h=64, l=4, n=500), sweep k and train size."""
    return [
        (train_n, 64, 4, k, 500)
        for train_n in [20, 50, 100, 200]
        for k in [5, 10, 15, 20]
    ]

def _group_B():
    """Data volume. Fix best model (h=64, l=4, k=10), sweep n_instances."""
    return [
        (train_n, 64, 4, 10, n_inst)
        for train_n in [20, 50, 100, 200]
        for n_inst in [200, 500, 1000]
    ]

def _group_C():
    """k × instance size interaction. Fix model (h=64, l=4, n=500),
    larger k on medium/large instances only."""
    return [
        (train_n, 64, 4, k, 500)
        for train_n in [50, 100, 200]
        for k in [10, 15, 20]
    ]

def _group_D():
    """Full capacity grid with proper training data (n=500, k=10)."""
    return [
        (train_n, hidden, n_layers, 10, 500)
        for train_n   in [20, 50, 100, 200]
        for hidden    in [32, 64, 128]
        for n_layers  in [2, 4, 6]
    ]

def _group_E():
    """Width vs depth at fixed ~parameter budget.
    (h=32,l=6) ≈ (h=64,l=4) ≈ (h=128,l=2) in param count.
    All train sizes, k=10, n=500."""
    iso_configs = [(32, 6), (64, 4), (128, 2)]
    return [
        (train_n, hidden, n_layers, 10, 500)
        for train_n in [20, 50, 100, 200]
        for (hidden, n_layers) in iso_configs
    ]


def build_config_list(seeds: int, lkh_time_limit: float, epochs: int,
                      n_val: int, n_test: int, patience,
                      track_gradients: bool):
    """Merge all groups, deduplicate, tag each config with its group(s)."""
    groups = {
        "A_k_vs_quality":         _group_A(),
        "B_data_volume":          _group_B(),
        "C_k_x_instance_size":    _group_C(),
        "D_capacity_grid":        _group_D(),
        "E_width_vs_depth":       _group_E(),
    }

    # Map (train_n, hidden, n_layers, k, n_inst) -> set of group names
    param_to_groups: dict = defaultdict(set)
    for group_name, param_list in groups.items():
        for params in param_list:
            param_to_groups[params].add(group_name)

    configs = []
    for (train_n, hidden, n_layers, k, n_inst), group_names in param_to_groups.items():
        group_str = ",".join(sorted(group_names))
        for seed in range(seeds):
            configs.append({
                "train_n_nodes":         train_n,
                "hidden":                hidden,
                "n_layers":              n_layers,
                "k":                     k,
                "n_train_instances":     n_inst,
                "n_val_instances":       n_val,
                "n_test_instances":      n_test,
                "test_sizes":            TEST_SIZES,
                "epochs":                epochs,
                "lkh_time_limit":        lkh_time_limit,
                "seed":                  seed,
                "track_gradients":       track_gradients,
                "early_stopping_patience": patience,
                "experiment_group":      group_str,
            })
    return configs


# --------------------------------------------------------------------------- #
# Dataset caching  (now keyed on k too)
# --------------------------------------------------------------------------- #

def _cache_path(n_nodes: int, n_instances: int, k: int,
                seed_offset: int, tag: str) -> Path:
    return CACHE_DIR / f"{tag}_n{n_nodes}_m{n_instances}_k{k}_s{seed_offset}.pkl"


def get_or_build_dataset(n_nodes, n_instances, k, seed_offset, tag, lkh_time_limit):
    path = _cache_path(n_nodes, n_instances, k, seed_offset, tag)
    if path.exists():
        with open(path, "rb") as f:
            return pickle.load(f)

    ds = generate_labeled_dataset(
        n_instances=n_instances, n_nodes=n_nodes, k=k,
        base_seed=seed_offset, lkh_time_limit=lkh_time_limit, verbose=False,
    )
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    with open(path, "wb") as f:
        pickle.dump(ds, f)
    return ds


# --------------------------------------------------------------------------- #
# Evaluation
# --------------------------------------------------------------------------- #

def reconstruction_gap(model, dataset):
    model.eval()
    gaps_heatmap, gaps_heatmap_2opt = [], []
    with torch.no_grad():
        for graph in dataset:
            inst  = graph["instance"]
            lkh_len = inst.tour_length(graph["tour"])

            logits = model(graph)
            tour   = greedy_reconstruct(graph, logits)
            gaps_heatmap.append(inst.tour_length(tour) / lkh_len - 1)

            opt_tour = two_opt(inst, tour, max_iters=20)
            gaps_heatmap_2opt.append(inst.tour_length(opt_tour) / lkh_len - 1)

    return float(np.mean(gaps_heatmap)), float(np.mean(gaps_heatmap_2opt))


# --------------------------------------------------------------------------- #
# One config
# --------------------------------------------------------------------------- #

def run_config(config: dict) -> dict:
    torch.set_num_threads(1)
    torch.manual_seed(config["seed"])

    train_n  = config["train_n_nodes"]
    hidden   = config["hidden"]
    n_layers = config["n_layers"]
    k        = config["k"]
    n_inst   = config["n_train_instances"]

    train_set = get_or_build_dataset(
        train_n, n_inst, k, seed_offset=0, tag="train",
        lkh_time_limit=config["lkh_time_limit"],
    )
    val_set = get_or_build_dataset(
        train_n, config["n_val_instances"], k, seed_offset=100_000, tag="val",
        lkh_time_limit=config["lkh_time_limit"],
    )

    model = TSPGNN(node_dim=2, edge_dim=4, hidden=hidden, n_layers=n_layers)

    t0 = time.time()
    history = train(
        model, train_set, val_set,
        epochs=config["epochs"], lr=1e-3, verbose=False,
        track_gradients=config["track_gradients"],
        early_stopping_patience=config["early_stopping_patience"],
    )
    train_time_s = time.time() - t0

    actual_epochs = len(history.train_loss)
    n_params      = sum(p.numel() for p in model.parameters())
    config_id = (
        f"train{train_n}_h{hidden}_l{n_layers}"
        f"_k{k}_n{n_inst}_seed{config['seed']}"
    )

    # --- history rows --- #
    history_rows = []
    for ep in range(actual_epochs):
        history_rows.append({
            "config_id":       config_id,
            "experiment_group": config["experiment_group"],
            "train_n_nodes":   train_n,
            "hidden":          hidden,
            "n_layers":        n_layers,
            "k":               k,
            "n_train_instances": n_inst,
            "seed":            config["seed"],
            "epoch":           ep + 1,
            "train_loss":      history.train_loss[ep],
            "val_loss":        history.val_loss[ep],
            "val_acc":         history.val_acc[ep],
            "val_auc":         history.val_auc[ep],
        })

    # --- gradient rows --- #
    gradient_rows = []
    if config["track_gradients"]:
        for param_name, norms in history.grad_norms.items():
            for ep, norm in enumerate(norms):
                gradient_rows.append({
                    "config_id":       config_id,
                    "experiment_group": config["experiment_group"],
                    "train_n_nodes":   train_n,
                    "hidden":          hidden,
                    "n_layers":        n_layers,
                    "k":               k,
                    "n_train_instances": n_inst,
                    "seed":            config["seed"],
                    "epoch":           ep + 1,
                    "param_name":      param_name,
                    "grad_norm":       norm,
                })

    # --- result rows (one per test size) --- #
    result_rows = []
    for test_n in config["test_sizes"]:
        # Use the same k for test datasets as train (so the candidate graph
        # structure matches what the model was trained on)
        test_set = get_or_build_dataset(
            test_n, config["n_test_instances"], k,
            seed_offset=999_000 + test_n, tag="test",
            lkh_time_limit=config["lkh_time_limit"],
        )
        gap_heatmap, gap_heatmap_2opt = reconstruction_gap(model, test_set)

        result_rows.append({
            "config_id":          config_id,
            "experiment_group":   config["experiment_group"],
            "train_n_nodes":      train_n,
            "test_n_nodes":       test_n,
            "same_size":          int(train_n == test_n),
            "hidden":             hidden,
            "n_layers":           n_layers,
            "k":                  k,
            "n_params":           n_params,
            "n_train_instances":  n_inst,
            "actual_epochs":      actual_epochs,
            "train_time_s":       train_time_s,
            "final_train_loss":   history.train_loss[-1],
            "final_val_loss":     history.val_loss[-1],
            "final_val_acc":      history.val_acc[-1],
            "final_val_auc":      history.val_auc[-1],
            "gap_heatmap":        gap_heatmap,
            "gap_heatmap_2opt":   gap_heatmap_2opt,
            "seed":               config["seed"],
        })

    return {"results": result_rows, "history": history_rows, "gradients": gradient_rows}


# --------------------------------------------------------------------------- #
# Main
# --------------------------------------------------------------------------- #

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--n-workers",   type=int,   default=16)
    parser.add_argument("--n-val-instances",  type=int, default=30)
    parser.add_argument("--n-test-instances", type=int, default=30)
    parser.add_argument("--epochs",      type=int,   default=60)
    parser.add_argument("--lkh-time-limit", type=float, default=3.0)
    parser.add_argument("--seeds",       type=int,   default=1)
    parser.add_argument("--track-gradients", action="store_true")
    parser.add_argument("--early-stopping-patience", type=int, default=10)
    args = parser.parse_args()

    patience = args.early_stopping_patience or None
    configs  = build_config_list(
        seeds=args.seeds,
        lkh_time_limit=args.lkh_time_limit,
        epochs=args.epochs,
        n_val=args.n_val_instances,
        n_test=args.n_test_instances,
        patience=patience,
        track_gradients=args.track_gradients,
    )

    print(f"{len(configs)} unique configs, "
          f"{len(configs) * len(TEST_SIZES)} result rows expected.")

    # --- Pre-build all datasets sequentially (avoids cache races) --- #
    print("Pre-building / loading cached datasets...")
    needed = set()
    for c in configs:
        needed.add((c["train_n_nodes"], c["n_train_instances"], c["k"], 0,        "train"))
        needed.add((c["train_n_nodes"], c["n_val_instances"],   c["k"], 100_000,   "val"))
    for test_n in TEST_SIZES:
        # collect all k values used by any config
        ks_used = {c["k"] for c in configs}
        for k in ks_used:
            needed.add((test_n, args.n_test_instances, k, 999_000 + test_n, "test"))

    for (n_nodes, n_inst, k, seed_off, tag) in sorted(needed):
        print(f"  {tag:5s}  n={n_nodes:3d}  m={n_inst:4d}  k={k:2d}")
        get_or_build_dataset(n_nodes, n_inst, k, seed_off, tag, args.lkh_time_limit)
    print("Datasets ready.\n")

    # --- Parallel training --- #
    results_writer = history_writer = gradients_writer = None
    t_start = time.time()

    with open(RESULTS_CSV,   "w", newline="") as f_res, \
         open(HISTORY_CSV,   "w", newline="") as f_his, \
         open(GRADIENTS_CSV, "w", newline="") as f_grd:

        with mp.Pool(args.n_workers) as pool:
            for i, out in enumerate(pool.imap_unordered(run_config, configs)):
                for row in out["results"]:
                    if results_writer is None:
                        results_writer = csv.DictWriter(f_res, fieldnames=list(row.keys()))
                        results_writer.writeheader()
                    results_writer.writerow(row)
                for row in out["history"]:
                    if history_writer is None:
                        history_writer = csv.DictWriter(f_his, fieldnames=list(row.keys()))
                        history_writer.writeheader()
                    history_writer.writerow(row)
                for row in out["gradients"]:
                    if gradients_writer is None:
                        gradients_writer = csv.DictWriter(f_grd, fieldnames=list(row.keys()))
                        gradients_writer.writeheader()
                    gradients_writer.writerow(row)
                f_res.flush(); f_his.flush(); f_grd.flush()
                elapsed = time.time() - t_start
                print(f"[{i+1:3d}/{len(configs)}]  elapsed {elapsed:.0f}s")

    print(f"\nResults  -> {RESULTS_CSV}")
    print(f"History  -> {HISTORY_CSV}")
    if args.track_gradients:
        print(f"Gradients-> {GRADIENTS_CSV}")


if __name__ == "__main__":
    main()