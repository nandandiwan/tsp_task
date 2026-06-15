"""
train_geo.py
============
Dedicated training pipeline for section 1f of ``final/tsp.ipynb``:

  • A **GEO** ``TSPGNN`` that sees the full 6-dim node features (lat, lon,
    POI type, priority, open hour, close hour) and 6-dim edge features
    (road distance, k-NN rank, dx, dy, road-factor vs Haversine, bearing).
  • A **PLAIN** ``TSPGNN`` of *identical* architecture (h=64, l=4) that
    sees only the 2-dim coords and 4-dim edge features used by the random
    uniform experiments — the apples-to-apples control.

Both models are trained on the **same pool of (city, cost) instances** —
the only thing that differs is the feature set. We sweep all three cities
in ``cities.py`` (London, Manhattan, Paris) crossed with the four cost
configs (distance, travel_time, priority, morning_rush), so each model
sees the full range of real-world cost structures.

Why a dedicated script?
-----------------------
The in-notebook 1f cell trains a tiny model in ~3 minutes; this script
trains a properly-sized one. Key differences:

  * **Parallel data generation.** LKH labelling is embarrassingly parallel
    across (city × cost) combos. ``multiprocessing.Pool(--n-workers)``
    cuts wall-time on the slow step from minutes to ~10s with 16 workers.
  * **Bigger dataset.** ``--n-per-combo`` defaults to 100 (12 combos × 100
    = 1200 train graphs) vs the notebook's 15, which is what causes the
    geo model to overfit in ``geo_comparison.png``.
  * **Stronger regularisation.** Adam optimiser with ``weight_decay`` and
    aggressive early stopping (``patience=5`` on val loss), with the best
    val-loss checkpoint restored at the end.

Artifacts written to ``tsp/models/``:
  * ``geo_gnn.pt``        — state_dict of the best Geo GNN checkpoint
  * ``plain_gnn.pt``      — state_dict of the best Plain GNN checkpoint
  * ``train_geo_meta.json`` — hyperparams, dataset sizes, per-epoch
                              train/val history for both models

Usage
-----
    python -m tsp.train_geo --n-workers 16
    python -m tsp.train_geo --n-workers 16 --n-per-combo 200 --epochs 50
"""

from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

from .cities import LONDON, MANHATTAN, PARIS
from .data import instance_to_graph, TSPGraphDataset
from .geo_data import (
    GEO_EDGE_DIM, GEO_NODE_DIM, GeoTSPDataset,
    geo_instance_to_graph, solve_geo_with_lkh,
)
from .geo_generator import (
    COST_DISTANCE, COST_MORNING_RUSH, COST_PRIORITY, COST_TRAVEL_TIME,
    synthetic_city_instance,
)
from .models.gnn_heatmap import TSPGNN
from .train import evaluate


CITIES = {"London": LONDON, "Manhattan": MANHATTAN, "Paris": PARIS}
COSTS  = {
    "distance":     COST_DISTANCE,
    "travel_time":  COST_TRAVEL_TIME,
    "priority":     COST_PRIORITY,
    "morning_rush": COST_MORNING_RUSH,
}

OUT_DIR    = Path(__file__).resolve().parent / "models"
GEO_PATH   = OUT_DIR / "geo_gnn.pt"
PLAIN_PATH = OUT_DIR / "plain_gnn.pt"
META_PATH  = OUT_DIR / "train_geo_meta.json"


# --------------------------------------------------------------------------- #
# Multiprocessing data generation
# --------------------------------------------------------------------------- #

def _gen_one(args):
    """Worker: generate (n) city instances + LKH ground-truth tours.

    Returns (city_name, cost_name, [(inst, tour), ...]).  Graph construction
    (which needs PyTorch) is deferred to the main process so workers stay
    lightweight.
    """
    city_name, cost_name, n, n_nodes, base_seed, lkh_time_limit = args
    city, cost = CITIES[city_name], COSTS[cost_name]
    items = []
    for i in range(n):
        inst = synthetic_city_instance(city, n_nodes, seed=base_seed + i, cost=cost)
        tour = solve_geo_with_lkh(inst, time_limit=lkh_time_limit).tour
        items.append((inst, tour))
    return city_name, cost_name, items


def _build_pool(n_per_combo, n_nodes, base_seed, lkh_time_limit, n_workers, tag):
    """Run dataset generation across all (city × cost) combos in parallel."""
    jobs = []
    for ci, cname in enumerate(CITIES):
        for xi, xname in enumerate(COSTS):
            # Stagger seeds so no two combos collide on the same instance.
            seed = base_seed + (ci * len(COSTS) + xi) * (n_per_combo + 1)
            jobs.append((cname, xname, n_per_combo, n_nodes, seed, lkh_time_limit))

    print(f"[{tag}] generating {len(jobs)} (city × cost) combos × "
          f"{n_per_combo} instances of n={n_nodes} with {n_workers} workers...")
    t0 = time.time()
    with mp.Pool(n_workers) as pool:
        results = pool.map(_gen_one, jobs)
    print(f"[{tag}] done in {time.time() - t0:.1f}s "
          f"({sum(len(r[2]) for r in results)} instances total)")
    return results


def _to_graph_sets(pool, k):
    """Turn the (inst, tour) pool into matching geo and plain graph datasets."""
    geo_graphs, plain_graphs = [], []
    for _, _, items in pool:
        for inst, tour in items:
            geo_graphs.append(geo_instance_to_graph(inst, tour, k=k))
            plain_graphs.append(instance_to_graph(inst, tour, k=k))
    return GeoTSPDataset(geo_graphs), TSPGraphDataset(plain_graphs)


# --------------------------------------------------------------------------- #
# Training loop (re-implemented locally so we can add weight_decay +
# best-checkpoint restoration without touching tsp/train.py).
# --------------------------------------------------------------------------- #

def _pos_weight(labels: torch.Tensor) -> torch.Tensor:
    n_pos = labels.sum().clamp(min=1)
    n_neg = (labels.numel() - n_pos).clamp(min=1)
    return n_neg / n_pos


def _fit(model, train_ds, val_ds, *, epochs, lr, weight_decay, patience, label):
    print(f"\n=== Training {label}  "
          f"(params={sum(p.numel() for p in model.parameters()):,}, "
          f"train={len(train_ds)}, val={len(val_ds)}) ===")
    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)

    best_val, best_state, stalled = float("inf"), None, 0
    history = []

    for ep in range(epochs):
        model.train()
        total = 0.0
        for g in train_ds:
            labels = g["edge_labels"]
            logits = model(g)
            loss = nn.functional.binary_cross_entropy_with_logits(
                logits, labels, pos_weight=_pos_weight(labels)
            )
            opt.zero_grad(); loss.backward(); opt.step()
            total += loss.item()
        train_loss = total / len(train_ds)

        val = evaluate(model, val_ds)
        history.append({"epoch": ep + 1,
                        "train_loss": train_loss,
                        "val_loss":   val["loss"],
                        "val_acc":    val["acc"],
                        "val_auc":    val["auc"]})
        print(f"  ep {ep + 1:3d}/{epochs}  "
              f"train={train_loss:.4f}  val={val['loss']:.4f}  "
              f"acc={val['acc']:.3f}  auc={val['auc']:.3f}")

        if val["loss"] < best_val - 1e-5:
            best_val = val["loss"]
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
            stalled = 0
        else:
            stalled += 1
            if stalled >= patience:
                print(f"  early stop at ep {ep + 1}  (best val {best_val:.4f})")
                break

    assert best_state is not None
    model.load_state_dict(best_state)
    return history, best_val


# --------------------------------------------------------------------------- #
# Main
# --------------------------------------------------------------------------- #

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--n-workers",        type=int,   default=16)
    p.add_argument("--n-per-combo",      type=int,   default=100,
                   help="Training instances per (city × cost) combo (12 combos total)")
    p.add_argument("--n-val-per-combo",  type=int,   default=20)
    p.add_argument("--n-nodes",          type=int,   default=30)
    p.add_argument("--k",                type=int,   default=10)
    p.add_argument("--epochs",           type=int,   default=40)
    p.add_argument("--lr",               type=float, default=1e-3)
    p.add_argument("--weight-decay",     type=float, default=1e-4)
    p.add_argument("--patience",         type=int,   default=5)
    p.add_argument("--lkh-time-limit",   type=float, default=2.0)
    p.add_argument("--seed",             type=int,   default=0)
    args = p.parse_args()

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(1)
    torch.manual_seed(args.seed); np.random.seed(args.seed)

    # ---- 1. Parallel dataset generation ---- #
    train_pool = _build_pool(args.n_per_combo,     args.n_nodes,
                             base_seed=0,           lkh_time_limit=args.lkh_time_limit,
                             n_workers=args.n_workers, tag="train")
    val_pool   = _build_pool(args.n_val_per_combo, args.n_nodes,
                             base_seed=900_000,     lkh_time_limit=args.lkh_time_limit,
                             n_workers=args.n_workers, tag="val  ")

    geo_train, plain_train = _to_graph_sets(train_pool, args.k)
    geo_val,   plain_val   = _to_graph_sets(val_pool,   args.k)
    print(f"\nGraph counts:  train={len(geo_train)}  val={len(geo_val)}")

    # ---- 2. Model construction (identical h/n_layers, different in_dims) ---- #
    geo_model   = TSPGNN(node_dim=GEO_NODE_DIM, edge_dim=GEO_EDGE_DIM,
                         hidden=64, n_layers=4)
    plain_model = TSPGNN(node_dim=2,            edge_dim=4,
                         hidden=64, n_layers=4)
    n_params_geo   = sum(p.numel() for p in geo_model.parameters())
    n_params_plain = sum(p.numel() for p in plain_model.parameters())
    print(f"Param counts:  geo={n_params_geo:,}  plain={n_params_plain:,}  "
          f"(difference {n_params_geo - n_params_plain} = extra input-projection weights)")

    # ---- 3. Train both, restoring best-val checkpoint each ---- #
    geo_hist,   geo_best   = _fit(geo_model,   geo_train,   geo_val,
                                   epochs=args.epochs, lr=args.lr,
                                   weight_decay=args.weight_decay,
                                   patience=args.patience, label="Geo GNN")
    plain_hist, plain_best = _fit(plain_model, plain_train, plain_val,
                                   epochs=args.epochs, lr=args.lr,
                                   weight_decay=args.weight_decay,
                                   patience=args.patience, label="Plain GNN")

    # ---- 4. Persist artifacts ---- #
    torch.save(geo_model.state_dict(),   GEO_PATH)
    torch.save(plain_model.state_dict(), PLAIN_PATH)
    META_PATH.write_text(json.dumps({
        "args":            vars(args),
        "n_train_graphs":  len(geo_train),
        "n_val_graphs":    len(geo_val),
        "n_params_geo":    n_params_geo,
        "n_params_plain":  n_params_plain,
        "geo_best_val":    geo_best,
        "plain_best_val":  plain_best,
        "geo_history":     geo_hist,
        "plain_history":   plain_hist,
        "cities":          list(CITIES.keys()),
        "costs":           list(COSTS.keys()),
    }, indent=2, default=str))
    print(f"\nWrote:")
    for path in (GEO_PATH, PLAIN_PATH, META_PATH):
        print(f"  {path}  ({path.stat().st_size / 1024:.1f} KiB)")
    print(f"\nGeo best val loss   : {geo_best:.4f}")
    print(f"Plain best val loss : {plain_best:.4f}")


if __name__ == "__main__":
    main()
