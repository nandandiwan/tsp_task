"""
train_wildfire_gnn.py
=====================
Train a wildfire-aware ``TSPGNN`` (Phase B of the wildfire pipeline).

Pipeline
--------
1. Generate ``--n-train`` + ``--n-val`` random ``WildfireInstance``s
   with sizes drawn uniformly from ``[--n-min, --n-max]``.
2. Label each instance with an oracle-proxy tour via
   ``multi_restart_strong(n_restarts=--oracle-restarts)``.
   Multiprocessing pool (``--n-workers``) parallelises this step,
   which is what dominates wall-time.
3. Convert each (instance, tour) pair into the 4-dim-node /
   7-dim-edge graph dict from ``wildfire_data.py``.
4. Train ``TSPGNN(node_dim=4, edge_dim=7, hidden=64, n_layers=4)``
   with Adam + weight_decay + best-val-checkpoint early stopping.
5. Save weights and metadata to ``tsp/models/wildfire_gnn.pt`` /
   ``wildfire_gnn_meta.json``.

Why this script instead of bolting onto ``train_geo.py``?
---------------------------------------------------------
* Wildfire instances mix multiple ``n`` values, so we can't reuse
  ``train_geo``'s fixed-size dataset code.
* The oracle is the slow strong-heuristic proxy (``multi_restart_strong``),
  not LKH. That gives different parallelism trade-offs — each oracle
  call already runs ``n_restarts`` NN+polish sweeps, so a single
  instance can saturate one core well.

Usage
-----
    python -u -m tsp.train_wildfire_gnn \\
        --n-train 800 --n-val 100 \\
        --n-min 500 --n-max 1000 \\
        --oracle-restarts 16 --n-workers 16 \\
        --epochs 40 --patience 6 | tee /tmp/train_wildfire.log
"""

from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import pickle
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

from .models.gnn_heatmap import TSPGNN
from .train          import evaluate
from .wildfire_baselines import (
    multi_restart_strong, nn_smoke_weighted, nl_2opt_smoke_weighted,
)
from .wildfire_data       import (
    WILDFIRE_EDGE_DIM, WILDFIRE_NODE_DIM,
    WildfireGraphDataset, wildfire_instance_to_graph,
)
from .wildfire_generator  import generate_wildfire_complex


# Paths
REPO_ROOT  = Path(__file__).resolve().parents[1]
MODELS_DIR = Path(__file__).resolve().parent / "models"
CACHE_DIR  = REPO_ROOT / "final" / "nb_cache"

MODEL_PATH = MODELS_DIR / "wildfire_gnn.pt"
META_PATH  = MODELS_DIR / "wildfire_gnn_meta.json"


# --------------------------------------------------------------------------- #
# Multiprocessing data generation
# --------------------------------------------------------------------------- #

def _gen_one(args):
    """Worker: build one (instance, oracle-tour) pair.

    Returns the pickled instance + tour so the main process can do
    graph conversion (which avoids shipping torch tensors across
    process boundaries unnecessarily).
    """
    idx, n, seed, oracle_restarts = args
    inst = generate_wildfire_complex(n=n, seed=seed)
    tour, info = multi_restart_strong(
        inst, n_restarts=oracle_restarts,
        seed=seed + 1_000_000,
        verbose=False,
    )
    return idx, inst, tour, info["best_cost"]


def _generate_pool(n_instances, n_min, n_max, oracle_restarts,
                   n_workers, base_seed, tag):
    """Generate a pool of (instance, oracle tour) pairs in parallel."""
    rng = np.random.default_rng(base_seed)
    jobs = []
    for i in range(n_instances):
        n_i = int(rng.integers(n_min, n_max + 1))
        jobs.append((i, n_i, int(base_seed + 1 + i), oracle_restarts))

    print(f"[{tag}] generating {n_instances} instances "
          f"(n ∈ [{n_min},{n_max}], oracle restarts={oracle_restarts}) "
          f"with {n_workers} workers ...")
    t0 = time.time()
    with mp.Pool(n_workers) as pool:
        results = list(pool.imap_unordered(_gen_one, jobs, chunksize=2))
    results.sort(key=lambda r: r[0])
    dt = time.time() - t0
    sizes = [r[1].n for r in results]
    print(f"[{tag}] done in {dt:.1f}s "
          f"(sizes mean={np.mean(sizes):.0f}, "
          f"min={min(sizes)}, max={max(sizes)})")
    return [(inst, tour) for _, inst, tour, _ in results]


def _to_graphs(pool, k):
    """Convert pool to a WildfireGraphDataset."""
    graphs = [wildfire_instance_to_graph(inst, tour, k=k)
              for inst, tour in pool]
    return WildfireGraphDataset(graphs)


# --------------------------------------------------------------------------- #
# Local training loop (with weight_decay + best-val restore)
# --------------------------------------------------------------------------- #

def _pos_weight(labels):
    n_pos = labels.sum().clamp(min=1)
    n_neg = (labels.numel() - n_pos).clamp(min=1)
    return n_neg / n_pos


def _fit(model, train_ds, val_ds, *, epochs, lr, weight_decay, patience):
    print(f"\n=== Training Wildfire GNN  "
          f"(params={sum(p.numel() for p in model.parameters()):,}, "
          f"train={len(train_ds)}, val={len(val_ds)}) ===")
    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
    best_val, best_state, stalled = float("inf"), None, 0
    history = []

    for ep in range(epochs):
        model.train()
        total = 0.0
        # Shuffle each epoch — important because the dataset is sorted by
        # generation order (mixed n) and SGD wants randomness.
        order = np.random.permutation(len(train_ds))
        for idx in order:
            g = train_ds[int(idx)]
            labels = g["edge_labels"]
            logits = model(g)
            loss = nn.functional.binary_cross_entropy_with_logits(
                logits, labels, pos_weight=_pos_weight(labels))
            opt.zero_grad(); loss.backward(); opt.step()
            total += loss.item()
        train_loss = total / len(train_ds)

        val = evaluate(model, val_ds)
        history.append({"epoch": ep + 1,
                        "train_loss": train_loss,
                        "val_loss":   val["loss"],
                        "val_acc":    val["acc"],
                        "val_auc":    val["auc"]})
        print(f"  ep {ep+1:3d}/{epochs}  "
              f"train={train_loss:.4f}  val={val['loss']:.4f}  "
              f"acc={val['acc']:.3f}  auc={val['auc']:.3f}")

        if val["loss"] < best_val - 1e-5:
            best_val   = val["loss"]
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
            stalled    = 0
        else:
            stalled += 1
            if stalled >= patience:
                print(f"  early stop at ep {ep+1} (best val {best_val:.4f})")
                break

    assert best_state is not None
    model.load_state_dict(best_state)
    return history, best_val


# --------------------------------------------------------------------------- #
# Downstream-quality eval — exercises the full GNN → tour pipeline
# --------------------------------------------------------------------------- #

def _gnn_construct_tour(model, inst, k):
    """Run the GNN, then build a Hamiltonian cycle from the edge-probability
    heatmap using greedy edge insertion (the same algorithm as
    ``tsp.reconstruct.greedy_reconstruct``, adapted for the
    coords-only ``WildfireInstance`` and smoke-weighted stitching).

    Why edge insertion instead of "pick highest-prob unvisited neighbour":
    the latter is myopic — it can't see that a high-prob early edge
    might leave a low-prob node stranded later. Edge insertion picks
    a global edge ordering and only commits an edge if it doesn't
    violate degree or close a sub-cycle. It uses the GNN's *global*
    confidence pattern rather than only the locally highest neighbour
    of the current node.
    """
    g = wildfire_instance_to_graph(inst, tour=None, k=k)
    model.eval()
    with torch.no_grad():
        logits = model(g)
        probs  = torch.sigmoid(logits).cpu().numpy()

    n          = inst.n
    edge_index = g["edge_index"].cpu().numpy()

    # --- Pass 1: greedily add high-probability candidate edges --- #
    adj      = [[] for _ in range(n)]
    degree   = np.zeros(n, dtype=int)
    parent   = list(range(n))
    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]; x = parent[x]
        return x
    edges_added = 0
    for e in np.argsort(-probs):
        i, j = int(edge_index[0, e]), int(edge_index[1, e])
        if i == j or degree[i] >= 2 or degree[j] >= 2:
            continue
        ri, rj = find(i), find(j)
        if ri == rj and edges_added < n - 1:
            continue
        adj[i].append(j); adj[j].append(i)
        degree[i] += 1;   degree[j] += 1
        if ri != rj:
            parent[ri] = rj
        edges_added += 1
        if edges_added == n:
            break

    # --- Pass 2: stitch loose ends by smoke-weighted distance ---
    # (For wildfire we use the same cost the polish optimises — keeping
    #  the construction in agreement with the downstream objective.)
    while edges_added < n:
        endpoints = [v for v in range(n) if degree[v] < 2]
        best = None
        for a_idx, a in enumerate(endpoints):
            for b in endpoints[a_idx + 1:]:
                if degree[a] >= 2 or degree[b] >= 2:
                    continue
                ra, rb = find(a), find(b)
                if ra == rb and edges_added < n - 1:
                    continue
                d = float(inst.smoke_weighted_dist(a, b))
                if best is None or d < best[0]:
                    best = (d, a, b)
        if best is None:
            break
        _, a, b = best
        adj[a].append(b); adj[b].append(a)
        degree[a] += 1;   degree[b] += 1
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[ra] = rb
        edges_added += 1

    # --- Walk adjacency list into a visit order, starting from highest priority ---
    start = int(np.argmax(inst.priority))
    tour    = [start]
    visited = {start}
    prev, cur = -1, start
    while len(tour) < n:
        nxt = None
        for v in adj[cur]:
            if v != prev and v not in visited:
                nxt = v; break
        if nxt is None:
            remaining = [v for v in range(n) if v not in visited]
            if not remaining:
                break
            nxt = remaining[0]
        tour.append(nxt); visited.add(nxt)
        prev, cur = cur, nxt
    return np.asarray(tour, dtype=np.int64)


def _downstream_eval(model, k, sizes, seeds, oracle_restarts):
    """Compare GNN construction + polish against NN+polish across sizes/seeds.

    Reports mean % gap of each method vs the oracle. Negative gap
    means the method *beats* the oracle proxy.
    """
    rows = []
    for n in sizes:
        for seed in seeds:
            inst = generate_wildfire_complex(n=n, seed=seed)

            # Oracle proxy.
            oracle, _ = multi_restart_strong(
                inst, n_restarts=oracle_restarts, seed=seed)
            c_or = inst.tour_cost(oracle)

            # GNN + polish.
            t = _gnn_construct_tour(model, inst, k=k)
            t, _ = nl_2opt_smoke_weighted(inst, t)
            c_ml = inst.tour_cost(t)

            # NN smoke + polish (the baseline we want to beat).
            t = nn_smoke_weighted(inst)
            t, _ = nl_2opt_smoke_weighted(inst, t)
            c_nn = inst.tour_cost(t)

            rows.append({
                "n":      n, "seed": seed,
                "oracle": c_or,
                "ml":     c_ml, "ml_gap_pct":  100 * (c_ml - c_or) / c_or,
                "nn":     c_nn, "nn_gap_pct":  100 * (c_nn - c_or) / c_or,
            })
            print(f"  eval n={n} seed={seed}  "
                  f"oracle={c_or:7.1f}  ml={c_ml:7.1f} "
                  f"({100*(c_ml-c_or)/c_or:+5.2f}%)  "
                  f"nn={c_nn:7.1f} ({100*(c_nn-c_or)/c_or:+5.2f}%)")
    return rows


# --------------------------------------------------------------------------- #
# Main
# --------------------------------------------------------------------------- #

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--n-train",          type=int,   default=800)
    p.add_argument("--n-val",            type=int,   default=100)
    p.add_argument("--n-min",            type=int,   default=500)
    p.add_argument("--n-max",            type=int,   default=1000)
    p.add_argument("--k",                type=int,   default=20)
    p.add_argument("--oracle-restarts",  type=int,   default=16)
    p.add_argument("--n-workers",        type=int,   default=16)
    p.add_argument("--num-threads",      type=int,   default=32,
                   help="Threads for torch intra-op (BLAS) pool during "
                        "training. Default 32 \u2014 a sweet spot on the "
                        "112-core machine without saturating the chip.")
    p.add_argument("--epochs",           type=int,   default=40)
    p.add_argument("--lr",               type=float, default=1e-3)
    p.add_argument("--weight-decay",     type=float, default=1e-4)
    p.add_argument("--patience",         type=int,   default=6)
    p.add_argument("--hidden",           type=int,   default=64)
    p.add_argument("--n-layers",         type=int,   default=4)
    p.add_argument("--seed",             type=int,   default=0)
    p.add_argument("--cache-pool",       action="store_true",
                   help="Pickle the generated (instance, tour) pool to "
                        "final/nb_cache/wildfire_pool.pkl so re-runs skip data gen.")
    p.add_argument("--eval-sizes",       type=int, nargs="+",
                   default=[500, 1000, 2500],
                   help="Instance sizes for downstream evaluation after training.")
    p.add_argument("--eval-seeds",       type=int, nargs="+",
                   default=[1000, 1001, 1002])
    args = p.parse_args()

    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    # set_num_threads(1) made training single-core which was way too slow at
    # n=500-1000; the GNN matmuls actually do benefit from BLAS threading.
    # The multiprocessing data-gen pool is already done by this point so the
    # extra threads don't fight workers. 32 is a sweet spot on the 112-core
    # box: enough BLAS parallelism for h=64 / ~1500-node graphs without the
    # contention you get when you saturate the full chip on per-instance
    # SGD work.
    torch.set_num_threads(args.num_threads)
    torch.manual_seed(args.seed); np.random.seed(args.seed)

    # ---- 1. Generate pool (with optional cache) ---- #
    pool_path = CACHE_DIR / (
        f"wildfire_pool_train{args.n_train}_val{args.n_val}_"
        f"n{args.n_min}-{args.n_max}_or{args.oracle_restarts}_"
        f"s{args.seed}.pkl"
    )
    if args.cache_pool and pool_path.exists():
        print(f"loading cached pool from {pool_path} ...")
        with open(pool_path, "rb") as f:
            train_pool, val_pool = pickle.load(f)
    else:
        train_pool = _generate_pool(
            args.n_train, args.n_min, args.n_max,
            args.oracle_restarts, args.n_workers,
            base_seed=args.seed * 1_000_000, tag="train")
        val_pool   = _generate_pool(
            args.n_val,   args.n_min, args.n_max,
            args.oracle_restarts, args.n_workers,
            base_seed=args.seed * 1_000_000 + 500_000, tag="val  ")
        if args.cache_pool:
            with open(pool_path, "wb") as f:
                pickle.dump((train_pool, val_pool), f)
            print(f"cached pool to {pool_path}")

    # ---- 2. Convert to graphs ---- #
    print("converting to graphs ...")
    t0 = time.time()
    train_ds = _to_graphs(train_pool, args.k)
    val_ds   = _to_graphs(val_pool,   args.k)
    print(f"  graph build: {time.time() - t0:.1f}s  "
          f"(train={len(train_ds)}, val={len(val_ds)})")

    # ---- 3. Model ---- #
    model = TSPGNN(node_dim=WILDFIRE_NODE_DIM,
                   edge_dim=WILDFIRE_EDGE_DIM,
                   hidden=args.hidden, n_layers=args.n_layers)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"Model: TSPGNN(node_dim={WILDFIRE_NODE_DIM}, "
          f"edge_dim={WILDFIRE_EDGE_DIM}, "
          f"hidden={args.hidden}, n_layers={args.n_layers})  "
          f"params={n_params:,}")

    # ---- 4. Train ---- #
    hist, best_val = _fit(model, train_ds, val_ds,
                          epochs=args.epochs, lr=args.lr,
                          weight_decay=args.weight_decay,
                          patience=args.patience)

    # ---- 5. Save model ---- #
    torch.save(model.state_dict(), MODEL_PATH)
    print(f"\nsaved model to {MODEL_PATH} "
          f"({MODEL_PATH.stat().st_size / 1024:.1f} KiB)")

    # ---- 6. Downstream eval ---- #
    print("\n=== Downstream eval (GNN vs NN baseline vs oracle) ===")
    eval_rows = _downstream_eval(
        model, k=args.k,
        sizes=args.eval_sizes,
        seeds=args.eval_seeds,
        oracle_restarts=args.oracle_restarts)

    # Summary by size
    print("\nDownstream summary (mean across seeds):")
    print(f"  {'n':>6}  {'oracle':>9}  "
          f"{'ml':>9}  {'ml gap':>8}  {'nn':>9}  {'nn gap':>8}")
    summary_rows = []
    for n in args.eval_sizes:
        rows_n = [r for r in eval_rows if r["n"] == n]
        m_ml_gap = np.mean([r["ml_gap_pct"] for r in rows_n])
        m_nn_gap = np.mean([r["nn_gap_pct"] for r in rows_n])
        s_ml_gap = np.std ([r["ml_gap_pct"] for r in rows_n])
        s_nn_gap = np.std ([r["nn_gap_pct"] for r in rows_n])
        m_or     = np.mean([r["oracle"]     for r in rows_n])
        m_ml     = np.mean([r["ml"]         for r in rows_n])
        m_nn     = np.mean([r["nn"]         for r in rows_n])
        print(f"  {n:>6}  {m_or:>9.1f}  "
              f"{m_ml:>9.1f}  {m_ml_gap:+6.2f}% ± {s_ml_gap:.2f}  "
              f"{m_nn:>9.1f}  {m_nn_gap:+6.2f}% ± {s_nn_gap:.2f}")
        summary_rows.append({
            "n": n,
            "oracle_mean": m_or, "ml_mean": m_ml, "nn_mean": m_nn,
            "ml_gap_mean": m_ml_gap, "ml_gap_std": s_ml_gap,
            "nn_gap_mean": m_nn_gap, "nn_gap_std": s_nn_gap,
        })

    # ---- 7. Write metadata ---- #
    META_PATH.write_text(json.dumps({
        "args":          vars(args),
        "n_params":      n_params,
        "best_val_loss": best_val,
        "history":       hist,
        "eval_rows":     eval_rows,
        "eval_summary":  summary_rows,
    }, indent=2, default=str))
    print(f"\nwrote metadata to {META_PATH}")


if __name__ == "__main__":
    main()
