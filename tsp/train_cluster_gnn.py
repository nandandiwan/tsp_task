"""
train_cluster_gnn.py
====================
Train a TSPGNN intended to run **inside each cluster** of the Part-3
``cluster_solve`` pipeline. The model from Part 1 (n=30 uniform only,
hidden=64, 4 layers) cost us 2-4 pp inside ``cluster_solve`` vs the
LKH-per-cluster oracle. This script lets us sweep the obvious knobs to
close that gap, ending each run with a *downstream* eval — we plug the
trained model into ``cluster_solve`` and report the gap to LKH on a
fixed large benchmark instance.

What's tunable
--------------
Architecture
    ``--hidden`` and ``--n-layers`` size the model. Recommended sweep:
    ``hidden ∈ {64, 128}``, ``n_layers ∈ {4, 6}``.
    ``--k-knn`` controls candidate-edge count per node inside the
    training graphs (default 10; should match the value passed to
    ``cluster_solve`` at inference).

Training distribution
    The trained Part-1 model only ever saw fixed-size (n=30) uniform
    points. Clusters carved out of large clustered/uniform instances
    have *variable size* (the balancing pass caps at 1.5x target, so
    sizes range ~10-45) and *variable shape* (some are tight blobs,
    some elongated, some near-uniform sub-squares). The flags
    ``--n-min/--n-max`` (size range, sampled per instance) and
    ``--mix`` (comma-separated list from {``uniform``, ``clustered``})
    let us match that distribution.

Training scale & regularisation
    ``--n-train``, ``--n-val`` set dataset sizes. ``--epochs``,
    ``--patience``, ``--lr``, ``--weight-decay`` configure the loop.
    Best-val-loss checkpoint is restored at the end.

Parallel labelling
    LKH labelling is parallelised across ``--n-workers`` processes
    (default 16).

Downstream eval
    After training, we plug the model into ``cluster_solve`` and run
    it on a cached benchmark instance (``--eval-n``, default 1500
    clustered, seed 0 — matches the Part-2 demo so results are
    directly comparable). The LKH-oracle tour length for each
    (n, seed) is cached in ``final/nb_cache/cluster_solve_lkh_*.txt``.

Outputs (under ``tsp/models/``)
    ``cluster_gnn_<tag>.pt``    — best-val-loss state_dict
    ``cluster_gnn_<tag>.json``  — args, history, downstream eval

Usage
-----
Single run:

    python -u -m tsp.train_cluster_gnn --tag h128_l4_mix \\
        --hidden 128 --n-layers 4 \\
        --mix uniform,clustered --n-min 20 --n-max 45 \\
        --n-train 600 --n-val 120 --epochs 80 --patience 6 \\
        --n-workers 16

Sweep (eight configurations) — see the bottom of the file or pass
``--print-sweep`` to dump a copy-pasteable for-loop.
"""

from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import time
from pathlib import Path
from typing import List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn

from .data import TSPGraphDataset, instance_to_graph
from .generator import (
    TSPInstance,
    random_clustered_instance,
    random_uniform_instance,
)
from .lkh_solver import solve_with_lkh
from .models.gnn_heatmap import TSPGNN
from .train import evaluate


# --------------------------------------------------------------------------- #
# Paths
# --------------------------------------------------------------------------- #

REPO_ROOT       = Path(__file__).resolve().parent.parent
MODELS_DIR      = Path(__file__).resolve().parent / "models"
NB_CACHE        = REPO_ROOT / "final" / "nb_cache"


# --------------------------------------------------------------------------- #
# Instance generation (worker-side)
# --------------------------------------------------------------------------- #

def _make_instance(rng: np.random.Generator, n: int, kind: str) -> TSPInstance:
    """Build one random training instance.

    The two distributions are deliberately *only* uniform and clustered —
    these are the two natural priors for the sub-instances we see at
    inference. The clustered variant samples a random number of blobs
    (2 .. n/5) and a random per-blob spread so we get variety in cluster
    shape without manually enumerating cases.
    """
    seed = int(rng.integers(0, 2 ** 31))
    if kind == "uniform":
        return random_uniform_instance(n=n, seed=seed, name=f"u_n{n}_s{seed}")
    if kind == "clustered":
        n_blobs = int(rng.integers(2, max(3, n // 5 + 1)))
        std     = float(rng.uniform(20, 80))
        return random_clustered_instance(
            n=n, n_clusters=n_blobs, cluster_std=std,
            seed=seed, name=f"c_n{n}_k{n_blobs}_s{seed}",
        )
    raise ValueError(f"unknown kind {kind!r}; expected one of: uniform, clustered")


def _gen_one(args):
    """Worker: sample (n, kind), build instance, solve with LKH, return."""
    idx, n_min, n_max, kinds, weights, lkh_time_limit, base_seed = args
    rng   = np.random.default_rng(base_seed + idx)
    n     = int(rng.integers(n_min, n_max + 1))
    kind  = kinds[int(rng.choice(len(kinds), p=weights))]
    inst  = _make_instance(rng, n, kind)
    tour  = solve_with_lkh(inst, runs=1, seed=1, time_limit=lkh_time_limit).tour
    return inst, tour, kind, n


def _build_pool(
    n_instances: int, n_min: int, n_max: int,
    kinds: Sequence[str], weights: Sequence[float],
    lkh_time_limit: float, n_workers: int, base_seed: int, tag: str,
):
    weights_arr = np.asarray(weights, dtype=np.float64) / float(sum(weights))
    jobs = [(i, n_min, n_max, list(kinds), weights_arr.tolist(),
             lkh_time_limit, base_seed) for i in range(n_instances)]

    print(f"[{tag}] generating {n_instances} instances  "
          f"n∈[{n_min},{n_max}]  "
          f"mix={list(zip(kinds, [round(w, 2) for w in weights_arr]))}  "
          f"workers={n_workers}")
    t0 = time.time()
    with mp.Pool(n_workers) as pool:
        results = pool.map(_gen_one, jobs)
    elapsed = time.time() - t0
    sizes   = [r[3] for r in results]
    kinds_c = {k: sum(1 for r in results if r[2] == k) for k in set(kinds)}
    print(f"[{tag}] done in {elapsed:.1f}s  "
          f"size min/mean/max = {min(sizes)}/{np.mean(sizes):.1f}/{max(sizes)}  "
          f"kind counts = {kinds_c}")
    return results


def _to_graphs(pool, k: int) -> TSPGraphDataset:
    graphs = [
        instance_to_graph(inst, tour, k=min(k, inst.n - 1))
        for inst, tour, _, _ in pool
    ]
    return TSPGraphDataset(graphs)


# --------------------------------------------------------------------------- #
# Training loop (local copy with weight_decay + best-val checkpoint, same
# pattern as train_geo._fit)
# --------------------------------------------------------------------------- #

def _pos_weight(labels: torch.Tensor) -> torch.Tensor:
    n_pos = labels.sum().clamp(min=1)
    n_neg = (labels.numel() - n_pos).clamp(min=1)
    return n_neg / n_pos


def _fit(model, train_ds, val_ds, *, epochs, lr, weight_decay, patience, label):
    n_params = sum(p.numel() for p in model.parameters())
    print(f"\n=== Training {label}  "
          f"(params={n_params:,}, train={len(train_ds)}, val={len(val_ds)}) ===")
    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)

    best_val, best_state, stalled = float("inf"), None, 0
    history = []
    t0 = time.time()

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
    elapsed = time.time() - t0
    return history, best_val, n_params, elapsed


# --------------------------------------------------------------------------- #
# Downstream eval — plug the trained model into cluster_solve and measure
# end-to-end quality on a fixed large benchmark instance.
# --------------------------------------------------------------------------- #

def _cached_lkh_length(eval_kind: str, eval_n: int, eval_seed: int,
                       time_limit: float = 120.0) -> float:
    """Return the LKH-oracle tour length for the benchmark instance,
    caching to disk so subsequent runs of the sweep skip the slow LKH call.
    """
    NB_CACHE.mkdir(parents=True, exist_ok=True)
    cache = NB_CACHE / f"cluster_solve_lkh_{eval_kind}_n{eval_n}_s{eval_seed}.txt"
    if cache.exists():
        return float(cache.read_text().strip())

    from .large_generator import (
        random_uniform_large, random_clustered_large, to_dense_instance,
    )
    gen = {"uniform": random_uniform_large, "clustered": random_clustered_large}[eval_kind]
    inst = gen(n=eval_n, seed=eval_seed)
    dense = to_dense_instance(inst)
    print(f"  [LKH cache miss] computing oracle for {eval_kind} n={eval_n} seed={eval_seed} "
          f"(this can take a minute)...")
    lkh_len = solve_with_lkh(dense, runs=1, time_limit=time_limit).tour_length
    cache.write_text(f"{lkh_len:.6f}")
    return lkh_len


def _downstream_eval(model, eval_kind: str, eval_n: int, eval_seed: int,
                     target_cluster_size: int, k_knn: int) -> dict:
    """Run cluster_solve(GNN-per-cluster, NL-2opt polish) once and report
    the gap to LKH.
    """
    from .large_generator import (
        random_uniform_large, random_clustered_large,
    )
    from .cluster_solve import cluster_solve

    gen = {"uniform": random_uniform_large, "clustered": random_clustered_large}[eval_kind]
    inst = gen(n=eval_n, seed=eval_seed)

    t0 = time.time()
    res = cluster_solve(inst, model, cluster_solver="gnn", polish="nl_2opt",
                        target_cluster_size=target_cluster_size, k_knn=k_knn)
    elapsed = time.time() - t0

    lkh_len = _cached_lkh_length(eval_kind, eval_n, eval_seed)
    return {
        "kind":             eval_kind,
        "n":                eval_n,
        "seed":             eval_seed,
        "target_cluster_size": target_cluster_size,
        "k_knn":            k_knn,
        "tour_length":      float(res.tour_length),
        "stitched_length":  float(res.stitched_length),
        "polished_length":  float(res.polished_length),
        "lkh_length":       float(lkh_len),
        "gap_pct":          float((res.tour_length / lkh_len - 1) * 100.0),
        "elapsed_s":        float(elapsed),
        "num_clusters":     int(len(res.cluster_tours)),
        "cluster_sizes":    {"min": min(res.cluster_sizes),
                             "max": max(res.cluster_sizes),
                             "mean": float(np.mean(res.cluster_sizes))},
    }


# --------------------------------------------------------------------------- #
# Sweep specification (also used by --print-sweep)
# --------------------------------------------------------------------------- #

SWEEP_CONFIGS: List[dict] = [
    # tag,             hidden, layers, mix,                       n_min, n_max, n_train
    dict(tag="baseline",       hidden= 64, n_layers=4, mix="uniform",            n_min=30, n_max=30, n_train= 600),
    dict(tag="varN",           hidden= 64, n_layers=4, mix="uniform",            n_min=20, n_max=45, n_train= 600),
    dict(tag="mixDist",        hidden= 64, n_layers=4, mix="uniform,clustered",  n_min=20, n_max=45, n_train= 600),
    dict(tag="wider",          hidden=128, n_layers=4, mix="uniform,clustered",  n_min=20, n_max=45, n_train= 600),
    dict(tag="deeper",         hidden= 64, n_layers=6, mix="uniform,clustered",  n_min=20, n_max=45, n_train= 600),
    dict(tag="bigger",         hidden=128, n_layers=6, mix="uniform,clustered",  n_min=20, n_max=45, n_train= 800),
    dict(tag="bigger_wideN",   hidden=128, n_layers=6, mix="uniform,clustered",  n_min=15, n_max=55, n_train= 800),
    dict(tag="bigger_lotsdata",hidden=128, n_layers=6, mix="uniform,clustered",  n_min=20, n_max=45, n_train=1500),
]


def _print_sweep_oneliner(args):
    """Print a copy-pasteable bash for-loop that runs the whole sweep."""
    cmds = []
    for cfg in SWEEP_CONFIGS:
        n_val = max(80, cfg["n_train"] // 5)
        cmd = (
            f"python -u -m tsp.train_cluster_gnn "
            f"--tag {cfg['tag']} "
            f"--hidden {cfg['hidden']} --n-layers {cfg['n_layers']} "
            f"--mix {cfg['mix']} "
            f"--n-min {cfg['n_min']} --n-max {cfg['n_max']} "
            f"--n-train {cfg['n_train']} --n-val {n_val} "
            f"--epochs {args.epochs} --patience {args.patience} "
            f"--n-workers {args.n_workers} "
            f"--eval-kind {args.eval_kind} --eval-n {args.eval_n} "
            f"--eval-seed {args.eval_seed} "
            f"--k-knn {args.k_knn} "
            f"--target-cluster-size {args.target_cluster_size} "
            f"2>&1 | tee logs/cluster_gnn_{cfg['tag']}.log"
        )
        cmds.append(cmd)

    print("mkdir -p logs")
    for c in cmds:
        print(c)
    print()
    print(f"# {len(cmds)} configurations total.")
    print(f"# After the sweep, run:  python -m tsp.train_cluster_gnn --summarize")


def _summarize():
    """Print a table of all cluster_gnn_*.json sweep results, sorted by
    downstream gap-to-LKH (best first).
    """
    rows = []
    for p in sorted(MODELS_DIR.glob("cluster_gnn_*.json")):
        try:
            data = json.loads(p.read_text())
            rows.append(data)
        except Exception as e:
            print(f"  (skipped {p.name}: {e})")

    if not rows:
        print("No cluster_gnn_*.json found under tsp/models/. Run the sweep first.")
        return

    rows.sort(key=lambda r: (r.get("downstream") or {}).get("gap_pct", float("inf")))
    print(f"{'tag':24s} {'gap%':>7s} {'val_loss':>9s} {'val_auc':>8s} {'params':>9s} "
          f"{'n_train':>8s} {'arch':>10s} {'mix':>20s} {'train_s':>8s}")
    print("-" * 120)
    for r in rows:
        a, d = r["args"], r.get("downstream") or {}
        hist = r.get("history") or []
        last_auc = hist[-1]["val_auc"] if hist else float("nan")
        arch = f"h{a['hidden']}_l{a['n_layers']}"
        gap = f"{d.get('gap_pct', float('nan')):+6.2f}%" if d else "  (no eval)"
        print(f"{a['tag']:24s} {gap:>7s} "
              f"{r['best_val_loss']:9.4f} {last_auc:8.3f} "
              f"{r['n_params']:>9,d} {a['n_train']:>8d} {arch:>10s} "
              f"{a['mix']:>20s} {r['elapsed_train_s']:>7.1f}s")


# --------------------------------------------------------------------------- #
# Main
# --------------------------------------------------------------------------- #

def main():
    p = argparse.ArgumentParser()
    # ---- meta ---- #
    p.add_argument("--tag",                 type=str, required=False, default="run")
    p.add_argument("--print-sweep",         action="store_true",
                   help="print a bash for-loop for the canonical sweep and exit")
    p.add_argument("--summarize",           action="store_true",
                   help="print a sorted table of all completed sweep runs and exit")

    # ---- architecture ---- #
    p.add_argument("--hidden",              type=int, default=64)
    p.add_argument("--n-layers",            type=int, default=4)
    p.add_argument("--k-knn",               type=int, default=10)

    # ---- data ---- #
    p.add_argument("--n-min",               type=int, default=30)
    p.add_argument("--n-max",               type=int, default=30)
    p.add_argument("--mix",                 type=str, default="uniform",
                   help="comma-separated subset of {uniform, clustered}; "
                        "optionally weighted as name:weight,name:weight")
    p.add_argument("--n-train",             type=int, default=600)
    p.add_argument("--n-val",               type=int, default=120)
    p.add_argument("--lkh-time-limit",      type=float, default=2.0)

    # ---- training ---- #
    p.add_argument("--epochs",              type=int, default=80)
    p.add_argument("--patience",            type=int, default=6)
    p.add_argument("--lr",                  type=float, default=1e-3)
    p.add_argument("--weight-decay",        type=float, default=1e-4)

    # ---- env ---- #
    p.add_argument("--n-workers",           type=int, default=16)
    p.add_argument("--seed",                type=int, default=0)

    # ---- downstream eval ---- #
    p.add_argument("--eval-kind",           type=str, default="clustered",
                   choices=["uniform", "clustered"])
    p.add_argument("--eval-n",              type=int, default=1500)
    p.add_argument("--eval-seed",           type=int, default=0)
    p.add_argument("--target-cluster-size", type=int, default=30)
    p.add_argument("--skip-eval",           action="store_true")

    args = p.parse_args()

    if args.print_sweep:
        _print_sweep_oneliner(args)
        return
    if args.summarize:
        _summarize()
        return

    # ---- parse mix ---- #
    kinds, weights = [], []
    for tok in args.mix.split(","):
        tok = tok.strip()
        if not tok:
            continue
        if ":" in tok:
            name, w = tok.split(":", 1)
            kinds.append(name.strip()); weights.append(float(w))
        else:
            kinds.append(tok); weights.append(1.0)
    if not kinds:
        raise ValueError("--mix must list at least one distribution")

    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(1)
    torch.manual_seed(args.seed); np.random.seed(args.seed)

    out_pt   = MODELS_DIR / f"cluster_gnn_{args.tag}.pt"
    out_json = MODELS_DIR / f"cluster_gnn_{args.tag}.json"
    print(f"Tag={args.tag}  hidden={args.hidden}  layers={args.n_layers}  "
          f"mix={list(zip(kinds, weights))}  n∈[{args.n_min},{args.n_max}]")
    print(f"Outputs: {out_pt.name}  /  {out_json.name}")

    # ---- 1. Parallel dataset generation ---- #
    train_pool = _build_pool(
        args.n_train, args.n_min, args.n_max, kinds, weights,
        args.lkh_time_limit, args.n_workers, base_seed=0, tag="train",
    )
    val_pool = _build_pool(
        args.n_val,   args.n_min, args.n_max, kinds, weights,
        args.lkh_time_limit, args.n_workers, base_seed=900_000, tag="val  ",
    )

    train_ds = _to_graphs(train_pool, args.k_knn)
    val_ds   = _to_graphs(val_pool,   args.k_knn)
    print(f"\nGraph counts: train={len(train_ds)}  val={len(val_ds)}")

    # ---- 2. Build model ---- #
    model = TSPGNN(node_dim=2, edge_dim=4,
                   hidden=args.hidden, n_layers=args.n_layers)

    # ---- 3. Train ---- #
    history, best_val, n_params, elapsed_train = _fit(
        model, train_ds, val_ds,
        epochs=args.epochs, lr=args.lr, weight_decay=args.weight_decay,
        patience=args.patience, label=f"cluster-GNN[{args.tag}]",
    )

    # ---- 4. Downstream eval ---- #
    downstream: Optional[dict] = None
    if not args.skip_eval:
        print(f"\n=== Downstream eval: cluster_solve on {args.eval_kind} "
              f"n={args.eval_n} seed={args.eval_seed} ===")
        downstream = _downstream_eval(
            model, args.eval_kind, args.eval_n, args.eval_seed,
            args.target_cluster_size, args.k_knn,
        )
        print(f"  tour={downstream['tour_length']:.1f}  "
              f"LKH={downstream['lkh_length']:.1f}  "
              f"gap={downstream['gap_pct']:+.2f}%  "
              f"time={downstream['elapsed_s']:.2f}s  "
              f"k_clusters={downstream['num_clusters']}  "
              f"sizes {downstream['cluster_sizes']['min']}-"
              f"{downstream['cluster_sizes']['max']}")

    # ---- 5. Persist ---- #
    torch.save(model.state_dict(), out_pt)
    out_json.write_text(json.dumps({
        "args":              vars(args),
        "kinds":             kinds,
        "weights":           weights,
        "n_params":          n_params,
        "n_train_graphs":    len(train_ds),
        "n_val_graphs":      len(val_ds),
        "best_val_loss":     best_val,
        "elapsed_train_s":   elapsed_train,
        "history":           history,
        "downstream":        downstream,
    }, indent=2, default=str))

    print(f"\nWrote {out_pt} ({out_pt.stat().st_size/1024:.1f} KiB) "
          f"and {out_json.name}")
    if downstream is not None:
        print(f"DONE [{args.tag}]  val_loss={best_val:.4f}  "
              f"gap_to_LKH={downstream['gap_pct']:+.2f}%  "
              f"params={n_params:,}  train_s={elapsed_train:.0f}")


if __name__ == "__main__":
    main()
