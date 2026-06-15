"""
train.py
========
Generic training / evaluation loop shared by all edge-prediction models
(`EdgeMLP`, `TSPGNN`, ...).

Both models implement the same interface - `model(graph) -> logits`
where `logits` has shape `(E,)` matching `graph["edge_labels"]` - so a
single training loop works for either. Graphs have different numbers
of edges, so we iterate one graph at a time (effective batch size 1)
rather than collating into a fixed-size tensor.

Class imbalance: only ~2/k of candidate edges are actually in the tour
(2 tour-edges per node out of k candidates), so we use
`pos_weight` in `BCEWithLogitsLoss` to upweight positives.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Optional

import torch
import torch.nn as nn

from .data import TSPGraphDataset


@dataclass
class TrainHistory:
    train_loss: List[float] = field(default_factory=list)
    val_loss: List[float] = field(default_factory=list)
    val_acc: List[float] = field(default_factory=list)
    val_auc: List[float] = field(default_factory=list)
    # name -> list of per-epoch average gradient norms (only if track_gradients=True)
    grad_norms: dict = field(default_factory=dict)


def _move_to_device(graph: dict, device: str) -> dict:
    out = dict(graph)
    for key in ("node_features", "edge_index", "edge_features", "edge_labels"):
        if graph.get(key) is not None:
            out[key] = graph[key].to(device)
    return out


def _pos_weight(labels: torch.Tensor) -> torch.Tensor:
    n_pos = labels.sum().clamp(min=1)
    n_neg = (labels.numel() - n_pos).clamp(min=1)
    return n_neg / n_pos


@torch.no_grad()
def evaluate(model: nn.Module, dataset: TSPGraphDataset, device: str = "cpu"):
    """Compute average loss, accuracy, and AUC over a dataset."""
    model.eval()
    total_loss, total_correct, total_edges = 0.0, 0, 0
    all_logits, all_labels = [], []

    for graph in dataset:
        graph = _move_to_device(graph, device)
        labels = graph["edge_labels"]
        logits = model(graph)

        loss = nn.functional.binary_cross_entropy_with_logits(
            logits, labels, pos_weight=_pos_weight(labels)
        )
        total_loss += loss.item()

        preds = (torch.sigmoid(logits) > 0.5).float()
        total_correct += (preds == labels).sum().item()
        total_edges += labels.numel()

        all_logits.append(logits.cpu())
        all_labels.append(labels.cpu())

    auc = _roc_auc(torch.cat(all_labels), torch.cat(all_logits))

    return {
        "loss": total_loss / len(dataset),
        "acc": total_correct / total_edges,
        "auc": auc,
    }


def _roc_auc(labels: torch.Tensor, scores: torch.Tensor) -> float:
    """Simple ROC-AUC via rank statistic (no sklearn dependency)."""
    labels = labels.numpy()
    scores = scores.numpy()
    n_pos = (labels == 1).sum()
    n_neg = (labels == 0).sum()
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    order = scores.argsort()
    ranks = order.argsort().astype(float)
    pos_rank_sum = ranks[labels == 1].sum()
    auc = (pos_rank_sum - n_pos * (n_pos - 1) / 2) / (n_pos * n_neg)
    return float(auc)


def train(
    model: nn.Module,
    train_set: TSPGraphDataset,
    val_set: Optional[TSPGraphDataset] = None,
    epochs: int = 20,
    lr: float = 1e-3,
    device: str = "cpu",
    verbose: bool = True,
    track_gradients: bool = False,
    early_stopping_patience: Optional[int] = None,
) -> TrainHistory:
    """Train `model` on `train_set`, optionally evaluating on `val_set`.

    Works for any model with the `model(graph) -> logits` interface,
    e.g. `EdgeMLP` or `TSPGNN`.

    Parameters
    ----------
    track_gradients : bool
        If True, after each backward pass record the L2 norm of the
        gradient for every named parameter, then average over the
        epoch. Stored in `history.grad_norms[param_name]` as a list
        (one value per epoch). Useful for spotting vanishing/exploding
        gradients per layer. Adds a small overhead, so it's off by
        default for the big sweeps.
    early_stopping_patience : int, optional
        If set (requires `val_set`), stop training once `val_loss`
        hasn't improved for this many consecutive epochs. Avoids
        wasting epochs once a config has converged, without you having
        to guess the right epoch count up front.
    """
    model.to(device)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    history = TrainHistory()
    if track_gradients:
        history.grad_norms = {name: [] for name, _ in model.named_parameters()}

    best_val_loss = float("inf")
    epochs_since_improvement = 0

    for epoch in range(epochs):
        model.train()
        total_loss = 0.0
        if track_gradients:
            epoch_grad_norms = {name: [] for name, _ in model.named_parameters()}

        for graph in train_set:
            graph = _move_to_device(graph, device)
            labels = graph["edge_labels"]

            logits = model(graph)
            loss = nn.functional.binary_cross_entropy_with_logits(
                logits, labels, pos_weight=_pos_weight(labels)
            )

            opt.zero_grad()
            loss.backward()

            if track_gradients:
                for name, p in model.named_parameters():
                    if p.grad is not None:
                        epoch_grad_norms[name].append(p.grad.detach().norm().item())

            opt.step()
            total_loss += loss.item()

        if track_gradients:
            for name, vals in epoch_grad_norms.items():
                avg = sum(vals) / len(vals) if vals else 0.0
                history.grad_norms[name].append(avg)

        train_loss = total_loss / len(train_set)
        history.train_loss.append(train_loss)

        if val_set is not None:
            val_metrics = evaluate(model, val_set, device)
            history.val_loss.append(val_metrics["loss"])
            history.val_acc.append(val_metrics["acc"])
            history.val_auc.append(val_metrics["auc"])
            if verbose:
                print(
                    f"epoch {epoch + 1:3d}/{epochs}  "
                    f"train_loss={train_loss:.4f}  "
                    f"val_loss={val_metrics['loss']:.4f}  "
                    f"val_acc={val_metrics['acc']:.3f}  "
                    f"val_auc={val_metrics['auc']:.3f}"
                )

            if early_stopping_patience is not None:
                if val_metrics["loss"] < best_val_loss - 1e-5:
                    best_val_loss = val_metrics["loss"]
                    epochs_since_improvement = 0
                else:
                    epochs_since_improvement += 1
                    if epochs_since_improvement >= early_stopping_patience:
                        if verbose:
                            print(f"  early stopping at epoch {epoch + 1} "
                                  f"(no val_loss improvement for {early_stopping_patience} epochs)")
                        break
        elif verbose:
            print(f"epoch {epoch + 1:3d}/{epochs}  train_loss={train_loss:.4f}")

    return history