"""
models/edge_mlp.py
===================
The simplest possible model: a per-edge MLP classifier.

Each candidate edge (i, j) is described by a small feature vector
(see `tsp/data.py`: [normalized distance, k-NN rank, dx, dy]). The
model predicts a single logit per edge - "is this edge in the optimal
tour?" - completely independently of every other edge.

This is the "edge classification" baseline from the design discussion:
no graph structure, no global context, just local geometry. It's cheap
to train and a useful floor for the GNN to beat.
"""

from __future__ import annotations

import torch
import torch.nn as nn


class EdgeMLP(nn.Module):
    """Independent per-edge MLP.

    Parameters
    ----------
    in_dim : int
        Dimensionality of the edge feature vector (4 by default:
        distance, k-NN rank, dx, dy - see `instance_to_graph`).
    hidden : int
        Hidden layer width.
    n_layers : int
        Number of hidden layers.
    """

    def __init__(self, in_dim: int = 4, hidden: int = 64, n_layers: int = 2):
        super().__init__()
        layers = [nn.Linear(in_dim, hidden), nn.ReLU()]
        for _ in range(n_layers - 1):
            layers += [nn.Linear(hidden, hidden), nn.ReLU()]
        layers += [nn.Linear(hidden, 1)]
        self.net = nn.Sequential(*layers)

    def forward(self, graph: dict) -> torch.Tensor:
        """Return a logit per candidate edge, shape (E,).

        `graph` is one item from `TSPGraphDataset` - we only use
        `edge_features` here, ignoring node features / graph structure.
        """
        return self.net(graph["edge_features"]).squeeze(-1)
