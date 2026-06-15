"""
models/gnn_heatmap.py
======================
A small message-passing GNN over the sparse k-NN candidate graph,
producing an edge "heatmap" (probability that each candidate edge is
in the optimal tour).

Design notes
------------
- Operates on the same sparse k-NN graph as `EdgeMLP` (so n*k edges,
  not n^2) - this is what makes it tractable at a few thousand nodes.
- Each message-passing layer lets nodes exchange information with
  their k nearest neighbours. After `n_layers` rounds, each node's
  embedding depends on its `n_layers`-hop neighbourhood.
- A simple **global mean-pooling readout**, recomputed after every
  layer and fed into the next layer's update, gives every node a
  (coarse) signal about the instance as a whole. This is the cheap
  trick for giving a local GNN some sense of "global" structure
  without full attention / O(n^2) cost.
- The final edge logit is computed from the two endpoint embeddings,
  the edge's own features, and the global embedding.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class GNNLayer(nn.Module):
    """One round of message passing + global-context update.

    For each directed edge (i -> j) in the candidate graph, a message
    is computed from (h_i, h_j, edge_attr) and aggregated (mean) into
    node j. Node embeddings are then updated from
    (h_j, aggregated_message, global_context).
    """

    def __init__(self, hidden: int):
        super().__init__()
        self.message_fn = nn.Sequential(
            nn.Linear(3 * hidden, hidden), nn.ReLU(),
        )
        self.update_fn = nn.Sequential(
            nn.Linear(3 * hidden, hidden), nn.ReLU(),
        )

    def forward(self, h, edge_index, edge_attr, global_h):
        src, dst = edge_index[0], edge_index[1]
        n = h.size(0)

        msg_in = torch.cat([h[src], h[dst], edge_attr], dim=-1)
        messages = self.message_fn(msg_in)

        agg = torch.zeros_like(h)
        agg.index_add_(0, dst, messages)
        deg = torch.zeros(n, device=h.device).index_add_(
            0, dst, torch.ones(dst.size(0), device=h.device)
        )
        agg = agg / deg.clamp(min=1).unsqueeze(-1)

        global_expand = global_h.expand(n, -1)
        update_in = torch.cat([h, agg, global_expand], dim=-1)
        h_new = self.update_fn(update_in)

        return h + h_new  # residual connection


class TSPGNN(nn.Module):
    """Sparse GNN producing an edge-inclusion logit per candidate edge.

    Parameters
    ----------
    node_dim : int
        Input node feature dimension (2 = normalized x, y coords).
    edge_dim : int
        Input edge feature dimension (4: dist, rank, dx, dy).
    hidden : int
        Embedding width used throughout the network.
    n_layers : int
        Number of message-passing rounds. Each round expands the
        receptive field by one hop; 3-5 is usually plenty for k~10.
    """

    def __init__(self, node_dim: int = 2, edge_dim: int = 4, hidden: int = 64, n_layers: int = 4):
        super().__init__()
        self.node_embed = nn.Linear(node_dim, hidden)
        self.edge_embed = nn.Linear(edge_dim, hidden)
        self.layers = nn.ModuleList([GNNLayer(hidden) for _ in range(n_layers)])
        self.edge_out = nn.Sequential(
            nn.Linear(4 * hidden, hidden), nn.ReLU(),
            nn.Linear(hidden, 1),
        )

    def forward(self, graph: dict) -> torch.Tensor:
        """Return a logit per candidate edge, shape (E,)."""
        node_features = graph["node_features"]
        edge_index = graph["edge_index"]
        edge_features = graph["edge_features"]

        h = F.relu(self.node_embed(node_features))
        e = F.relu(self.edge_embed(edge_features))

        global_h = h.mean(dim=0, keepdim=True)
        for layer in self.layers:
            h = layer(h, edge_index, e, global_h)
            global_h = h.mean(dim=0, keepdim=True)

        src, dst = edge_index[0], edge_index[1]
        global_expand = global_h.expand(src.size(0), -1)
        edge_in = torch.cat([h[src], h[dst], e, global_expand], dim=-1)
        return self.edge_out(edge_in).squeeze(-1)
