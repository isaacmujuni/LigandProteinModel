"""
GATv2-based ligand graph encoder.

Encodes a molecular graph (atoms as nodes, bonds as edges) into a
fixed-dimensional embedding using Graph Attention Networks v2.
"""

from __future__ import annotations

import torch
import torch.nn as nn
from torch_geometric.data import Batch, Data
from torch_geometric.nn import GATv2Conv, global_add_pool, global_mean_pool


class LigandGNN(nn.Module):
    """
    Multi-layer GATv2 encoder for molecular graphs.

    Args:
        in_channels:    Dimensionality of input atom features.
        hidden_channels: Hidden layer size.
        out_channels:   Output embedding dimension.
        edge_dim:       Dimensionality of bond (edge) features.
        num_layers:     Number of GATv2 message-passing layers.
        num_heads:      Number of attention heads per layer.
        dropout:        Dropout probability.
        pooling:        Graph-level readout — 'mean' or 'add'.
    """

    def __init__(
        self,
        in_channels: int = 78,
        hidden_channels: int = 256,
        out_channels: int = 256,
        edge_dim: int = 6,
        num_layers: int = 4,
        num_heads: int = 4,
        dropout: float = 0.1,
        pooling: str = "mean",
    ):
        super().__init__()
        self.dropout = nn.Dropout(dropout)
        self.pooling = pooling

        self.input_proj = nn.Linear(in_channels, hidden_channels)

        self.conv_layers = nn.ModuleList()
        self.norms = nn.ModuleList()
        for _ in range(num_layers):
            self.conv_layers.append(
                GATv2Conv(
                    in_channels=hidden_channels,
                    out_channels=hidden_channels // num_heads,
                    heads=num_heads,
                    edge_dim=edge_dim,
                    concat=True,
                    dropout=dropout,
                )
            )
            self.norms.append(nn.LayerNorm(hidden_channels))

        self.output_proj = nn.Sequential(
            nn.Linear(hidden_channels, hidden_channels),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_channels, out_channels),
        )

    def forward(self, data: Data | Batch) -> torch.Tensor:
        """
        Args:
            data: PyG Data or Batch object with x, edge_index, edge_attr, batch.

        Returns:
            Tensor of shape (batch_size, out_channels) — graph-level embeddings.
        """
        x, edge_index = data.x, data.edge_index
        edge_attr = getattr(data, "edge_attr", None)
        batch = getattr(data, "batch", torch.zeros(x.size(0), dtype=torch.long, device=x.device))

        x = self.input_proj(x)

        for conv, norm in zip(self.conv_layers, self.norms):
            residual = x
            x = conv(x, edge_index, edge_attr=edge_attr)
            x = norm(x + residual)
            x = torch.relu(x)
            x = self.dropout(x)

        if self.pooling == "add":
            x = global_add_pool(x, batch)
        else:
            x = global_mean_pool(x, batch)

        return self.output_proj(x)
