"""
Full ligand-protein reasoning model.

Combines:
    LigandGNN          — encodes molecular graph
    ProteinEncoder     — encodes protein sequence via ESM-2
    CrossAttentionFusion — fuses both modalities
    MultiTaskHead      — produces predictions for each task
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

import torch
import torch.nn as nn
from torch_geometric.data import Batch, Data

from .fusion import CrossAttentionFusion
from .heads import MultiTaskHead
from .ligand_gnn import LigandGNN
from .protein_encoder import ProteinEncoder


@dataclass
class ModelConfig:
    # Ligand GNN
    ligand_in_channels: int = 78
    ligand_hidden_channels: int = 256
    ligand_out_channels: int = 256
    ligand_edge_dim: int = 6
    ligand_num_layers: int = 4
    ligand_num_heads: int = 4
    ligand_pooling: str = "mean"

    # Protein encoder
    esm_model_name: str = "esm2_t6_8M_UR50D"
    protein_out_channels: int = 256
    freeze_esm: bool = True
    protein_extra_layers: int = 1

    # Fusion
    fusion_d_model: int = 256
    fusion_num_heads: int = 8
    fusion_num_layers: int = 2

    # Multi-task heads
    tasks: list[str] = field(default_factory=lambda: ["affinity"])
    head_hidden_dim: int = 128

    # Shared
    dropout: float = 0.1


class LigandProteinModel(nn.Module):
    """
    End-to-end ligand-protein reasoning model.

    Args:
        config: ModelConfig dataclass with all hyperparameters.
    """

    def __init__(self, config: ModelConfig | None = None):
        super().__init__()
        self.config = config or ModelConfig()
        cfg = self.config

        self.ligand_gnn = LigandGNN(
            in_channels=cfg.ligand_in_channels,
            hidden_channels=cfg.ligand_hidden_channels,
            out_channels=cfg.ligand_out_channels,
            edge_dim=cfg.ligand_edge_dim,
            num_layers=cfg.ligand_num_layers,
            num_heads=cfg.ligand_num_heads,
            dropout=cfg.dropout,
            pooling=cfg.ligand_pooling,
        )

        self.protein_encoder = ProteinEncoder(
            esm_model_name=cfg.esm_model_name,
            out_channels=cfg.protein_out_channels,
            freeze_esm=cfg.freeze_esm,
            num_extra_layers=cfg.protein_extra_layers,
            dropout=cfg.dropout,
        )

        assert cfg.ligand_out_channels == cfg.protein_out_channels == cfg.fusion_d_model, (
            "ligand_out_channels, protein_out_channels, and fusion_d_model must match."
        )

        self.fusion = CrossAttentionFusion(
            d_model=cfg.fusion_d_model,
            num_heads=cfg.fusion_num_heads,
            num_layers=cfg.fusion_num_layers,
            dropout=cfg.dropout,
        )

        self.task_heads = MultiTaskHead(
            in_channels=cfg.fusion_d_model,
            tasks=cfg.tasks,
            hidden_dim=cfg.head_hidden_dim,
            dropout=cfg.dropout,
        )

    def forward(
        self,
        ligand_graph: Data | Batch,
        protein_sequences: Optional[list[str]] = None,
        protein_tokens: Optional[torch.Tensor] = None,
        protein_attention_mask: Optional[torch.Tensor] = None,
    ) -> dict[str, torch.Tensor]:
        """
        Args:
            ligand_graph:           PyG Data/Batch — molecular graph(s).
            protein_sequences:      List of amino acid strings (one per sample).
            protein_tokens:         Pre-tokenized protein input (alternative to sequences).
            protein_attention_mask: Padding mask for protein tokens (B, L).

        Returns:
            Dict mapping task name → prediction tensor (B, 1).
        """
        ligand_emb = self.ligand_gnn(ligand_graph)

        protein_residues, _ = self.protein_encoder(
            sequences=protein_sequences,
            tokens=protein_tokens,
            attention_mask=protein_attention_mask,
        )

        fused = self.fusion(
            ligand_emb=ligand_emb,
            protein_residues=protein_residues,
            protein_mask=protein_attention_mask,
        )

        return self.task_heads(fused)

    def num_parameters(self, trainable_only: bool = True) -> int:
        """Returns total (trainable) parameter count."""
        params = (
            p for p in self.parameters()
            if not trainable_only or p.requires_grad
        )
        return sum(p.numel() for p in params)

    @classmethod
    def from_config_dict(cls, cfg_dict: dict) -> "LigandProteinModel":
        """Instantiates the model from a plain dictionary (e.g. loaded from YAML)."""
        config = ModelConfig(**cfg_dict)
        return cls(config)
