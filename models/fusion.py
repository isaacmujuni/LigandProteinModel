"""
Cross-attention fusion module.

Fuses ligand graph embeddings with protein residue embeddings via
multi-head cross-attention, allowing the model to learn which protein
residues are most relevant for each ligand.
"""

from __future__ import annotations

import torch
import torch.nn as nn


class CrossAttentionFusion(nn.Module):
    """
    Fuses ligand and protein embeddings using bidirectional cross-attention.

    Ligand embedding attends over protein residues (ligand-to-protein),
    and protein pool attends over ligand (protein-to-ligand). Both are
    concatenated and projected to produce the final joint embedding.

    Args:
        d_model:    Common embedding dimension for both modalities.
        num_heads:  Number of attention heads.
        num_layers: Number of stacked cross-attention layers.
        dropout:    Dropout probability.
    """

    def __init__(
        self,
        d_model: int = 256,
        num_heads: int = 8,
        num_layers: int = 2,
        dropout: float = 0.1,
    ):
        super().__init__()

        self.layers = nn.ModuleList([
            _CrossAttentionLayer(d_model, num_heads, dropout)
            for _ in range(num_layers)
        ])

        self.output_proj = nn.Sequential(
            nn.Linear(d_model * 2, d_model),
            nn.LayerNorm(d_model),
            nn.ReLU(),
            nn.Dropout(dropout),
        )

    def forward(
        self,
        ligand_emb: torch.Tensor,
        protein_residues: torch.Tensor,
        protein_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """
        Args:
            ligand_emb:       (B, d_model)    — pooled ligand graph embedding.
            protein_residues: (B, L, d_model) — per-residue protein embeddings.
            protein_mask:     (B, L)          — 1 for real residues, 0 for padding.

        Returns:
            fused: (B, d_model) — joint ligand-protein embedding.
        """
        # Treat ligand as a single-token sequence for attention
        ligand_seq = ligand_emb.unsqueeze(1)  # (B, 1, d_model)

        key_padding_mask = None
        if protein_mask is not None:
            key_padding_mask = (protein_mask == 0)  # True = ignore

        ligand_ctx = ligand_seq
        protein_ctx = protein_residues

        for layer in self.layers:
            ligand_ctx, protein_ctx = layer(ligand_ctx, protein_ctx, key_padding_mask)

        ligand_out = ligand_ctx.squeeze(1)  # (B, d_model)

        # Mean-pool attended protein context
        if protein_mask is not None:
            mask = protein_mask[:, :protein_ctx.size(1)].unsqueeze(-1).float()
            protein_out = (protein_ctx * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1)
        else:
            protein_out = protein_ctx.mean(dim=1)

        fused = torch.cat([ligand_out, protein_out], dim=-1)
        return self.output_proj(fused)


class _CrossAttentionLayer(nn.Module):
    """Single cross-attention layer with residual connections."""

    def __init__(self, d_model: int, num_heads: int, dropout: float):
        super().__init__()

        # Ligand attends to protein
        self.ligand_to_protein = nn.MultiheadAttention(
            d_model, num_heads, dropout=dropout, batch_first=True
        )
        # Protein attends to ligand
        self.protein_to_ligand = nn.MultiheadAttention(
            d_model, num_heads, dropout=dropout, batch_first=True
        )

        self.norm_ligand = nn.LayerNorm(d_model)
        self.norm_protein = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)

        self.ffn_ligand = _FFN(d_model, dropout)
        self.ffn_protein = _FFN(d_model, dropout)

    def forward(
        self,
        ligand: torch.Tensor,
        protein: torch.Tensor,
        protein_key_padding_mask: torch.Tensor | None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        # Ligand cross-attends to protein
        attn_out, _ = self.ligand_to_protein(
            query=ligand,
            key=protein,
            value=protein,
            key_padding_mask=protein_key_padding_mask,
        )
        ligand = self.norm_ligand(ligand + self.dropout(attn_out))
        ligand = ligand + self.ffn_ligand(ligand)

        # Protein cross-attends to ligand
        attn_out, _ = self.protein_to_ligand(
            query=protein,
            key=ligand,
            value=ligand,
        )
        protein = self.norm_protein(protein + self.dropout(attn_out))
        protein = protein + self.ffn_protein(protein)

        return ligand, protein


class _FFN(nn.Module):
    def __init__(self, d_model: int, dropout: float):
        super().__init__()
        self.net = nn.Sequential(
            nn.LayerNorm(d_model),
            nn.Linear(d_model, d_model * 4),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model * 4, d_model),
            nn.Dropout(dropout),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)
