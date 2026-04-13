"""
Protein sequence encoder using ESM-2 pretrained language model.

ESM-2 produces per-residue embeddings which are then optionally
compressed via a lightweight Transformer encoder layer on top.
"""

from __future__ import annotations

from typing import Optional

import torch
import torch.nn as nn


class ProteinEncoder(nn.Module):
    """
    Wraps a pretrained ESM-2 model and adds a projection head.

    Args:
        esm_model_name: ESM-2 checkpoint — see https://github.com/facebookresearch/esm
                        e.g. 'esm2_t6_8M_UR50D', 'esm2_t33_650M_UR50D'
        out_channels:   Output projection dimension.
        freeze_esm:     If True, ESM-2 weights are frozen (recommended initially).
        num_extra_layers: Additional Transformer layers on top of ESM-2 output.
        dropout:        Dropout probability.
    """

    ESM_EMBEDDING_DIMS = {
        "esm2_t6_8M_UR50D": 320,
        "esm2_t12_35M_UR50D": 480,
        "esm2_t30_150M_UR50D": 640,
        "esm2_t33_650M_UR50D": 1280,
        "esm2_t36_3B_UR50D": 2560,
    }

    def __init__(
        self,
        esm_model_name: str = "esm2_t6_8M_UR50D",
        out_channels: int = 256,
        freeze_esm: bool = True,
        num_extra_layers: int = 1,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.esm_model_name = esm_model_name
        self.freeze_esm = freeze_esm

        self.esm_model, self.alphabet = self._load_esm(esm_model_name)
        esm_dim = self.ESM_EMBEDDING_DIMS.get(esm_model_name, 320)

        if freeze_esm:
            for param in self.esm_model.parameters():
                param.requires_grad = False

        if num_extra_layers > 0:
            encoder_layer = nn.TransformerEncoderLayer(
                d_model=esm_dim,
                nhead=8,
                dim_feedforward=esm_dim * 4,
                dropout=dropout,
                batch_first=True,
            )
            self.extra_encoder = nn.TransformerEncoder(encoder_layer, num_layers=num_extra_layers)
        else:
            self.extra_encoder = None

        self.output_proj = nn.Sequential(
            nn.Linear(esm_dim, out_channels),
            nn.LayerNorm(out_channels),
            nn.Dropout(dropout),
        )

    @staticmethod
    def _load_esm(model_name: str):
        """Loads ESM-2 from torch hub (downloads on first call)."""
        try:
            import esm
            model, alphabet = esm.pretrained.__dict__[model_name]()
            model.eval()
            return model, alphabet
        except (ImportError, KeyError) as e:
            raise ImportError(
                f"Could not load ESM-2 model '{model_name}'. "
                "Install with: pip install fair-esm"
            ) from e

    def tokenize(self, sequences: list[str]) -> dict[str, torch.Tensor]:
        """Tokenizes a list of protein sequences using the ESM-2 alphabet."""
        batch_converter = self.alphabet.get_batch_converter()
        data = [("", seq) for seq in sequences]
        _, _, tokens = batch_converter(data)
        return tokens

    def forward(
        self,
        sequences: Optional[list[str]] = None,
        tokens: Optional[torch.Tensor] = None,
        attention_mask: Optional[torch.Tensor] = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Args:
            sequences:      List of amino acid strings (alternative to tokens).
            tokens:         Pre-tokenized tensor from self.tokenize() or ESM alphabet.
            attention_mask: Boolean mask (1 = real token, 0 = padding).

        Returns:
            per_residue: Tensor (B, L, out_channels) — per-residue embeddings.
            pooled:      Tensor (B, out_channels)    — mean-pooled sequence embedding.
        """
        if tokens is None:
            if sequences is None:
                raise ValueError("Either 'sequences' or 'tokens' must be provided.")
            tokens = self.tokenize(sequences).to(next(self.parameters()).device)

        with torch.set_grad_enabled(not self.freeze_esm):
            results = self.esm_model(tokens, repr_layers=[self.esm_model.num_layers])

        representations = results["representations"][self.esm_model.num_layers]
        # representations: (B, L+2, D) — includes BOS/EOS tokens

        # Strip BOS/EOS
        representations = representations[:, 1:-1, :]

        if self.extra_encoder is not None:
            key_padding_mask = None
            if attention_mask is not None:
                # TransformerEncoder expects True = ignore
                key_padding_mask = (attention_mask == 0)
            representations = self.extra_encoder(
                representations, src_key_padding_mask=key_padding_mask
            )

        per_residue = self.output_proj(representations)

        if attention_mask is not None:
            mask = attention_mask[:, :per_residue.size(1)].unsqueeze(-1).float()
            pooled = (per_residue * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1)
        else:
            pooled = per_residue.mean(dim=1)

        return per_residue, pooled
