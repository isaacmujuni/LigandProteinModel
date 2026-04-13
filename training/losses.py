"""
Multi-task loss with automatic or fixed task weight balancing.

Supports:
    - Fixed task weights
    - Uncertainty-based learned weights (Kendall et al., 2018)
    - Gradient normalization (GradNorm)
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class MultiTaskLoss(nn.Module):
    """
    Combines per-task losses into a single scalar.

    Args:
        tasks:          List of task names. Must match the keys returned by MultiTaskHead.
        task_types:     Dict mapping task name → 'regression' or 'classification'.
        weighting:      'fixed' | 'uncertainty'. Fixed uses task_weights; uncertainty
                        learns log-variance weights automatically.
        task_weights:   Dict of fixed weights per task (used when weighting='fixed').
    """

    def __init__(
        self,
        tasks: list[str],
        task_types: dict[str, str] | None = None,
        weighting: str = "fixed",
        task_weights: dict[str, float] | None = None,
    ):
        super().__init__()
        self.tasks = tasks
        self.weighting = weighting

        default_types = {t: "regression" for t in tasks}
        if task_types:
            default_types.update(task_types)
        self.task_types = default_types

        if weighting == "uncertainty":
            # Log variance per task — learned parameter (Kendall et al., 2018)
            self.log_vars = nn.ParameterDict({
                t: nn.Parameter(torch.zeros(1)) for t in tasks
            })
        else:
            weights = task_weights or {t: 1.0 for t in tasks}
            self.register_buffer(
                "task_weights",
                torch.tensor([weights.get(t, 1.0) for t in tasks]),
            )

    def _task_loss(self, pred: torch.Tensor, target: torch.Tensor, task_type: str) -> torch.Tensor:
        pred = pred.squeeze(-1)
        target = target.squeeze(-1)
        if task_type == "regression":
            return F.mse_loss(pred, target)
        elif task_type == "classification":
            return F.binary_cross_entropy_with_logits(pred, target)
        else:
            raise ValueError(f"Unknown task_type '{task_type}'.")

    def forward(
        self,
        predictions: dict[str, torch.Tensor],
        targets: dict[str, torch.Tensor],
    ) -> dict[str, torch.Tensor]:
        """
        Args:
            predictions: Dict task → (B, 1) model outputs.
            targets:     Dict task → (B,) or (B, 1) ground-truth labels.
                         Tasks missing from targets are skipped.

        Returns:
            Dict with:
                'total'     : scalar total loss
                '<task>_loss': individual task loss scalars
        """
        losses = {}
        total = torch.tensor(0.0, device=next(iter(predictions.values())).device)

        for i, task in enumerate(self.tasks):
            if task not in targets or task not in predictions:
                continue

            task_loss = self._task_loss(predictions[task], targets[task], self.task_types[task])
            losses[f"{task}_loss"] = task_loss

            if self.weighting == "uncertainty":
                log_var = self.log_vars[task]
                precision = torch.exp(-log_var)
                total = total + precision * task_loss + log_var
            else:
                total = total + self.task_weights[i] * task_loss

        losses["total"] = total
        return losses


class ContrastiveLoss(nn.Module):
    """
    InfoNCE-style contrastive loss for learning ligand-protein pair representations.
    Useful as an auxiliary task to improve embedding quality.

    Args:
        temperature: Softmax temperature (lower = sharper contrast).
    """

    def __init__(self, temperature: float = 0.07):
        super().__init__()
        self.temperature = temperature

    def forward(self, ligand_emb: torch.Tensor, protein_emb: torch.Tensor) -> torch.Tensor:
        """
        Args:
            ligand_emb:  (B, D) normalized ligand embeddings.
            protein_emb: (B, D) normalized protein embeddings.

        Returns:
            Scalar InfoNCE loss (positive pairs on diagonal).
        """
        ligand_emb = F.normalize(ligand_emb, dim=-1)
        protein_emb = F.normalize(protein_emb, dim=-1)

        logits = (ligand_emb @ protein_emb.T) / self.temperature
        labels = torch.arange(logits.size(0), device=logits.device)

        loss_l2p = F.cross_entropy(logits, labels)
        loss_p2l = F.cross_entropy(logits.T, labels)
        return (loss_l2p + loss_p2l) / 2
