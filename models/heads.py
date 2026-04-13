"""
Multi-task prediction heads.

Each head takes the fused ligand-protein embedding and produces
predictions for a specific task.
"""

from __future__ import annotations

import torch
import torch.nn as nn


class AffinityHead(nn.Module):
    """
    Regression head for binding affinity prediction (pKd / pIC50).

    Args:
        in_channels: Input embedding dimension.
        hidden_dim:  Hidden layer size.
        dropout:     Dropout probability.
    """

    def __init__(self, in_channels: int = 256, hidden_dim: int = 128, dropout: float = 0.1):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_channels, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim // 2, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Returns (B, 1) affinity predictions."""
        return self.net(x)


class ClassificationHead(nn.Module):
    """
    Binary or multi-class classification head.

    Args:
        in_channels: Input embedding dimension.
        num_classes: Number of output classes (1 for binary sigmoid, >1 for softmax).
        hidden_dim:  Hidden layer size.
        dropout:     Dropout probability.
    """

    def __init__(
        self,
        in_channels: int = 256,
        num_classes: int = 1,
        hidden_dim: int = 128,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.num_classes = num_classes
        self.net = nn.Sequential(
            nn.Linear(in_channels, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Returns (B, num_classes) logits."""
        return self.net(x)


class MultiTaskHead(nn.Module):
    """
    Combined multi-task head with configurable per-task heads.

    Supported tasks:
        affinity     : binding affinity regression
        is_active    : binary activity classification
        solubility   : log solubility regression
        permeability : membrane permeability regression
        toxicity     : binary toxicity classification

    Args:
        in_channels:    Input embedding dimension.
        tasks:          List of task names to enable.
        hidden_dim:     Hidden dimension for each head.
        dropout:        Dropout probability.
    """

    REGRESSION_TASKS = {"affinity", "solubility", "permeability"}
    CLASSIFICATION_TASKS = {"is_active", "toxicity"}

    def __init__(
        self,
        in_channels: int = 256,
        tasks: list[str] | None = None,
        hidden_dim: int = 128,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.tasks = tasks or ["affinity"]
        self.heads = nn.ModuleDict()

        for task in self.tasks:
            if task in self.REGRESSION_TASKS:
                self.heads[task] = AffinityHead(in_channels, hidden_dim, dropout)
            elif task in self.CLASSIFICATION_TASKS:
                self.heads[task] = ClassificationHead(in_channels, 1, hidden_dim, dropout)
            else:
                raise ValueError(
                    f"Unknown task '{task}'. "
                    f"Supported: {self.REGRESSION_TASKS | self.CLASSIFICATION_TASKS}"
                )

    def forward(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
        """
        Args:
            x: (B, in_channels) — fused ligand-protein embedding.

        Returns:
            Dict mapping task name → prediction tensor (B, 1).
        """
        return {task: head(x) for task, head in self.heads.items()}
