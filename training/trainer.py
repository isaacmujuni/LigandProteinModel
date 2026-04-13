"""
PyTorch Lightning training module for the ligand-protein model.
"""

from __future__ import annotations

from typing import Any

import pytorch_lightning as pl
import torch
import torch.optim as optim
from torch_geometric.data import Batch
from torch.optim.lr_scheduler import CosineAnnealingLR, LinearLR, SequentialLR

from models.model import LigandProteinModel, ModelConfig
from training.losses import MultiTaskLoss
from evaluation.metrics import compute_metrics


class LigandProteinLightningModule(pl.LightningModule):
    """
    PyTorch Lightning module wrapping LigandProteinModel.

    Args:
        model_config:   ModelConfig instance.
        loss_config:    Dict with keys: tasks, task_types, weighting, task_weights.
        lr:             Peak learning rate.
        weight_decay:   AdamW weight decay.
        warmup_steps:   Number of linear warmup steps.
        max_steps:      Total training steps (for cosine schedule).
    """

    def __init__(
        self,
        model_config: ModelConfig | None = None,
        loss_config: dict | None = None,
        lr: float = 1e-4,
        weight_decay: float = 1e-2,
        warmup_steps: int = 1000,
        max_steps: int = 50_000,
    ):
        super().__init__()
        self.save_hyperparameters()

        self.model = LigandProteinModel(model_config)

        loss_cfg = loss_config or {}
        tasks = loss_cfg.get("tasks", model_config.tasks if model_config else ["affinity"])
        self.criterion = MultiTaskLoss(
            tasks=tasks,
            task_types=loss_cfg.get("task_types", {}),
            weighting=loss_cfg.get("weighting", "fixed"),
            task_weights=loss_cfg.get("task_weights", {}),
        )

        self.lr = lr
        self.weight_decay = weight_decay
        self.warmup_steps = warmup_steps
        self.max_steps = max_steps

    # ------------------------------------------------------------------
    # Forward
    # ------------------------------------------------------------------

    def _shared_step(self, batch: dict, stage: str) -> dict[str, torch.Tensor]:
        graph: Batch = batch["graph"]
        protein_tokens = batch.get("protein_input_ids")
        protein_mask = batch.get("protein_attention_mask")
        labels: dict = batch.get("labels", {})

        if "affinity" in batch:
            labels["affinity"] = batch["affinity"]

        predictions = self.model(
            ligand_graph=graph,
            protein_tokens=protein_tokens,
            protein_attention_mask=protein_mask,
        )

        losses = self.criterion(predictions, labels)

        for name, val in losses.items():
            self.log(f"{stage}/{name}", val, prog_bar=(name == "total"), batch_size=graph.num_graphs)

        return {"loss": losses["total"], "predictions": predictions, "labels": labels}

    def training_step(self, batch: dict, batch_idx: int) -> torch.Tensor:
        out = self._shared_step(batch, "train")
        return out["loss"]

    def validation_step(self, batch: dict, batch_idx: int) -> dict:
        out = self._shared_step(batch, "val")
        return out

    def test_step(self, batch: dict, batch_idx: int) -> dict:
        out = self._shared_step(batch, "test")
        return out

    def validation_epoch_end(self, outputs: list[dict]) -> None:
        self._log_epoch_metrics(outputs, "val")

    def test_epoch_end(self, outputs: list[dict]) -> None:
        self._log_epoch_metrics(outputs, "test")

    def _log_epoch_metrics(self, outputs: list[dict], stage: str) -> None:
        """Aggregates per-batch predictions and computes epoch-level metrics."""
        all_preds: dict[str, list] = {}
        all_labels: dict[str, list] = {}

        for out in outputs:
            for task, pred in out["predictions"].items():
                all_preds.setdefault(task, []).append(pred.detach().cpu())
            for task, label in out["labels"].items():
                all_labels.setdefault(task, []).append(label.detach().cpu())

        for task in all_preds:
            if task not in all_labels:
                continue
            preds = torch.cat(all_preds[task]).squeeze(-1).numpy()
            labels = torch.cat(all_labels[task]).squeeze(-1).numpy()
            metrics = compute_metrics(preds, labels, task=task)
            for k, v in metrics.items():
                self.log(f"{stage}/{task}_{k}", v)

    # ------------------------------------------------------------------
    # Optimizer & Scheduler
    # ------------------------------------------------------------------

    def configure_optimizers(self) -> dict[str, Any]:
        optimizer = optim.AdamW(
            self.parameters(),
            lr=self.lr,
            weight_decay=self.weight_decay,
        )

        warmup_scheduler = LinearLR(
            optimizer,
            start_factor=0.01,
            end_factor=1.0,
            total_iters=self.warmup_steps,
        )
        cosine_scheduler = CosineAnnealingLR(
            optimizer,
            T_max=self.max_steps - self.warmup_steps,
            eta_min=self.lr * 0.01,
        )
        scheduler = SequentialLR(
            optimizer,
            schedulers=[warmup_scheduler, cosine_scheduler],
            milestones=[self.warmup_steps],
        )

        return {
            "optimizer": optimizer,
            "lr_scheduler": {
                "scheduler": scheduler,
                "interval": "step",
                "frequency": 1,
            },
        }
