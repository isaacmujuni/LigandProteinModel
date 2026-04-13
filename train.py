"""
Main training entry point.

Usage:
    python train.py --config configs/default.yaml
    python train.py --config configs/default.yaml training.lr=5e-4 model.freeze_esm=false
"""

from __future__ import annotations

import argparse
import os
import random

import numpy as np
import pytorch_lightning as pl
import torch
import wandb
from omegaconf import OmegaConf
from pytorch_lightning.callbacks import (
    EarlyStopping,
    LearningRateMonitor,
    ModelCheckpoint,
    RichProgressBar,
)
from pytorch_lightning.loggers import WandbLogger
from torch.utils.data import DataLoader, random_split
from torch_geometric.loader import DataLoader as PyGDataLoader

from data.dataset import AffinityDataset, MultiTaskDataset
from models.model import ModelConfig
from training.trainer import LigandProteinLightningModule


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    pl.seed_everything(seed, workers=True)


def build_dataloaders(cfg) -> tuple:
    """Constructs train / val / test DataLoaders from config."""
    tasks = cfg.model.tasks

    DatasetClass = MultiTaskDataset if len(tasks) > 1 else AffinityDataset
    common_kwargs = dict(
        max_protein_len=cfg.data.max_protein_len,
        smiles_col=cfg.data.smiles_col,
        sequence_col=cfg.data.sequence_col,
    )

    train_ds = DatasetClass(cfg.data.train_csv, **common_kwargs)
    val_ds   = DatasetClass(cfg.data.val_csv,   **common_kwargs)
    test_ds  = DatasetClass(cfg.data.test_csv,  **common_kwargs)

    loader_kwargs = dict(
        batch_size=cfg.data.batch_size,
        num_workers=cfg.data.num_workers,
        pin_memory=cfg.data.pin_memory,
    )

    train_loader = PyGDataLoader(train_ds, shuffle=True,  **loader_kwargs)
    val_loader   = PyGDataLoader(val_ds,   shuffle=False, **loader_kwargs)
    test_loader  = PyGDataLoader(test_ds,  shuffle=False, **loader_kwargs)

    return train_loader, val_loader, test_loader


def build_callbacks(cfg) -> list:
    callbacks = [
        ModelCheckpoint(
            dirpath=cfg.experiment.checkpoint_dir,
            filename=f"{cfg.experiment.name}-{{epoch:02d}}-{{val/total:.4f}}",
            monitor="val/total",
            mode="min",
            save_top_k=3,
            save_last=True,
        ),
        EarlyStopping(
            monitor="val/total",
            patience=10,
            mode="min",
        ),
        LearningRateMonitor(logging_interval="step"),
        RichProgressBar(),
    ]
    return callbacks


def build_logger(cfg):
    if cfg.wandb.enabled:
        return WandbLogger(
            project=cfg.wandb.project,
            entity=cfg.wandb.entity,
            name=cfg.experiment.name,
            tags=list(cfg.wandb.tags),
        )
    return None


def main(cfg) -> None:
    seed_everything(cfg.experiment.seed)
    os.makedirs(cfg.experiment.log_dir, exist_ok=True)
    os.makedirs(cfg.experiment.checkpoint_dir, exist_ok=True)

    model_config = ModelConfig(
        **{k: v for k, v in cfg.model.items() if hasattr(ModelConfig, k)}
    )

    module = LigandProteinLightningModule(
        model_config=model_config,
        loss_config=OmegaConf.to_container(cfg.loss, resolve=True),
        lr=cfg.training.lr,
        weight_decay=cfg.training.weight_decay,
        warmup_steps=cfg.training.warmup_steps,
        max_steps=cfg.training.max_steps,
    )

    print(f"\nModel parameters (trainable): {module.model.num_parameters():,}")

    train_loader, val_loader, test_loader = build_dataloaders(cfg)

    trainer = pl.Trainer(
        max_steps=cfg.training.max_steps,
        accelerator=cfg.training.accelerator,
        devices=cfg.training.devices,
        precision=cfg.training.precision,
        accumulate_grad_batches=cfg.training.accumulate_grad_batches,
        gradient_clip_val=cfg.training.gradient_clip,
        val_check_interval=cfg.training.val_check_interval,
        log_every_n_steps=cfg.training.log_every_n_steps,
        callbacks=build_callbacks(cfg),
        logger=build_logger(cfg),
        default_root_dir=cfg.experiment.log_dir,
    )

    trainer.fit(module, train_loader, val_loader)
    trainer.test(module, test_loader, ckpt_path="best")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train the LigandProteinModel.")
    parser.add_argument(
        "--config",
        default="configs/default.yaml",
        help="Path to YAML config file.",
    )
    parser.add_argument(
        "overrides",
        nargs="*",
        help="Dot-notation config overrides, e.g. training.lr=5e-4",
    )
    args = parser.parse_args()

    base_cfg = OmegaConf.load(args.config)
    override_cfg = OmegaConf.from_dotlist(args.overrides)
    cfg = OmegaConf.merge(base_cfg, override_cfg)

    print(OmegaConf.to_yaml(cfg))
    main(cfg)
