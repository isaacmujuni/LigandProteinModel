"""
PyTorch Dataset classes for ligand-protein learning tasks.
"""

from __future__ import annotations

import os
from typing import Callable, Optional

import pandas as pd
import torch
from torch.utils.data import Dataset
from torch_geometric.data import Data, Dataset as PyGDataset

from .preprocessing import smiles_to_graph, sequence_to_tokens


class LigandProteinDataset(PyGDataset):
    """
    Base PyTorch Geometric dataset for ligand-protein pairs.

    Expects a CSV with at minimum:
        smiles      : ligand SMILES string
        sequence    : protein amino acid sequence
        affinity    : binding affinity label (pKd / pIC50), optional
    """

    def __init__(
        self,
        csv_path: str,
        root: str,
        max_protein_len: int = 1024,
        transform: Optional[Callable] = None,
        pre_transform: Optional[Callable] = None,
    ):
        self.csv_path = csv_path
        self.max_protein_len = max_protein_len
        self.df = pd.read_csv(csv_path).reset_index(drop=True)
        super().__init__(root, transform, pre_transform)

    @property
    def raw_file_names(self) -> list[str]:
        return [os.path.basename(self.csv_path)]

    @property
    def processed_file_names(self) -> list[str]:
        return [f"data_{i}.pt" for i in range(len(self.df))]

    def download(self):
        pass

    def process(self):
        for idx, row in self.df.iterrows():
            graph = smiles_to_graph(row["smiles"])
            if graph is None:
                graph = Data(
                    x=torch.zeros((1, 78), dtype=torch.float),
                    edge_index=torch.zeros((2, 0), dtype=torch.long),
                )

            protein_tokens = sequence_to_tokens(
                row["sequence"], max_length=self.max_protein_len
            )
            graph.protein_input_ids = protein_tokens["input_ids"]
            graph.protein_attention_mask = protein_tokens["attention_mask"]

            if "affinity" in row:
                graph.y_affinity = torch.tensor([row["affinity"]], dtype=torch.float)

            if self.pre_transform is not None:
                graph = self.pre_transform(graph)

            torch.save(graph, os.path.join(self.processed_dir, f"data_{idx}.pt"))

    def len(self) -> int:
        return len(self.df)

    def get(self, idx: int) -> Data:
        return torch.load(os.path.join(self.processed_dir, f"data_{idx}.pt"))


class AffinityDataset(Dataset):
    """
    Lightweight in-memory dataset for binding affinity prediction.
    Skips PyG disk caching — suitable for smaller datasets (<100k samples).
    """

    def __init__(
        self,
        csv_path: str,
        max_protein_len: int = 1024,
        smiles_col: str = "smiles",
        sequence_col: str = "sequence",
        label_col: str = "affinity",
    ):
        self.df = pd.read_csv(csv_path).reset_index(drop=True)
        self.max_protein_len = max_protein_len
        self.smiles_col = smiles_col
        self.sequence_col = sequence_col
        self.label_col = label_col

        self._graphs: list[Optional[Data]] = [None] * len(self.df)
        self._tokens: list[Optional[dict]] = [None] * len(self.df)

    def __len__(self) -> int:
        return len(self.df)

    def __getitem__(self, idx: int) -> dict:
        row = self.df.iloc[idx]

        if self._graphs[idx] is None:
            self._graphs[idx] = smiles_to_graph(row[self.smiles_col])
        graph = self._graphs[idx]

        if self._tokens[idx] is None:
            self._tokens[idx] = sequence_to_tokens(
                row[self.sequence_col], max_length=self.max_protein_len
            )
        tokens = self._tokens[idx]

        sample = {
            "graph": graph,
            "protein_input_ids": tokens["input_ids"],
            "protein_attention_mask": tokens["attention_mask"],
        }

        if self.label_col in self.df.columns:
            sample["affinity"] = torch.tensor(row[self.label_col], dtype=torch.float)

        return sample


class MultiTaskDataset(Dataset):
    """
    Dataset supporting multiple task labels simultaneously.

    The CSV should have optional columns:
        affinity    : binding affinity (float)
        is_active   : binary activity label (0/1)
        solubility  : log solubility (float)
        permeability: membrane permeability (float)
        toxicity    : binary toxicity (0/1)
    """

    TASK_COLUMNS = ["affinity", "is_active", "solubility", "permeability", "toxicity"]

    def __init__(
        self,
        csv_path: str,
        max_protein_len: int = 1024,
        smiles_col: str = "smiles",
        sequence_col: str = "sequence",
    ):
        self.df = pd.read_csv(csv_path).reset_index(drop=True)
        self.max_protein_len = max_protein_len
        self.smiles_col = smiles_col
        self.sequence_col = sequence_col

        self.available_tasks = [c for c in self.TASK_COLUMNS if c in self.df.columns]

    def __len__(self) -> int:
        return len(self.df)

    def __getitem__(self, idx: int) -> dict:
        row = self.df.iloc[idx]

        graph = smiles_to_graph(row[self.smiles_col])
        tokens = sequence_to_tokens(
            row[self.sequence_col], max_length=self.max_protein_len
        )

        sample = {
            "graph": graph,
            "protein_input_ids": tokens["input_ids"],
            "protein_attention_mask": tokens["attention_mask"],
            "labels": {},
        }

        for task in self.available_tasks:
            val = row[task]
            if pd.notna(val):
                sample["labels"][task] = torch.tensor(val, dtype=torch.float)

        return sample
