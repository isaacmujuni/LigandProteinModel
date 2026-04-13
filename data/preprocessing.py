"""
Preprocessing utilities: SMILES → molecular graph, protein sequence → tokens.
"""

from __future__ import annotations

from typing import Optional

import numpy as np
import torch
from torch_geometric.data import Data

try:
    from rdkit import Chem
    from rdkit.Chem import AllChem, Descriptors
    RDKIT_AVAILABLE = True
except ImportError:
    RDKIT_AVAILABLE = False

# ---------------------------------------------------------------------------
# Atom feature helpers
# ---------------------------------------------------------------------------

ATOM_TYPES = ["C", "N", "O", "S", "F", "Si", "P", "Cl", "Br", "Mg", "Na",
              "Ca", "Fe", "As", "Al", "I", "B", "V", "K", "Tl", "Yb", "Sb",
              "Sn", "Ag", "Pd", "Co", "Se", "Ti", "Zn", "H", "Li", "Ge",
              "Cu", "Au", "Ni", "Cd", "In", "Mn", "Zr", "Cr", "Pt", "Hg",
              "Pb", "Unknown"]

HYBRIDIZATION_TYPES = [
    Chem.rdchem.HybridizationType.SP,
    Chem.rdchem.HybridizationType.SP2,
    Chem.rdchem.HybridizationType.SP3,
    Chem.rdchem.HybridizationType.SP3D,
    Chem.rdchem.HybridizationType.SP3D2,
] if RDKIT_AVAILABLE else []

BOND_TYPES = [
    Chem.rdchem.BondType.SINGLE,
    Chem.rdchem.BondType.DOUBLE,
    Chem.rdchem.BondType.TRIPLE,
    Chem.rdchem.BondType.AROMATIC,
] if RDKIT_AVAILABLE else []


def _one_hot(value, choices: list) -> list[int]:
    encoding = [0] * (len(choices) + 1)
    try:
        idx = choices.index(value)
    except ValueError:
        idx = len(choices)  # unknown bucket
    encoding[idx] = 1
    return encoding


def atom_features(atom) -> list[float]:
    """Returns a fixed-length feature vector for an RDKit atom."""
    return (
        _one_hot(atom.GetSymbol(), ATOM_TYPES)
        + _one_hot(atom.GetDegree(), list(range(11)))
        + _one_hot(atom.GetImplicitValence(), list(range(7)))
        + [int(atom.GetIsAromatic())]
        + _one_hot(atom.GetHybridization(), HYBRIDIZATION_TYPES)
        + [atom.GetFormalCharge()]
        + [atom.GetNumRadicalElectrons()]
        + [int(atom.IsInRing())]
    )


def bond_features(bond) -> list[float]:
    """Returns a fixed-length feature vector for an RDKit bond."""
    return (
        _one_hot(bond.GetBondType(), BOND_TYPES)
        + [int(bond.GetIsConjugated())]
        + [int(bond.IsInRing())]
    )


# ---------------------------------------------------------------------------
# SMILES → PyG graph
# ---------------------------------------------------------------------------

def smiles_to_graph(smiles: str) -> Optional[Data]:
    """
    Converts a SMILES string to a PyTorch Geometric Data object.

    Returns None if the SMILES is invalid.
    """
    if not RDKIT_AVAILABLE:
        raise RuntimeError("RDKit is required for SMILES processing.")

    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return None

    mol = Chem.AddHs(mol)
    AllChem.EmbedMolecule(mol, randomSeed=42)
    mol = Chem.RemoveHs(mol)

    atom_feats = [atom_features(atom) for atom in mol.GetAtoms()]
    x = torch.tensor(atom_feats, dtype=torch.float)

    edge_indices = []
    edge_attrs = []
    for bond in mol.GetBonds():
        i, j = bond.GetBeginAtomIdx(), bond.GetEndAtomIdx()
        feats = bond_features(bond)
        edge_indices += [[i, j], [j, i]]
        edge_attrs += [feats, feats]

    if len(edge_indices) == 0:
        edge_index = torch.zeros((2, 0), dtype=torch.long)
        edge_attr = torch.zeros((0, len(bond_features(mol.GetBondWithIdx(0))) if mol.GetNumBonds() > 0 else 6), dtype=torch.float)
    else:
        edge_index = torch.tensor(edge_indices, dtype=torch.long).t().contiguous()
        edge_attr = torch.tensor(edge_attrs, dtype=torch.float)

    return Data(x=x, edge_index=edge_index, edge_attr=edge_attr, smiles=smiles)


# ---------------------------------------------------------------------------
# Protein sequence → tokens
# ---------------------------------------------------------------------------

AMINO_ACIDS = list("ACDEFGHIKLMNPQRSTVWY")
AA_TO_IDX = {aa: i + 1 for i, aa in enumerate(AMINO_ACIDS)}  # 0 = padding
UNKNOWN_AA_IDX = len(AMINO_ACIDS) + 1


def sequence_to_tokens(
    sequence: str,
    max_length: int = 1024,
    pad: bool = True,
) -> dict[str, torch.Tensor]:
    """
    Tokenizes a protein amino acid sequence into integer token IDs.

    Returns a dict with 'input_ids' and 'attention_mask' tensors.
    Note: When using ESM-2, pass the raw sequence directly to the ESM tokenizer
    instead. This function is for lightweight non-ESM baselines.
    """
    sequence = sequence.upper()[:max_length]
    tokens = [AA_TO_IDX.get(aa, UNKNOWN_AA_IDX) for aa in sequence]
    length = len(tokens)

    if pad:
        tokens = tokens + [0] * (max_length - length)
        mask = [1] * length + [0] * (max_length - length)
    else:
        mask = [1] * length

    return {
        "input_ids": torch.tensor(tokens, dtype=torch.long),
        "attention_mask": torch.tensor(mask, dtype=torch.long),
    }


def validate_smiles(smiles: str) -> bool:
    """Returns True if the SMILES string can be parsed by RDKit."""
    if not RDKIT_AVAILABLE:
        raise RuntimeError("RDKit is required.")
    return Chem.MolFromSmiles(smiles) is not None


def validate_sequence(sequence: str) -> bool:
    """Returns True if all characters are valid amino acid codes."""
    return all(aa in AA_TO_IDX or aa == "X" for aa in sequence.upper())
