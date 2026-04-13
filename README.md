# LigandProteinModel

A multi-task ligand-protein reasoning model using a Hybrid GNN + Transformer architecture.

## Architecture

```
Ligand (SMILES) ──► RDKit Graph ──► GATv2 GNN Encoder ──────────────────┐
                                                                          ▼
                                                               Cross-Attention Fusion
                                                                          ▼
Protein (sequence) ──► ESM-2 Encoder ──► Transformer Encoder ───────────┘
                                                                          ▼
                                                             Multi-Task Prediction Heads
                                                              ├─ Binding Affinity (reg.)
                                                              ├─ Binding Site (clf.)
                                                              └─ ADMET Properties
```

## Tasks
- **Binding affinity prediction** — regression (pKd / pIC50)
- **Virtual screening** — ranking ligands for a protein target
- **ADMET properties** — solubility, permeability, toxicity, metabolic stability

## Datasets
| Dataset    | Task               | URL |
|------------|--------------------|-----|
| PDBbind    | Affinity           | http://www.pdbbind.org.cn |
| BindingDB  | Affinity           | https://www.bindingdb.org |
| ChEMBL     | Multi-property     | https://www.ebi.ac.uk/chembl |
| DUD-E      | Virtual screening  | http://dude.docking.org |

## Setup

```bash
# Install dependencies
pip install -r requirements.txt

# Download data
python data/download.py --dataset pdbbind --output data/raw/

# Preprocess
python data/preprocessing.py --input data/raw/ --output data/processed/

# Train
python train.py --config configs/default.yaml
```

## Project Structure

```
LigandProteinModel/
├── data/
│   ├── download.py          # Dataset download scripts
│   ├── preprocessing.py     # SMILES → graph, sequence → tokens
│   └── dataset.py           # PyTorch Dataset classes
├── models/
│   ├── ligand_gnn.py        # GATv2 ligand graph encoder
│   ├── protein_encoder.py   # ESM-2 protein sequence encoder
│   ├── fusion.py            # Cross-attention ligand–protein fusion
│   ├── heads.py             # Multi-task prediction heads
│   └── model.py             # Full model combining all components
├── training/
│   ├── trainer.py           # PyTorch Lightning training module
│   └── losses.py            # Multi-task loss balancing
├── evaluation/
│   └── metrics.py           # RMSE, AUC, Spearman, etc.
├── configs/
│   └── default.yaml         # Experiment configuration
├── notebooks/               # EDA and analysis notebooks
├── train.py                 # Main training entry point
└── requirements.txt
```

## Key Design Choices

- **No 3D structures required** — works from SMILES + sequence, enabling large-scale training
- **Pretrained ESM-2** — leverages evolutionary information without needing structural data
- **GATv2 GNN** — captures atomic-level bonding patterns and local chemistry
- **Cross-attention fusion** — learns which protein residues are relevant to each ligand atom
- **Multi-task learning** — shared representations improve generalization across related tasks
