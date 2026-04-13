"""
Evaluation metrics for ligand-protein prediction tasks.

Affinity regression:
    RMSE, MAE, Pearson r, Spearman ρ, R²

Virtual screening / classification:
    AUROC, AUPRC, EF1% (Enrichment Factor at 1%), Bedroc
"""

from __future__ import annotations

import numpy as np
from scipy import stats
from sklearn.metrics import (
    average_precision_score,
    mean_absolute_error,
    mean_squared_error,
    r2_score,
    roc_auc_score,
)


# ---------------------------------------------------------------------------
# Regression
# ---------------------------------------------------------------------------

def rmse(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    return float(np.sqrt(mean_squared_error(y_true, y_pred)))


def mae(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    return float(mean_absolute_error(y_true, y_pred))


def pearson_r(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    r, _ = stats.pearsonr(y_true, y_pred)
    return float(r)


def spearman_rho(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    rho, _ = stats.spearmanr(y_true, y_pred)
    return float(rho)


def r_squared(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    return float(r2_score(y_true, y_pred))


class AffinityMetrics:
    """Aggregates all regression metrics for binding affinity."""

    @staticmethod
    def compute(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
        return {
            "rmse": rmse(y_true, y_pred),
            "mae": mae(y_true, y_pred),
            "pearson_r": pearson_r(y_true, y_pred),
            "spearman_rho": spearman_rho(y_true, y_pred),
            "r2": r_squared(y_true, y_pred),
        }


# ---------------------------------------------------------------------------
# Classification / Virtual Screening
# ---------------------------------------------------------------------------

def auroc(y_true: np.ndarray, y_score: np.ndarray) -> float:
    return float(roc_auc_score(y_true, y_score))


def auprc(y_true: np.ndarray, y_score: np.ndarray) -> float:
    return float(average_precision_score(y_true, y_score))


def enrichment_factor(
    y_true: np.ndarray,
    y_score: np.ndarray,
    fraction: float = 0.01,
) -> float:
    """
    Enrichment Factor at `fraction` of the ranked list.

    EF = (actives in top X%) / (total actives) / fraction
    """
    n = len(y_true)
    n_selected = max(1, int(np.floor(fraction * n)))
    sorted_idx = np.argsort(-y_score)
    top_actives = y_true[sorted_idx[:n_selected]].sum()
    total_actives = y_true.sum()
    if total_actives == 0:
        return 0.0
    return float((top_actives / total_actives) / fraction)


def bedroc(
    y_true: np.ndarray,
    y_score: np.ndarray,
    alpha: float = 20.0,
) -> float:
    """
    BEDROC (Boltzmann-Enhanced Discrimination of Receiver Operating
    Characteristic). Standard alpha=20 corresponds to ~EF1%.
    """
    n = len(y_true)
    n_actives = int(y_true.sum())
    if n_actives == 0 or n_actives == n:
        return float(n_actives == n)

    ra = n_actives / n
    sorted_idx = np.argsort(-y_score)
    ranks = np.where(y_true[sorted_idx] == 1)[0] + 1  # 1-indexed

    ri_sum = np.exp(-alpha * ranks / n).sum()
    ri_max = ra * (1 - np.exp(-alpha)) / (np.exp(alpha / n) - 1)
    ri_min = ra * (1 - np.exp(-alpha * ra)) / (np.exp(alpha / n) - 1)

    bedroc_score = (ri_sum / ri_max) * (ra * np.sinh(alpha / 2)) / (np.cosh(alpha / 2) - np.cosh(alpha / 2 - alpha * ra)) + 1 / (1 - np.exp(alpha * (1 - ra)))
    return float(np.clip(bedroc_score, 0.0, 1.0))


class ScreeningMetrics:
    """Aggregates all virtual screening metrics."""

    @staticmethod
    def compute(y_true: np.ndarray, y_score: np.ndarray) -> dict[str, float]:
        return {
            "auroc": auroc(y_true, y_score),
            "auprc": auprc(y_true, y_score),
            "ef1": enrichment_factor(y_true, y_score, fraction=0.01),
            "ef5": enrichment_factor(y_true, y_score, fraction=0.05),
            "bedroc": bedroc(y_true, y_score),
        }


# ---------------------------------------------------------------------------
# Unified dispatcher
# ---------------------------------------------------------------------------

REGRESSION_TASKS = {"affinity", "solubility", "permeability"}
CLASSIFICATION_TASKS = {"is_active", "toxicity"}


def compute_metrics(
    y_pred: np.ndarray,
    y_true: np.ndarray,
    task: str = "affinity",
) -> dict[str, float]:
    """
    Dispatches to the right metrics based on task name.

    Args:
        y_pred: Model output scores or predictions (1D array).
        y_true: Ground-truth labels (1D array).
        task:   Task name — one of the REGRESSION_TASKS or CLASSIFICATION_TASKS.

    Returns:
        Dict of metric name → float value.
    """
    if task in REGRESSION_TASKS:
        return AffinityMetrics.compute(y_true, y_pred)
    elif task in CLASSIFICATION_TASKS:
        return ScreeningMetrics.compute(y_true, y_pred)
    else:
        raise ValueError(
            f"Unknown task '{task}'. "
            f"Supported: {REGRESSION_TASKS | CLASSIFICATION_TASKS}"
        )
