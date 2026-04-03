"""Metrics, confusion matrix, ROC — evaluation helpers."""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any, Dict, List, Tuple

import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import (
    accuracy_score,
    auc,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)

logger = logging.getLogger(__name__)


def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray, y_proba: np.ndarray) -> Dict[str, float]:
    """Return accuracy, precision, recall, F1, ROC-AUC for binary classification."""
    out = {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "roc_auc": float(roc_auc_score(y_true, y_proba)),
    }
    return out


def print_evaluation_report(
    name: str,
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_proba: np.ndarray,
) -> Dict[str, Any]:
    """Log metrics and classification report; return structured dict."""
    metrics = compute_metrics(y_true, y_pred, y_proba)
    cm = confusion_matrix(y_true, y_pred)
    report = classification_report(y_true, y_pred, digits=4)

    logger.info("=== %s ===", name)
    logger.info(
        "Accuracy: %.4f | Precision: %.4f | Recall: %.4f | F1: %.4f | ROC-AUC: %.4f",
        metrics["accuracy"],
        metrics["precision"],
        metrics["recall"],
        metrics["f1"],
        metrics["roc_auc"],
    )
    logger.info("Confusion matrix:\n%s", cm)
    logger.info("Classification report:\n%s", report)

    return {
        "model": name,
        "metrics": metrics,
        "confusion_matrix": cm.tolist(),
        "classification_report": report,
    }


def plot_roc_curve(
    y_true: np.ndarray,
    y_proba: np.ndarray,
    title: str,
    save_path: Path | None = None,
) -> Tuple[np.ndarray, np.ndarray, float]:
    """Plot ROC curve; optionally save figure."""
    fpr, tpr, _ = roc_curve(y_true, y_proba)
    roc_auc = auc(fpr, tpr)

    plt.figure(figsize=(8, 6))
    plt.plot(fpr, tpr, lw=2, label=f"ROC curve (AUC = {roc_auc:.4f})")
    plt.plot([0, 1], [0, 1], "k--", lw=1)
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title(title)
    plt.legend(loc="lower right")
    plt.tight_layout()
    if save_path:
        save_path.parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(save_path, dpi=150)
        logger.info("Saved ROC plot to %s", save_path)
    plt.close()
    return fpr, tpr, roc_auc


def save_metrics_json(payload: Dict[str, Any], path: Path) -> None:
    """Write metrics dict to JSON (numpy types converted)."""
    path.parent.mkdir(parents=True, exist_ok=True)

    def convert(o):
        if isinstance(o, (np.floating, np.integer)):
            return float(o) if isinstance(o, np.floating) else int(o)
        if isinstance(o, dict):
            return {k: convert(v) for k, v in o.items()}
        if isinstance(o, list):
            return [convert(x) for x in o]
        return o

    with open(path, "w", encoding="utf-8") as f:
        json.dump(convert(payload), f, indent=2)
    logger.info("Saved metrics to %s", path)
