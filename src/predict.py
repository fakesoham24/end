"""Load saved Pipeline and predict on new rows (used by Streamlit and batch scripts)."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, Dict, Tuple

import joblib
import numpy as np
import pandas as pd

from src.config import ALL_FEATURES, BEST_MODEL_PATH

logger = logging.getLogger(__name__)


def load_model(path: Path | None = None):
    """Load joblib-serialized sklearn Pipeline."""
    path = path or BEST_MODEL_PATH
    if not path.exists():
        raise FileNotFoundError(
            f"No model at {path}. Train first: python -m src.train"
        )
    model = joblib.load(path)
    logger.info("Loaded model from %s", path)
    return model


def predict_subscription(
    model,
    row: Dict[str, Any],
) -> Tuple[str, float]:
    """
    Predict term deposit subscription for one client record.

    Parameters
    ----------
    model : sklearn Pipeline
    row : dict
        Keys must match ALL_FEATURES; values as expected by training (strings for categories).

    Returns
    -------
    label : str
        'Yes' or 'No'
    proba_yes : float
        P(subscribe = yes).
    """
    missing = set(ALL_FEATURES) - set(row.keys())
    if missing:
        raise ValueError(f"Missing features: {missing}")

    X = pd.DataFrame([{k: row[k] for k in ALL_FEATURES}])
    proba = model.predict_proba(X)[0, 1]
    pred = int(model.predict(X)[0])
    label = "Yes" if pred == 1 else "No"
    return label, float(proba)


def predict_batch(model, df: pd.DataFrame) -> Tuple[np.ndarray, np.ndarray]:
    """Return predictions and positive-class probabilities for a DataFrame."""
    X = df[ALL_FEATURES]
    y_pred = model.predict(X)
    y_proba = model.predict_proba(X)[:, 1]
    return y_pred, y_proba
