"""Extract and plot feature importances from fitted sklearn Pipelines (tree models or linear coef)."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import List, Optional

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.pipeline import Pipeline

logger = logging.getLogger(__name__)


def get_feature_names_from_pipeline(pipe: Pipeline) -> List[str]:
    """Combine numeric + one-hot feature names after ColumnTransformer."""
    pre = pipe.named_steps.get("preprocessor")
    clf_step = pipe.named_steps.get("classifier")
    if pre is None or clf_step is None:
        raise ValueError("Pipeline must have 'preprocessor' and 'classifier' steps.")
    return list(pre.get_feature_names_out())


def extract_importance_vector(pipe: Pipeline) -> Optional[np.ndarray]:
    """Return 1D importance/coef magnitude for binary classifier, or None if unsupported."""
    clf = pipe.named_steps["classifier"]
    if hasattr(clf, "feature_importances_"):
        return np.asarray(clf.feature_importances_, dtype=float)
    if hasattr(clf, "coef_"):
        return np.asarray(np.abs(clf.coef_).ravel(), dtype=float)
    return None


def plot_feature_importance(
    pipe: Pipeline,
    top_n: int = 20,
    save_path: Optional[Path] = None,
) -> pd.DataFrame:
    """
    Build DataFrame of feature vs importance, plot horizontal bar chart for top_n.

    Returns
    -------
    pd.DataFrame with columns feature, importance (sorted descending).
    """
    names = get_feature_names_from_pipeline(pipe)
    imp = extract_importance_vector(pipe)
    if imp is None:
        logger.warning("Classifier has no feature_importances_ or coef_; skipping plot.")
        return pd.DataFrame()

    if len(names) != len(imp):
        logger.warning(
            "Feature name count (%d) != importance length (%d); skipping plot.",
            len(names),
            len(imp),
        )
        return pd.DataFrame()

    df = pd.DataFrame({"feature": names, "importance": imp})
    df = df.sort_values("importance", ascending=False).head(top_n)

    plt.figure(figsize=(10, max(6, top_n * 0.25)))
    plt.barh(df["feature"][::-1], df["importance"][::-1])
    plt.xlabel("Importance")
    plt.title(f"Top {top_n} features")
    plt.tight_layout()
    if save_path:
        save_path.parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(save_path, dpi=150)
        logger.info("Saved feature importance plot to %s", save_path)
    plt.close()
    return df
