"""Preprocessing: outlier handling, imputation, encoding, scaling — sklearn Pipeline."""

from __future__ import annotations

import numpy as np
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.base import BaseEstimator, TransformerMixin

from src.config import CATEGORICAL_FEATURES, NUMERIC_FEATURES


def _make_onehot_encoder() -> OneHotEncoder:
    """OneHotEncoder dense output; compatible with sklearn < 1.2 (sparse) and >= 1.2 (sparse_output)."""
    try:
        return OneHotEncoder(handle_unknown="ignore", sparse_output=False)
    except TypeError:
        return OneHotEncoder(handle_unknown="ignore", sparse=False)


class QuantileClipper(BaseEstimator, TransformerMixin):
    """
    Clip numeric columns to train-set quantiles to reduce outlier impact.

    Fits lower/upper quantiles per column on training data only.
    """

    def __init__(self, lower_q: float = 0.01, upper_q: float = 0.99):
        self.lower_q = lower_q
        self.upper_q = upper_q

    def fit(self, X, y=None):
        X = np.asarray(X, dtype=float)
        self.lower_ = np.quantile(X, self.lower_q, axis=0)
        self.upper_ = np.quantile(X, self.upper_q, axis=0)
        return self

    def transform(self, X):
        X = np.asarray(X, dtype=float)
        return np.clip(X, self.lower_, self.upper_)

    def get_feature_names_out(self, input_features=None):
        """Pass through feature names for sklearn Pipeline / ColumnTransformer."""
        if input_features is None:
            raise ValueError("input_features is required")
        return np.asarray(input_features, dtype=object)


def build_preprocessor(
    clip_quantiles: tuple = (0.01, 0.99),
) -> ColumnTransformer:
    """
    Build preprocessing for numeric (clip + impute + scale) and categorical (impute + OHE).

    Uses OneHotEncoder with handle_unknown='ignore' for production safety on new categories.
    """
    lower_q, upper_q = clip_quantiles
    numeric_pipeline = Pipeline(
        steps=[
            ("clip", QuantileClipper(lower_q=lower_q, upper_q=upper_q)),
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )

    categorical_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            (
                "onehot",
                _make_onehot_encoder(),
            ),
        ]
    )

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", numeric_pipeline, NUMERIC_FEATURES),
            ("cat", categorical_pipeline, CATEGORICAL_FEATURES),
        ],
        remainder="drop",
    )
    return preprocessor
