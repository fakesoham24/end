"""Load and validate the Bank Marketing dataset."""

from __future__ import annotations

import logging
from typing import Tuple

import pandas as pd

from src.config import ALL_FEATURES, DATA_FILE, TARGET_COL

logger = logging.getLogger(__name__)


def load_raw_data(path=None, sep: str = ";") -> pd.DataFrame:
    """
    Load bank marketing CSV (semicolon-separated by default).

    Parameters
    ----------
    path : pathlib.Path, optional
        Defaults to config DATA_FILE.
    sep : str
        Delimiter (UCI export uses ';').

    Returns
    -------
    pd.DataFrame
        Raw data with expected columns.
    """
    path = path or DATA_FILE
    if not path.exists():
        raise FileNotFoundError(
            f"Dataset not found at {path}. Place bank-full.csv under data/."
        )
    df = pd.read_csv(path, sep=sep)
    expected = set(ALL_FEATURES + [TARGET_COL])
    missing = expected - set(df.columns)
    if missing:
        raise ValueError(f"Missing columns: {missing}")
    logger.info("Loaded %d rows, %d columns from %s", len(df), df.shape[1], path)
    return df


def load_features_and_target(df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.Series]:
    """
    Split features and binary target (y: yes/no -> 1/0).

    Returns
    -------
    X : pd.DataFrame
    y : pd.Series of int in {0, 1}
    """
    X = df[ALL_FEATURES].copy()
    y = (df[TARGET_COL].astype(str).str.lower() == "yes").astype(int)
    return X, y


def data_summary(df: pd.DataFrame) -> dict:
    """Return shape, dtypes, missing counts, and nunique per column (for EDA reports)."""
    summary = {
        "shape": {"rows": int(df.shape[0]), "columns": int(df.shape[1])},
        "dtypes": {c: str(t) for c, t in df.dtypes.items()},
        "missing": df.isna().sum().to_dict(),
        "nunique": df.nunique().to_dict(),
    }
    return summary
