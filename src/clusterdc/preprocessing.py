"""Preparing tabular data for clustering."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Optional

import numpy as np
import pandas as pd

TRANSFORMS = ("none", "standardize", "log")


def standardize(X) -> np.ndarray:
    """Z-score each column (population standard deviation); constant columns become 0."""
    X = np.asarray(X, dtype=np.float64)
    mean = X.mean(axis=0)
    std = X.std(axis=0)
    std[std == 0] = 1.0
    return (X - mean) / std


def log_transform(X) -> np.ndarray:
    """``log(X − min + 1)`` per column, so every column starts at 0."""
    X = np.asarray(X, dtype=np.float64)
    x_min = np.min(X, axis=0, keepdims=True)
    return np.log(np.maximum(X - x_min + 1.0, 1.0))


def transform(X, method: str = "none") -> np.ndarray:
    """Apply ``"none"``, ``"standardize"`` or ``"log"`` to the columns of ``X``."""
    if method not in TRANSFORMS:
        raise ValueError(f"method must be one of {TRANSFORMS}")
    if method == "standardize":
        return standardize(X)
    if method == "log":
        return log_transform(X)
    return np.asarray(X, dtype=np.float64).copy()


def numeric_matrix(
    df: pd.DataFrame, columns: Optional[Sequence[str]] = None, dropna: bool = True
) -> tuple[np.ndarray, list[str], np.ndarray]:
    """Numeric matrix from DataFrame columns.

    Non-numeric entries become NaN; with ``dropna`` rows containing any NaN are
    removed. ``columns`` defaults to every column that is mostly numeric.

    Returns
    -------
    X : (n_valid, d) float array
    names : column names used
    valid : (len(df),) bool mask of the rows kept
    """
    if columns is None:
        columns = [c for c in df.columns if pd.to_numeric(df[c], errors="coerce").notna().mean() >= 0.5]
        if not columns:
            raise ValueError("no numeric columns found")
    else:
        missing = [c for c in columns if c not in df.columns]
        if missing:
            raise KeyError(f"columns not found: {missing}")
    num = df[list(columns)].apply(pd.to_numeric, errors="coerce")
    arr = num.to_numpy(dtype=np.float64)
    valid = np.all(np.isfinite(arr), axis=1) if dropna else np.ones(len(arr), dtype=bool)
    return arr[valid], [str(c) for c in columns], valid


def classify_column(series: pd.Series) -> tuple[str, np.ndarray, np.ndarray]:
    """``("continuous" | "categorical", values, valid_mask)`` for colouring by a column.

    Columns that are less than half numeric are categorical; numeric columns
    with at most 15 distinct values are categorical too.
    """
    n = len(series)
    if n == 0:
        return "categorical", np.array([]), np.array([], dtype=bool)
    numeric = pd.to_numeric(series, errors="coerce")
    valid = numeric.notna().to_numpy(dtype=bool)
    if int(valid.sum()) < n * 0.5:
        valid = ~series.isna().to_numpy(dtype=bool)
        return "categorical", np.where(valid, series.astype(str).to_numpy(), ""), valid
    vals = np.asarray(numeric.to_numpy(), dtype=float)
    n_uniq = len(np.unique(vals[valid]))
    return ("continuous", vals, valid) if n_uniq > 15 else ("categorical", vals, valid)
