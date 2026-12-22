"""Reading orientation and tabular data from CSV files."""

from __future__ import annotations

import os
from collections.abc import Sequence
from typing import Optional, Union

import numpy as np
import pandas as pd

from .orientation import dip_direction_from_strike
from .preprocessing import numeric_matrix

PathLike = Union[str, "os.PathLike[str]"]

_DIP_NAMES = ("dip",)
_DIP_DIRECTION_NAMES = ("dip direction", "dip_direction", "dipdirection", "dip dir", "dip_dir", "dipdir")
_STRIKE_NAMES = ("strike",)


def _find(columns: Sequence[str], names: Sequence[str]) -> Optional[str]:
    lowered = {str(c).strip().lower(): c for c in columns}
    for name in names:
        if name in lowered:
            return lowered[name]
    return None


def read_orientations(
    path_or_df: Union[PathLike, pd.DataFrame],
    dip: Optional[str] = None,
    dip_direction: Optional[str] = None,
    strike: Optional[str] = None,
    **read_csv_kwargs,
) -> pd.DataFrame:
    """Read planes from a CSV file (or DataFrame) into ``dip`` / ``dip_direction`` columns.

    Columns are found by name (case-insensitive: "dip"; "dip direction",
    "dip_direction", "dipdir", …; or "strike" with the right-hand rule) unless
    given explicitly. Rows with a missing or non-numeric orientation are
    dropped; every other column is kept unchanged.
    """
    df = path_or_df.copy() if isinstance(path_or_df, pd.DataFrame) else pd.read_csv(path_or_df, **read_csv_kwargs)
    cols = list(df.columns)
    dip = dip or _find(cols, _DIP_NAMES)
    if dip is None:
        raise KeyError("no dip column found; pass dip='<column>'")
    if dip_direction is None and strike is None:
        dip_direction = _find(cols, _DIP_DIRECTION_NAMES)
        if dip_direction is None:
            strike = _find(cols, _STRIKE_NAMES)
    if dip_direction is None and strike is None:
        raise KeyError("no dip direction or strike column found; pass dip_direction= or strike=")
    second = dip_direction if dip_direction is not None else strike
    for col in (dip, second):
        if col not in df.columns:
            raise KeyError(f"column {col!r} not found")
    if dip == second:
        raise ValueError("dip and dip direction must be different columns")

    d = pd.to_numeric(df[dip], errors="coerce")
    s = pd.to_numeric(df[second], errors="coerce")
    valid = (d.notna() & s.notna()).to_numpy()
    if not valid.any():
        raise ValueError("no rows with numeric dip and dip direction")
    out = df.loc[valid].drop(columns=[dip, second]).reset_index(drop=True)
    dd = s[valid].to_numpy(dtype=float)
    dd = dip_direction_from_strike(dd) if dip_direction is None else dd % 360.0
    out.insert(0, "dip_direction", dd)
    out.insert(0, "dip", d[valid].to_numpy(dtype=float))
    return out


def read_table(
    path_or_df: Union[PathLike, pd.DataFrame], columns: Optional[Sequence[str]] = None, **read_csv_kwargs
) -> tuple[np.ndarray, list[str], pd.DataFrame]:
    """Numeric feature matrix from a CSV file (or DataFrame).

    ``columns`` defaults to the mostly numeric columns. Rows with a missing or
    non-numeric value in any of them are dropped.

    Returns ``(X, names, rows)`` where ``rows`` is the kept part of the table.
    """
    df = path_or_df if isinstance(path_or_df, pd.DataFrame) else pd.read_csv(path_or_df, **read_csv_kwargs)
    X, names, valid = numeric_matrix(df, columns)
    if len(X) == 0:
        raise ValueError("no complete numeric rows")
    return X, names, df.loc[np.asarray(valid)].reset_index(drop=True)
