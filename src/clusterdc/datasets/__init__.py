"""Example datasets bundled with ClusterDC.

========================  =====================================================
``load_joints(1000)``      1 000 synthetic joint orientations (dip, dip_direction)
``load_joints(5000)``      5 000 synthetic joint orientations (dip, dip_direction)
``load_pacmap_training``   18 704-point 2-D PaCMAP embedding (x, y)
``load_bimodal``           240-point 2-D bimodal sample (x, y)
========================  =====================================================
"""

from __future__ import annotations

from importlib import resources

import pandas as pd

__all__ = ["load_joints", "load_pacmap_training", "load_bimodal", "list_datasets"]

_FILES = {
    "joints_1000": "joints_1000.csv",
    "joints_5000": "joints_5000.csv",
    "pacmap_training": "pacmap_training.csv",
    "bimodal": "bimodal.csv",
}


def list_datasets() -> list[str]:
    """Names of the bundled datasets."""
    return list(_FILES)


def _read(name: str) -> pd.DataFrame:
    with resources.files(__name__).joinpath(_FILES[name]).open("r", encoding="utf-8") as fh:
        return pd.read_csv(fh)


def load_joints(n: int = 1000) -> pd.DataFrame:
    """Synthetic joint sets as a DataFrame with ``dip`` and ``dip_direction`` columns (degrees)."""
    if n not in (1000, 5000):
        raise ValueError("n must be 1000 or 5000")
    return _read(f"joints_{n}").rename(columns={"dip direction": "dip_direction"})


def load_pacmap_training() -> pd.DataFrame:
    """A 2-D PaCMAP embedding with columns ``x`` and ``y``."""
    return _read("pacmap_training").rename(columns={"PaCMAP_X": "x", "PaCMAP_Y": "y"})


def load_bimodal() -> pd.DataFrame:
    """A 2-D bimodal sample with columns ``x`` and ``y``."""
    return _read("bimodal")
