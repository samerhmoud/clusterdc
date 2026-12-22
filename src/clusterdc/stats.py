"""Per-cluster statistics: centres in the embedding, mean orientations, variable summaries.

Samples labelled -1 (greyed as uncertain) are excluded everywhere.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Optional

import numpy as np
import pandas as pd

from .orientation import coherent_hemisphere, from_unit_vectors, to_unit_vectors


def _labels(labels, n_clusters: int) -> tuple[np.ndarray, int]:
    lab = np.asarray(labels, dtype=int).ravel()
    return lab, int(n_clusters)


def embedding_centers(
    embedding: np.ndarray,
    labels: np.ndarray,
    n_clusters: int,
    peaks: Optional[np.ndarray] = None,
    membership: Optional[np.ndarray] = None,
    point_density: Optional[np.ndarray] = None,
) -> pd.DataFrame:
    """Cluster centres in the 2-D embedding.

    Columns: ``n``; ``peak_x/peak_y`` (density-weighted centroid of the peak
    contour); ``membership_x/membership_y`` (mean weighted by membership in the
    cluster); ``density_x/density_y`` (mean weighted by KDE density).
    """
    emb = np.asarray(embedding, dtype=np.float64)
    lab, k = _labels(labels, n_clusters)
    rows = []
    for c in range(k):
        mask = lab == c
        row: dict[str, float] = {"cluster": c, "n": int(mask.sum())}
        if peaks is not None and c < len(peaks):
            row["peak_x"], row["peak_y"] = float(peaks[c][0]), float(peaks[c][1])
        else:
            row["peak_x"] = row["peak_y"] = np.nan
        row["membership_x"] = row["membership_y"] = np.nan
        row["density_x"] = row["density_y"] = np.nan
        if mask.any():
            if membership is not None and membership.shape[0] == len(emb) and membership.shape[1] > c:
                w = np.maximum(np.asarray(membership, dtype=np.float64)[mask, c], 1e-12)
                if w.sum() >= 1e-12:
                    m = (emb[mask] * w[:, None]).sum(axis=0) / w.sum()
                    row["membership_x"], row["membership_y"] = float(m[0]), float(m[1])
            if point_density is not None and len(point_density) == len(emb):
                w = np.maximum(np.asarray(point_density, dtype=np.float64), 1e-300)[mask]
                if w.sum() >= 1e-12:
                    m = (emb[mask] * w[:, None]).sum(axis=0) / w.sum()
                    row["density_x"], row["density_y"] = float(m[0]), float(m[1])
        rows.append(row)
    return pd.DataFrame(rows).set_index("cluster")


def _weighted_mean_plane(vecs: np.ndarray, w: np.ndarray) -> tuple[float, float]:
    v = coherent_hemisphere(vecs, np.zeros(len(vecs), dtype=np.int32), 1)
    s = (v * w[:, None]).sum(axis=0)
    r = np.linalg.norm(s)
    if r < 1e-10:
        return np.nan, np.nan
    dip, dd = from_unit_vectors((s / r).reshape(1, 3))
    return float(dip[0]), float(dd[0])


def orientation_centers(
    dip: np.ndarray,
    dip_direction: np.ndarray,
    labels: np.ndarray,
    n_clusters: int,
    membership: Optional[np.ndarray] = None,
    point_density: Optional[np.ndarray] = None,
    embedding: Optional[np.ndarray] = None,
    peaks: Optional[np.ndarray] = None,
) -> pd.DataFrame:
    """Representative orientation of each cluster.

    Columns: ``n``; ``peak_dip/peak_dip_direction`` — the sample with the
    highest KDE density in the cluster (or, without densities, the sample
    closest to the cluster peak in the embedding); ``membership_*`` and
    ``density_*`` — mean planes weighted by membership and by KDE density.
    """
    dip = np.asarray(dip, dtype=np.float64)
    dd = np.asarray(dip_direction, dtype=np.float64)
    lab, k = _labels(labels, n_clusters)
    vecs = to_unit_vectors(dip, dd)
    has_density = point_density is not None and len(point_density) == len(dip)
    dens = np.asarray(point_density, dtype=np.float64) if has_density else None
    memb = (
        np.maximum(np.asarray(membership, dtype=np.float64), 1e-12)
        if membership is not None and membership.shape[0] == len(dip) and membership.shape[1] >= k
        else None
    )
    rows = []
    for c in range(k):
        mask = lab == c
        row: dict[str, float] = {"cluster": c, "n": int(mask.sum())}
        nan2 = (np.nan, np.nan)
        peak, w_memb, w_dens = nan2, nan2, nan2
        if mask.any():
            if dens is not None:
                i = int(np.argmax(np.where(mask, dens, -np.inf)))
                peak = (float(dip[i]), float(dd[i]))
            elif embedding is not None and peaks is not None and c < len(peaks):
                i = int(np.argmin(((np.asarray(embedding) - peaks[c]) ** 2).sum(axis=1)))
                peak = (float(dip[i]), float(dd[i]))
            if memb is not None:
                w_memb = _weighted_mean_plane(vecs[mask], memb[mask, c])
            if dens is not None:
                w_dens = _weighted_mean_plane(vecs[mask], np.maximum(dens, 1e-300)[mask])
        row["peak_dip"], row["peak_dip_direction"] = peak
        row["membership_dip"], row["membership_dip_direction"] = w_memb
        row["density_dip"], row["density_dip_direction"] = w_dens
        rows.append(row)
    return pd.DataFrame(rows).set_index("cluster")


def variable_summary(X, labels, names: Optional[Sequence[str]] = None) -> pd.DataFrame:
    """Count, mean, standard deviation (ddof 0), min, max and median of each variable per cluster.

    Rows are indexed by ``(cluster, statistic)``; cluster -1 holds greyed samples.
    """
    if isinstance(X, pd.DataFrame):
        names = list(X.columns) if names is None else list(names)
        X = X.to_numpy(dtype=float)
    X = np.asarray(X, dtype=np.float64)
    if X.ndim == 1:
        X = X[:, None]
    names = [f"var{i + 1}" for i in range(X.shape[1])] if names is None else list(names)
    lab = np.asarray(labels, dtype=int).ravel()
    if len(lab) != len(X):
        raise ValueError("labels and X must have the same number of rows")
    stats = [
        ("count", lambda a: np.sum(~np.isnan(a), axis=0).astype(float)),
        ("mean", lambda a: np.nanmean(a, axis=0)),
        ("std", lambda a: np.nanstd(a, axis=0)),
        ("min", lambda a: np.nanmin(a, axis=0)),
        ("max", lambda a: np.nanmax(a, axis=0)),
        ("median", lambda a: np.nanmedian(a, axis=0)),
    ]
    rows, index = [], []
    for c in sorted(set(lab.tolist())):
        sub = X[lab == c]
        for name, fn in stats:
            rows.append(fn(sub))
            index.append((c, name))
    return pd.DataFrame(rows, index=pd.MultiIndex.from_tuples(index, names=["cluster", "statistic"]), columns=names)
