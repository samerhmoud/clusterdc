"""Orientation data on the sphere: planes given as dip / dip direction (degrees).

Planes are represented by the upper-hemisphere unit normal
``(sin δ sin α, sin δ cos α, cos δ)`` for dip ``δ`` and dip direction ``α``
(x = east, y = north, z = up). A normal and its opposite describe the same
plane, so normals with ``z < 0`` are flipped.
"""

from __future__ import annotations

from typing import Optional

import numpy as np


def dip_direction_from_strike(strike) -> np.ndarray:
    """Dip direction (degrees) of planes given by right-hand-rule strike."""
    return (np.asarray(strike, dtype=np.float64) + 90.0) % 360.0


def strike_from_dip_direction(dip_direction) -> np.ndarray:
    """Right-hand-rule strike (degrees) of planes given by dip direction."""
    return (np.asarray(dip_direction, dtype=np.float64) - 90.0) % 360.0


def to_unit_vectors(dip, dip_direction) -> np.ndarray:
    """(n, 3) unit normals of planes, flipped to the upper hemisphere (z ≥ 0)."""
    dd = np.radians(np.asarray(dip_direction, dtype=np.float64))
    d = np.radians(np.asarray(dip, dtype=np.float64))
    x = np.sin(d) * np.sin(dd)
    y = np.sin(d) * np.cos(dd)
    z = np.cos(d)
    flip = z < 0
    x = np.where(flip, -x, x)
    y = np.where(flip, -y, y)
    z = np.where(flip, -z, z)
    v = np.vstack([x, y, z]).T
    norms = np.linalg.norm(v, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    return v / norms


def from_unit_vectors(vectors) -> tuple[np.ndarray, np.ndarray]:
    """Dip and dip direction (degrees) of planes with the given normals (either sign)."""
    v = np.atleast_2d(np.asarray(vectors, dtype=np.float64))
    x, y, z = v[:, 0].copy(), v[:, 1].copy(), v[:, 2].copy()
    upper = z > 0
    x[upper], y[upper], z[upper] = -x[upper], -y[upper], -z[upper]
    dip = np.degrees(np.arccos(np.clip(-z, 0.0, 1.0)))
    pole_trend = np.degrees(np.arctan2(x, y)) % 360.0
    dip_direction = (pole_trend + 180.0) % 360.0
    return dip, dip_direction


def coherent_hemisphere(vectors, labels: Optional[np.ndarray] = None, n_clusters: int = 0) -> np.ndarray:
    """Flip normals so each cluster (or the whole set) points to one side of its mean.

    With ``labels`` and ``n_clusters > 0``, normals of cluster c are flipped
    towards cluster c's mean and unlabelled ones (-1) towards the overall mean;
    otherwise all normals are flipped towards the overall mean. Clusters that
    straddle the horizontal plane then stay together.
    """
    vecs = np.asarray(vectors, dtype=np.float64)
    if len(vecs) == 0:
        return np.ascontiguousarray(vecs)
    out = vecs.copy()
    labels = np.asarray(labels) if labels is not None else np.zeros(0, dtype=int)
    if n_clusters > 0 and len(labels) == len(vecs):
        for k in range(n_clusters):
            mask = labels == k
            if not np.any(mask):
                continue
            mean_dir = out[mask].sum(axis=0)
            norm = np.linalg.norm(mean_dir)
            if norm < 1e-10:
                continue
            dot = out[mask] @ (mean_dir / norm)
            out[mask] = np.where((dot < 0)[:, None], -out[mask], out[mask])
        noise = labels == -1
        if np.any(noise):
            mean_dir = out.sum(axis=0)
            norm = np.linalg.norm(mean_dir)
            if norm >= 1e-10:
                dot = out[noise] @ (mean_dir / norm)
                out[noise] = np.where((dot < 0)[:, None], -out[noise], out[noise])
    else:
        mean_dir = out.sum(axis=0)
        norm = np.linalg.norm(mean_dir)
        if norm >= 1e-10:
            dot = out @ (mean_dir / norm)
            out = np.where((dot < 0)[:, None], -out, out)
    out = np.ascontiguousarray(out, dtype=np.float64)
    return out / np.maximum(np.linalg.norm(out, axis=1, keepdims=True), 1e-12)


def mean_orientation(dip, dip_direction, weights=None) -> tuple[float, float]:
    """Weighted mean plane (dip, dip direction) of a set of planes, using hemisphere-coherent normals."""
    v = coherent_hemisphere(to_unit_vectors(dip, dip_direction))
    w = np.ones(len(v)) if weights is None else np.asarray(weights, dtype=np.float64)
    s = (v * w[:, None]).sum(axis=0)
    r = np.linalg.norm(s)
    if r < 1e-10:
        return float("nan"), float("nan")
    dip_m, dd_m = from_unit_vectors(s / r)
    return float(dip_m[0]), float(dd_m[0])


def angular_distance(dip1, dip_direction1, dip2, dip_direction2) -> np.ndarray:
    """Acute angle (degrees) between planes."""
    v1 = to_unit_vectors(dip1, dip_direction1)
    v2 = to_unit_vectors(dip2, dip_direction2)
    return np.degrees(np.arccos(np.clip(np.abs((v1 * v2).sum(axis=1)), 0.0, 1.0)))
