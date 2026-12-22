"""Synthetic test data: 2-D Euclidean shapes and clustered plane orientations."""

from __future__ import annotations

from typing import Union

import numpy as np

from .orientation import from_unit_vectors

SHAPES = ("fisher", "anisotropic", "crescent")


# ── Euclidean ───────────────────────────────────────────────────────────────


def make_blobs(
    n_samples: int = 600, n_clusters: int = 3, noise: float = 0.1, random_state: int = 42
) -> tuple[np.ndarray, np.ndarray]:
    """Gaussian blobs (``cluster_std=0.5``) plus isotropic Gaussian jitter of std ``noise``."""
    from sklearn.datasets import make_blobs as _sk_blobs

    X, y = _sk_blobs(n_samples=n_samples, n_features=2, centers=n_clusters, cluster_std=0.5, random_state=random_state)
    rng = np.random.default_rng(random_state)
    X = X + rng.normal(0, noise, X.shape)
    return np.asarray(X, dtype=np.float64), np.asarray(y, dtype=np.int64)


def make_moons(n_samples: int = 600, noise: float = 0.1, random_state: int = 42) -> tuple[np.ndarray, np.ndarray]:
    """Two interleaving half circles."""
    from sklearn.datasets import make_moons as _sk_moons

    X, y = _sk_moons(n_samples=n_samples, noise=noise, random_state=random_state, shuffle=True)
    return np.asarray(X, dtype=np.float64), np.asarray(y, dtype=np.int64)


def make_spirals(
    n_samples: int = 600, n_arms: int = 3, noise: float = 0.1, random_state: int = 42
) -> tuple[np.ndarray, np.ndarray]:
    """``n_arms`` spiral arms of equal size (at least 20 points per arm)."""
    if n_arms < 1:
        raise ValueError("n_arms must be >= 1")
    rng = np.random.default_rng(random_state)
    per_arm = max(20, (n_samples + n_arms - 1) // n_arms)
    sector = 2 * np.pi / n_arms
    all_xy, all_labels = [], []
    for arm in range(n_arms):
        t = np.linspace(0, sector, per_arm) + arm * sector
        r = 0.15 + 1.0 * np.linspace(0, 1, per_arm)
        x = r * np.cos(t) + rng.normal(0, noise, per_arm)
        y = r * np.sin(t) + rng.normal(0, noise, per_arm)
        all_xy.append(np.column_stack([x, y]))
        all_labels.append(np.full(per_arm, arm, dtype=np.int64))
    X, y = np.vstack(all_xy), np.concatenate(all_labels)
    if len(X) > n_samples:
        idx = np.random.default_rng(random_state).choice(len(X), n_samples, replace=False)
        X, y = X[idx], y[idx]
    return X, y


# ── spherical ───────────────────────────────────────────────────────────────


def _rotation_matrix(from_vec: np.ndarray, to_vec: np.ndarray) -> np.ndarray:
    """Rodrigues rotation mapping unit vector ``from_vec`` onto ``to_vec``."""
    cos_a = float(np.clip(np.dot(from_vec, to_vec), -1.0, 1.0))
    if cos_a > 1.0 - 1e-10:
        return np.eye(3)
    if cos_a < -1.0 + 1e-10:
        perp = np.array([1.0, 0.0, 0.0]) if abs(from_vec[0]) < 0.9 else np.array([0.0, 1.0, 0.0])
        axis = np.cross(from_vec, perp)
        axis /= np.linalg.norm(axis)
        K = np.array([[0, -axis[2], axis[1]], [axis[2], 0, -axis[0]], [-axis[1], axis[0], 0]])
        return np.eye(3) + 2.0 * (K @ K)
    axis = np.cross(from_vec, to_vec)
    sin_a = np.linalg.norm(axis)
    axis /= sin_a
    K = np.array([[0, -axis[2], axis[1]], [axis[2], 0, -axis[0]], [-axis[1], axis[0], 0]])
    return np.eye(3) + sin_a * K + (1.0 - cos_a) * (K @ K)


_Z = np.array([0.0, 0.0, 1.0])


def sample_fisher(mu: np.ndarray, kappa: float, n: int, rng: np.random.Generator) -> np.ndarray:
    """``n`` unit vectors from a Fisher distribution (Fisher, Lewis & Embleton 1987, §3.3)."""
    phi = rng.uniform(0.0, 2.0 * np.pi, n)
    if kappa < 1e-6:
        cos_t = rng.uniform(-1.0, 1.0, n)
    else:
        u = rng.uniform(0.0, 1.0, n)
        cos_t = np.clip(1.0 + np.log(u + (1.0 - u) * np.exp(-2.0 * kappa)) / kappa, -1.0, 1.0)
    sin_t = np.sqrt(np.maximum(0.0, 1.0 - cos_t**2))
    pts = np.column_stack([sin_t * np.cos(phi), sin_t * np.sin(phi), cos_t])
    return (_rotation_matrix(_Z, mu) @ pts.T).T


def sample_anisotropic(
    mu: np.ndarray, kappa: float, aspect_ratio: float, orientation_deg: float, n: int, rng: np.random.Generator
) -> np.ndarray:
    """Elongated cluster: anisotropic Gaussian in the tangent plane, wrapped onto the sphere."""
    sigma = 1.0 / np.sqrt(max(kappa, 1e-6))
    sigma_major = sigma * np.sqrt(aspect_ratio)
    sigma_minor = sigma / np.sqrt(aspect_ratio)
    angle = np.radians(orientation_deg)
    u_raw = rng.normal(0.0, sigma_major, n)
    v_raw = rng.normal(0.0, sigma_minor, n)
    u = u_raw * np.cos(angle) - v_raw * np.sin(angle)
    v = u_raw * np.sin(angle) + v_raw * np.cos(angle)
    r = np.sqrt(u**2 + v**2)
    r_clamped = np.minimum(r, np.pi - 1e-6)
    safe_r = np.where(r < 1e-10, 1.0, r)
    pts = np.column_stack([u / safe_r * np.sin(r_clamped), v / safe_r * np.sin(r_clamped), np.cos(r_clamped)])
    pts = pts / np.maximum(np.linalg.norm(pts, axis=1, keepdims=True), 1e-12)
    return (_rotation_matrix(_Z, mu) @ pts.T).T


def sample_crescent(
    mu: np.ndarray, kappa: float, arc_length_deg: float, orientation_deg: float, n: int, rng: np.random.Generator
) -> np.ndarray:
    """Curved cluster spread uniformly along a great-circle arc."""
    arc_half = np.radians(arc_length_deg / 2.0)
    sigma_perp = 1.0 / np.sqrt(max(kappa, 1e-6))
    arc_pos = rng.uniform(-arc_half, arc_half, n)
    perp = rng.normal(0.0, sigma_perp, n)
    pts = np.column_stack([np.sin(arc_pos), perp, np.cos(arc_pos)])
    pts = pts / np.maximum(np.linalg.norm(pts, axis=1, keepdims=True), 1e-12)
    angle = np.radians(orientation_deg)
    Rz = np.array([[np.cos(angle), -np.sin(angle), 0.0], [np.sin(angle), np.cos(angle), 0.0], [0.0, 0.0, 1.0]])
    pts = (Rz @ pts.T).T
    return (_rotation_matrix(_Z, mu) @ pts.T).T


def _lower_pole(dip_deg: float, dip_direction_deg: float) -> np.ndarray:
    d, a = np.radians(dip_deg), np.radians(dip_direction_deg)
    return np.array([-np.sin(d) * np.sin(a), -np.sin(d) * np.cos(a), -np.cos(d)])


def make_orientations(
    n_clusters: int = 3,
    points_per_cluster: int = 60,
    kappa: float = 30.0,
    shape: str = "fisher",
    aspect_ratio: float = 3.0,
    arc_length: float = 120.0,
    noise: float = 0.1,
    size_ratio: float = 1.0,
    random_state: int = 42,
    return_centers: bool = False,
) -> Union[tuple[np.ndarray, np.ndarray], tuple[np.ndarray, np.ndarray, np.ndarray]]:
    """Clustered plane orientations, e.g. synthetic joint sets.

    Cluster means have dip uniform in [15, 75]° and dip direction uniform in
    [0, 360)°. ``noise`` adds that fraction of uniformly distributed planes
    (label -1). With ``size_ratio > 1`` cluster sizes are log-uniform around
    ``points_per_cluster`` spanning that ratio (clipped to 10–500).

    Returns
    -------
    X : (n, 2) array of [dip, dip direction] in degrees
    labels : (n,) int array, -1 for noise
    centers : (n_clusters, 2) array of true [dip, dip direction], if ``return_centers``
    """
    if shape not in SHAPES:
        raise ValueError(f"shape must be one of {SHAPES}")
    if n_clusters < 1 or points_per_cluster < 1:
        raise ValueError("n_clusters and points_per_cluster must be >= 1")
    rng = np.random.default_rng(random_state)
    mean_dips = rng.uniform(15.0, 75.0, n_clusters)
    mean_dirs = rng.uniform(0.0, 360.0, n_clusters)
    orients = rng.uniform(0.0, 360.0, n_clusters)
    if n_clusters > 1 and size_ratio > 1.0:
        log_half = np.log(size_ratio) / 2.0
        raw = points_per_cluster * np.exp(rng.uniform(-log_half, log_half, n_clusters))
        sizes = np.clip(np.round(raw).astype(int), 10, 500)
    else:
        sizes = np.full(n_clusters, points_per_cluster, dtype=int)

    vecs, labels = [], []
    for i in range(n_clusters):
        mu = _lower_pole(mean_dips[i], mean_dirs[i])
        n_i = int(sizes[i])
        if shape == "anisotropic":
            v = sample_anisotropic(mu, kappa, aspect_ratio, orients[i], n_i, rng)
        elif shape == "crescent":
            v = sample_crescent(mu, kappa, arc_length, orients[i], n_i, rng)
        else:
            v = sample_fisher(mu, kappa, n_i, rng)
        vecs.append(v)
        labels.append(np.full(n_i, i, dtype=np.int64))
    dips, dirs = [], []
    for v in vecs:
        d, dd = from_unit_vectors(v)
        dips.append(d)
        dirs.append(dd)

    n_noise = int(sizes.sum() * noise)
    if n_noise > 0:
        u = rng.uniform(0.0, 1.0, n_noise)
        dips.append(np.degrees(np.arccos(np.clip(1.0 - u, 0.0, 1.0))))
        dirs.append(rng.uniform(0.0, 360.0, n_noise))
        labels.append(np.full(n_noise, -1, dtype=np.int64))

    X = np.column_stack([np.concatenate(dips), np.concatenate(dirs)])
    y = np.concatenate(labels)
    if return_centers:
        return X, y, np.column_stack([mean_dips, mean_dirs])
    return X, y
