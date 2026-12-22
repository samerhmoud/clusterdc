"""Ranking samples by assignment uncertainty and greying out the most uncertain ones.

Three orderings are available, each greying ``round(fraction · n)`` samples:

``"embedding"`` (default for Euclidean data)
    Mahalanobis margin in the 2-D embedding: distance to the closest competing
    cluster minus distance to the assigned cluster, each cluster using its
    membership-weighted mean and covariance. Smallest margins are greyed first.
``"stereonet"`` (default for spherical data)
    Angular margin on the sphere between the assigned cluster's mean plane and
    the closest competing one (acute angles). Smallest margins are greyed first.
``"entropy"``
    Normalised Shannon entropy of the fuzzy membership. Highest entropy first.
"""

from __future__ import annotations

from typing import Optional

import numpy as np

from ._pipeline import _weighted_mean_cov_2d

METHODS = ("embedding", "stereonet", "entropy")


def normalized_entropy(membership: np.ndarray) -> np.ndarray:
    """Row entropy of the membership divided by ``log K`` (0 = crisp, 1 = uniform)."""
    m = np.asarray(membership, dtype=np.float64)
    if m.size == 0:
        return np.array([], dtype=np.float64)
    _, K = m.shape
    m = np.clip(m, 1e-12, 1.0)
    H = -(m * np.log(m)).sum(axis=1)
    return np.clip(H / np.log(max(K, 2)), 0.0, 1.0)


def _count(fraction: float, n: int) -> int:
    p = float(np.clip(fraction, 0.0, 1.0))
    return max(0, min(n, round(p * n)))


# ── entropy ordering ────────────────────────────────────────────────────────


def entropy_grey_mask(Hn: np.ndarray, fraction: float, ties: str = "exact") -> tuple[np.ndarray, float]:
    """Grey the samples with the largest normalised entropy.

    ``ties="exact"`` greys exactly ``round(fraction·n)`` samples (Euclidean
    application); ``ties="threshold"`` greys every sample at or above the
    cutoff value (stereonet application), which may grey more on ties.
    Returns ``(mask, cutoff)``.
    """
    Hn = np.asarray(Hn, dtype=np.float64).ravel()
    n = len(Hn)
    if n == 0:
        return np.array([], dtype=bool), float("nan")
    nu = _count(fraction, n)
    if nu == 0:
        return np.zeros(n, dtype=bool), float("nan")
    if nu == n:
        return np.ones(n, dtype=bool), float(np.min(Hn))
    if ties == "threshold":
        cutoff = float(np.partition(Hn, n - nu)[n - nu])
        return Hn >= cutoff, cutoff
    uncertain = np.zeros(n, dtype=bool)
    top = np.argpartition(-Hn, nu - 1)[:nu]
    uncertain[top] = True
    return uncertain, float(np.min(Hn[top]))


# ── 2-D embedding ordering (Euclidean data) ─────────────────────────────────


def membership_weighted_means_and_covs(xy: np.ndarray, membership: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Per-cluster membership-weighted mean (K, 2) and Tikhonov-regularised covariance (K, 2, 2)."""
    X = np.asarray(xy, dtype=np.float64)
    U = np.asarray(membership, dtype=np.float64)
    if X.shape[0] != U.shape[0]:
        raise ValueError("xy and membership row count mismatch")
    N, K = U.shape
    mus = np.zeros((K, 2), dtype=np.float64)
    covs = np.zeros((K, 2, 2), dtype=np.float64)
    g_cov = np.cov(X.T) if N > 1 else np.eye(2) * 1e-4
    if not np.all(np.isfinite(g_cov)):
        g_cov = np.eye(2) * 1e-4
    trace_g = float(np.trace(g_cov)) + 1e-12
    for c in range(K):
        w = U[:, c]
        sw = float(w.sum())
        if sw < 1e-12:
            mus[c] = X[0].copy()
            covs[c] = np.eye(2) * max(1e-8, trace_g * 0.01)
            continue
        try:
            mu, sigma = _weighted_mean_cov_2d(X, w)
        except ValueError:
            mu = (w[:, None] * X).sum(axis=0) / sw
            sigma = np.eye(2) * max(1e-8, trace_g * 0.01)
        eps_tik = 1e-8 + 1e-4 * float(max(np.trace(sigma) * 0.5, 1e-12))
        sigma = sigma + np.eye(2) * eps_tik
        covs[c] = 0.5 * (sigma + sigma.T)
        mus[c] = mu
    return mus, covs


def embedding_margin(xy: np.ndarray, mus: np.ndarray, covs: np.ndarray, hard: np.ndarray) -> np.ndarray:
    """Runner-up minus assigned Mahalanobis distance per sample (each cluster its own Σ)."""
    X = np.asarray(xy, dtype=np.float64)
    K = mus.shape[0]
    N = len(X)
    if K < 2:
        return np.zeros(N, dtype=np.float64)
    d_sq = np.zeros((N, K), dtype=np.float64)
    for c in range(K):
        try:
            inv_s = np.linalg.inv(covs[c])
        except np.linalg.LinAlgError:
            inv_s = np.linalg.pinv(covs[c])
        diff = X - mus[c]
        d_sq[:, c] = np.sum(diff * (diff @ inv_s), axis=1)
    d = np.sqrt(np.maximum(d_sq, 0.0))
    return _runner_up_margin(d, hard)


def _runner_up_margin(d: np.ndarray, hard: np.ndarray) -> np.ndarray:
    N, K = d.shape
    ar = np.arange(N)
    ell = np.asarray(hard, dtype=int).ravel().copy()
    bad = (ell < 0) | (ell >= K)
    if np.any(bad):
        ell[bad] = np.argmin(d[bad], axis=1)
    ell = np.clip(ell, 0, K - 1)
    d_ass = d[ar, ell]
    dinf = d.copy()
    dinf[ar, ell] = np.inf
    return np.min(dinf, axis=1) - d_ass


def smallest_margin_mask(margin: np.ndarray, fraction: float, ties: str = "exact") -> tuple[np.ndarray, float]:
    """Grey the samples with the smallest margins.

    ``ties="exact"`` greys exactly ``round(fraction·n)`` samples (Euclidean
    application); ``ties="threshold"`` greys all samples at or below the cutoff
    (stereonet application). Returns ``(mask, cutoff)``.
    """
    margin = np.asarray(margin, dtype=np.float64).ravel()
    n = len(margin)
    if n == 0:
        return np.array([], dtype=bool), float("nan")
    nu = _count(fraction, n)
    if nu == 0:
        return np.zeros(n, dtype=bool), float("nan")
    if nu == n:
        return np.ones(n, dtype=bool), float(np.max(margin))
    if ties == "threshold":
        cutoff = float(np.partition(margin, nu - 1)[nu - 1])
        return margin <= cutoff, cutoff
    uncertain = np.zeros(n, dtype=bool)
    bottom = np.argpartition(margin, nu - 1)[:nu]
    uncertain[bottom] = True
    return uncertain, float(np.max(margin[bottom]))


# ── spherical ordering ──────────────────────────────────────────────────────


def membership_weighted_means_s2(unit_vecs: np.ndarray, membership: np.ndarray) -> np.ndarray:
    """Normalised membership-weighted mean normal per cluster, shape (K, 3)."""
    V = np.asarray(unit_vecs, dtype=np.float64)
    U = np.asarray(membership, dtype=np.float64)
    if V.shape[0] != U.shape[0] or V.shape[1] != 3:
        raise ValueError("unit_vecs must be (N, 3) and match membership rows")
    _, K = U.shape
    mus = np.zeros((K, 3), dtype=np.float64)
    for c in range(K):
        w = U[:, c]
        sw = float(w.sum())
        if sw < 1e-12:
            mus[c] = V[0] / max(np.linalg.norm(V[0]), 1e-12)
            continue
        m = (w[:, None] * V).sum(axis=0) / sw
        mus[c] = m / max(np.linalg.norm(m), 1e-12)
    return mus


def stereonet_margin(unit_vecs: np.ndarray, mus: np.ndarray, hard: Optional[np.ndarray] = None) -> np.ndarray:
    """Angular margin (radians) between assigned and runner-up cluster means.

    Without ``hard`` labels, the gap between the two closest means.
    """
    V = np.asarray(unit_vecs, dtype=np.float64)
    K = mus.shape[0]
    if K < 2:
        return np.zeros(len(V), dtype=np.float64)
    d = np.arccos(np.clip(np.abs(V @ mus.T), 0.0, 1.0))
    if hard is None:
        ds = np.sort(d, axis=1)
        return ds[:, 1] - ds[:, 0]
    return _runner_up_margin(d, hard)


# ── public entry points ─────────────────────────────────────────────────────


def uncertainty_mask(
    membership: np.ndarray,
    hard: np.ndarray,
    fraction: float,
    method: str = "entropy",
    embedding: Optional[np.ndarray] = None,
    unit_vectors: Optional[np.ndarray] = None,
) -> tuple[np.ndarray, float, str]:
    """Samples to grey out, the cutoff value, and the ordering actually used.

    ``"embedding"`` needs the (N, 2) ``embedding`` and ``"stereonet"`` the (N, 3)
    ``unit_vectors``; both need at least two clusters, otherwise the entropy
    ordering is used.
    """
    if method not in METHODS:
        raise ValueError(f"method must be one of {METHODS}")
    m = np.asarray(membership, dtype=np.float64)
    if m.size == 0:
        return np.array([], dtype=bool), float("nan"), "entropy"
    N, K = m.shape
    hard = np.asarray(hard, dtype=int).ravel()
    if method == "embedding" and embedding is not None and K >= 2 and len(embedding) == N and len(hard) == N:
        emb = np.ascontiguousarray(np.asarray(embedding, dtype=np.float64)[:, :2])
        mus, covs = membership_weighted_means_and_covs(emb, m)
        mask, cutoff = smallest_margin_mask(embedding_margin(emb, mus, covs, hard), fraction, ties="exact")
        return mask, cutoff, "embedding"
    if method == "stereonet" and unit_vectors is not None and K >= 2 and len(unit_vectors) == N:
        uv = np.asarray(unit_vectors, dtype=np.float64)
        if uv.shape == (N, 3):
            mus = membership_weighted_means_s2(uv, m)
            hard_c = np.clip(hard, 0, K - 1) if len(hard) == N else None
            margin = stereonet_margin(uv, mus, hard_c)
            mask, cutoff = smallest_margin_mask(margin, fraction, ties="threshold")
            return mask, cutoff, "stereonet"
    mask, cutoff = entropy_grey_mask(normalized_entropy(m), fraction, ties="exact")
    return mask, cutoff, "entropy"


def filter_uncertain(
    membership: np.ndarray,
    hard: np.ndarray,
    fraction: float,
    method: str = "entropy",
    embedding: Optional[np.ndarray] = None,
    unit_vectors: Optional[np.ndarray] = None,
) -> np.ndarray:
    """Hard labels with the most uncertain ``fraction`` of samples set to -1."""
    m = np.asarray(membership)
    hard_c = np.clip(np.asarray(hard, dtype=int), 0, m.shape[1] - 1)
    mask, _, _ = uncertainty_mask(m, hard_c, fraction, method, embedding, unit_vectors)
    return np.where(mask, -1, hard_c).astype(int)


def uncertainty_summary(
    membership: np.ndarray,
    hard: np.ndarray,
    fraction: float,
    method: str = "entropy",
    embedding: Optional[np.ndarray] = None,
    unit_vectors: Optional[np.ndarray] = None,
) -> dict:
    """Entropy percentiles, mean certainty, number greyed and the cutoff for ``fraction``."""
    m = np.asarray(membership)
    N = m.shape[0]
    Hn = normalized_entropy(m)
    mask, cutoff, used = uncertainty_mask(m, hard, fraction, method, embedding, unit_vectors)
    out = {
        "entropy_percentiles": {p: float(np.percentile(Hn, p)) for p in (10, 25, 50, 75, 90, 95)},
        "certainty_mean": float((1.0 - Hn).mean()) if N else 0.0,
        "n_uncertain": int(mask.sum()),
        "n_total": int(N),
        "method": used,
        "cutoff": float(cutoff),
    }
    if used == "stereonet":
        out["cutoff_degrees"] = float(np.degrees(cutoff)) if np.isfinite(cutoff) else float("nan")
    return out
