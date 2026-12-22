"""Two-dimensional PaCMAP embeddings of Euclidean and spherical data."""

from __future__ import annotations

import io
from contextlib import redirect_stderr, redirect_stdout
from typing import Any, Optional

import numpy as np

DEFAULT_PACMAP_PARAMS: dict[str, Any] = {
    "n_components": 2,
    "n_neighbors": None,
    "MN_ratio": 0.5,
    "FP_ratio": 2.0,
    "random_state": 42,
}


def pacmap_embedding(X, distance: str = "euclidean", params: Optional[dict[str, Any]] = None) -> np.ndarray:
    """Embed ``X`` (n, d) into 2-D with PaCMAP.

    Parameters
    ----------
    X : array-like, shape (n, d)
        Samples.
    distance : {"euclidean", "angular", "manhattan", "hamming"}
        PaCMAP distance. ClusterDC uses ``"angular"`` for unit vectors on the sphere.
    params : dict, optional
        Overrides of :data:`DEFAULT_PACMAP_PARAMS` passed to ``pacmap.PaCMAP``.
    """
    try:
        import pacmap
    except ImportError as exc:  # pragma: no cover - depends on environment
        raise ImportError(
            "PaCMAP is needed to embed data that is not already 2-D, but it is not installed. "
            "Install it with `pip install pacmap` (its faiss-cpu dependency may not yet support the newest "
            "Python release), or pass 2-D coordinates with ClusterDC().fit(X, embedding=coords)."
        ) from exc

    kwargs = {**DEFAULT_PACMAP_PARAMS, **(params or {})}
    kwargs["distance"] = distance
    X = np.ascontiguousarray(X, dtype=np.float64)
    if X.ndim != 2:
        raise ValueError("X must be 2-dimensional (n_samples, n_features)")
    with redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
        reducer = pacmap.PaCMAP(**kwargs)
        emb = reducer.fit_transform(X)
    return np.ascontiguousarray(emb, dtype=np.float64)
