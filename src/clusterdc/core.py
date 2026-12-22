"""The :class:`ClusterDC` estimator."""

from __future__ import annotations

from typing import Any, Optional, Union

import numpy as np
import pandas as pd

from . import stats as _stats
from . import uncertainty as _unc
from ._pipeline import PipelineResult, run_hierarchical
from .embedding import pacmap_embedding
from .kde import BANDWIDTHS, ENGINES, KDEResult, downsample_grid, estimate_density
from .orientation import coherent_hemisphere, dip_direction_from_strike, to_unit_vectors

DATA_TYPES = ("euclidean", "spherical")
SELECTIONS = ("auto", "max", "first_gap", "elbow")

# Contour levels and clustering-grid size per (data type, bandwidth family),
# as tuned in the original Euclidean and stereonet applications.
_LEVELS = {
    ("euclidean", "global"): 80,
    ("euclidean", "local"): 80,
    ("spherical", "global"): 150,
    ("spherical", "local"): 80,
}
_CLUSTER_GRID = {
    ("euclidean", "global"): 80,
    ("euclidean", "local"): 70,
    ("spherical", "global"): None,
    ("spherical", "local"): 70,
}


class NotFittedError(RuntimeError):
    """Raised when a fitted attribute is used before :meth:`ClusterDC.fit`."""


class ClusterDC:
    """Density-based fuzzy clustering on a 2-D density landscape.

    Samples are embedded in 2-D (PaCMAP, unless they are already 2-D Euclidean
    data), a kernel density estimate is contoured, and every contour that
    encloses a density peak separated from denser peaks by a low saddle becomes
    a candidate cluster. Candidates are ranked by separability
    ``1 − saddle density / peak density``; the k-cluster solution for every k up
    to the number of candidates is nested in the (k−1)-cluster one. Each sample
    also gets a fuzzy membership in every cluster.

    Parameters
    ----------
    data_type : {"euclidean", "spherical"}
        ``"spherical"`` expects planes as (dip, dip direction) in degrees, e.g.
        joint orientations, and embeds their normals with angular distance.
    bandwidth : {"scott", "robust", "local"}
        KDE bandwidth: Scott's rule, robust Scott's rule, or local anisotropic k-NN.
    kde_engine : {"improved", "exact"}
        ``"improved"`` (binned FFT / exact k-NN kernels with automatic grid) or
        ``"exact"`` (direct summation as in the original applications).
    grid_size : int or (nx, ny), optional
        KDE grid resolution; automatic when ``None``.
    kde_neighbors : int, optional
        Neighbours for the local bandwidth; ``clip(⌊√n⌋, 10, 50)`` when ``None``.
    levels : int, optional
        Number of base contour levels (default 80; 150 for spherical data with a
        global bandwidth).
    cluster_grid : int, None or "auto"
        The density grid is resampled to at most this size before contouring.
        ``"auto"``: 80 (Euclidean, global bandwidth), 70 (local bandwidth),
        full resolution (spherical, global bandwidth). ``None`` keeps the full grid.
    min_points : int
        Contours containing fewer samples are discarded.
    selection : {"auto", "max", "first_gap", "elbow"} or int
        Number of clusters reported by :attr:`labels_`: all separable peaks,
        the largest drop in separability, the elbow of the separability curve,
        or a fixed number. ``"auto"`` is ``"max"`` for global bandwidths and
        ``"elbow"`` for the local one. Every other k stays available through
        :meth:`labels_for` and :meth:`membership_for`.
    embedding : {"auto", "pacmap", "none"}
        ``"auto"`` embeds with PaCMAP unless the data are 2-D Euclidean.
    pacmap_params : dict, optional
        Overrides of :data:`clusterdc.embedding.DEFAULT_PACMAP_PARAMS`.
    refine_grid : bool, optional
        Exact engine only: re-run the KDE at its recommended grid size when it
        differs. Defaults to ``True`` for spherical and ``False`` for Euclidean data.
    orientation : {"dip_direction", "strike"}
        Spherical data only: whether the second input column is the dip
        direction or the right-hand-rule strike.

    Attributes
    ----------
    labels_ : ndarray of shape (n,)
        Cluster of each sample for the selected k (0 … k−1).
    membership_ : ndarray of shape (n, k)
        Fuzzy membership for the selected k (rows sum to 1).
    n_clusters_ : int
        Selected k.
    max_k_, first_gap_k_, elbow_k_ : int
        Number of separable peaks and the k chosen by each rule.
    separability_ : DataFrame
        Peak density and separability of each candidate, ranked.
    embedding_ : ndarray of shape (n, 2)
        2-D coordinates clustered.
    kde_ : KDEResult
        Density estimate of the embedding.
    unit_vectors_, dip_, dip_direction_ : ndarray
        Spherical data only: plane normals and orientations.

    Examples
    --------
    >>> from clusterdc import ClusterDC, synthetic
    >>> X, _ = synthetic.make_blobs(600, random_state=0)
    >>> model = ClusterDC().fit(X)
    >>> model.labels_.shape
    (600,)
    """

    def __init__(
        self,
        data_type: str = "euclidean",
        *,
        bandwidth: str = "scott",
        kde_engine: str = "improved",
        grid_size: Union[int, tuple[int, int], None] = None,
        kde_neighbors: Optional[int] = None,
        levels: Optional[int] = None,
        cluster_grid: Union[int, str, None] = "auto",
        min_points: int = 1,
        selection: Union[str, int] = "auto",
        embedding: str = "auto",
        pacmap_params: Optional[dict[str, Any]] = None,
        refine_grid: Optional[bool] = None,
        orientation: str = "dip_direction",
    ):
        self.data_type = data_type
        self.bandwidth = bandwidth
        self.kde_engine = kde_engine
        self.grid_size = grid_size
        self.kde_neighbors = kde_neighbors
        self.levels = levels
        self.cluster_grid = cluster_grid
        self.min_points = min_points
        self.selection = selection
        self.embedding = embedding
        self.pacmap_params = pacmap_params
        self.refine_grid = refine_grid
        self.orientation = orientation

    # ── configuration ───────────────────────────────────────────────────────

    def _validate(self) -> None:
        if self.data_type not in DATA_TYPES:
            raise ValueError(f"data_type must be one of {DATA_TYPES}")
        if self.bandwidth not in BANDWIDTHS:
            raise ValueError(f"bandwidth must be one of {BANDWIDTHS}")
        if self.kde_engine not in ENGINES:
            raise ValueError(f"kde_engine must be one of {ENGINES}")
        if self.embedding not in ("auto", "pacmap", "none"):
            raise ValueError("embedding must be 'auto', 'pacmap' or 'none'")
        if self.orientation not in ("dip_direction", "strike"):
            raise ValueError("orientation must be 'dip_direction' or 'strike'")
        if isinstance(self.selection, str):
            if self.selection not in SELECTIONS:
                raise ValueError(f"selection must be an int or one of {SELECTIONS}")
        elif int(self.selection) < 1:
            raise ValueError("selection must be >= 1 when given as a number of clusters")
        if int(self.min_points) < 1:
            raise ValueError("min_points must be >= 1")
        if self.levels is not None and int(self.levels) < 2:
            raise ValueError("levels must be >= 2")

    @property
    def _family(self) -> str:
        return "local" if self.bandwidth == "local" else "global"

    def _resolved_levels(self) -> int:
        return int(self.levels) if self.levels is not None else _LEVELS[(self.data_type, self._family)]

    def _resolved_cluster_grid(self) -> Optional[int]:
        if self.cluster_grid == "auto":
            return _CLUSTER_GRID[(self.data_type, self._family)]
        return None if self.cluster_grid is None else int(self.cluster_grid)

    def _resolved_refine(self) -> bool:
        return self.data_type == "spherical" if self.refine_grid is None else bool(self.refine_grid)

    # ── fitting ─────────────────────────────────────────────────────────────

    def fit(
        self,
        X=None,
        *,
        dip=None,
        dip_direction=None,
        embedding: Optional[np.ndarray] = None,
    ) -> ClusterDC:
        """Cluster the samples.

        Parameters
        ----------
        X : array-like or DataFrame, shape (n, d)
            Euclidean data, or for spherical data two columns: dip and dip
            direction (or strike, see ``orientation``) in degrees.
        dip, dip_direction : array-like, optional
            Spherical data given as separate arrays instead of ``X``.
        embedding : array-like of shape (n, 2), optional
            Pre-computed 2-D coordinates to cluster instead of embedding ``X``.
        """
        self._validate()
        self._reset()
        if self.data_type == "spherical":
            emb = self._prepare_spherical(X, dip, dip_direction, embedding)
        else:
            emb = self._prepare_euclidean(X, embedding)
        self.embedding_ = emb

        kde = estimate_density(
            emb,
            bandwidth=self.bandwidth,
            engine=self.kde_engine,
            grid_size=self.grid_size,
            k=self.kde_neighbors,
            refine_grid=self._resolved_refine(),
        )
        self.kde_ = kde
        x, y, f = kde.x, kde.y, kde.density
        target = self._resolved_cluster_grid()
        if target is not None:
            x, y, f = downsample_grid(x, y, f, target)

        pipe = run_hierarchical(emb, x, y, f, kde.point_density, self._resolved_levels(), int(self.min_points))
        if pipe is None:
            raise RuntimeError("no closed density contours were found; the data may be degenerate")
        self._pipe = pipe
        self.max_k_ = pipe.max_k
        self.first_gap_k_ = pipe.first_gap_k
        self.elbow_k_ = pipe.elbow_k
        self.n_clusters_ = self._select_k(pipe)
        self.labels_ = self.labels_for(self.n_clusters_)
        self.membership_ = self.membership_for(self.n_clusters_)
        self.separability_ = self._separability_table(pipe)
        return self

    def fit_predict(self, X=None, **kwargs) -> np.ndarray:
        """Fit and return :attr:`labels_`."""
        return self.fit(X, **kwargs).labels_

    def _reset(self) -> None:
        for name in (
            "embedding_",
            "kde_",
            "labels_",
            "membership_",
            "n_clusters_",
            "max_k_",
            "first_gap_k_",
            "elbow_k_",
            "separability_",
            "unit_vectors_",
            "dip_",
            "dip_direction_",
            "_pipe",
        ):
            self.__dict__.pop(name, None)

    @staticmethod
    def _check_embedding(embedding, n: int) -> np.ndarray:
        emb = np.ascontiguousarray(np.asarray(embedding, dtype=np.float64))
        if emb.shape != (n, 2):
            raise ValueError(f"embedding must have shape ({n}, 2); got {emb.shape}")
        if not np.all(np.isfinite(emb)):
            raise ValueError("embedding contains NaN or infinite values")
        return emb

    def _prepare_euclidean(self, X, embedding) -> np.ndarray:
        if X is None:
            if embedding is None:
                raise ValueError("X is required")
            return self._check_embedding(embedding, len(np.asarray(embedding)))
        arr = X.to_numpy(dtype=float) if isinstance(X, pd.DataFrame) else np.asarray(X, dtype=np.float64)
        if arr.ndim != 2 or arr.shape[0] < 3:
            raise ValueError("X must be a 2-D array with at least 3 samples")
        if not np.all(np.isfinite(arr)):
            raise ValueError("X contains NaN or infinite values; drop or impute them first")
        if embedding is not None:
            return self._check_embedding(embedding, len(arr))
        if self.embedding == "none" or (self.embedding == "auto" and arr.shape[1] == 2):
            if arr.shape[1] != 2:
                raise ValueError("embedding='none' requires 2-D data")
            return np.ascontiguousarray(arr)
        return pacmap_embedding(arr, "euclidean", self.pacmap_params)

    def _prepare_spherical(self, X, dip, dip_direction, embedding) -> np.ndarray:
        if X is not None:
            arr = X.to_numpy(dtype=float) if isinstance(X, pd.DataFrame) else np.asarray(X, dtype=np.float64)
            if arr.ndim != 2 or arr.shape[1] != 2:
                raise ValueError("spherical X must have two columns: dip and dip direction (or strike)")
            dip, second = arr[:, 0], arr[:, 1]
        else:
            if dip is None or dip_direction is None:
                raise ValueError("give X or both dip and dip_direction")
            second = np.asarray(dip_direction, dtype=np.float64)
        dip = np.asarray(dip, dtype=np.float64).ravel()
        second = np.asarray(second, dtype=np.float64).ravel()
        if len(dip) != len(second) or len(dip) < 3:
            raise ValueError("dip and dip direction must have the same length (at least 3)")
        if not (np.all(np.isfinite(dip)) and np.all(np.isfinite(second))):
            raise ValueError("orientations contain NaN or infinite values")
        if np.any((dip < 0) | (dip > 90)):
            raise ValueError("dip must be within [0, 90] degrees")
        dd = dip_direction_from_strike(second) if self.orientation == "strike" else second % 360.0
        self.dip_ = dip
        self.dip_direction_ = dd
        self.unit_vectors_ = to_unit_vectors(dip, dd)
        if embedding is not None:
            return self._check_embedding(embedding, len(dip))
        if self.embedding == "none":
            raise ValueError("spherical data must be embedded; use embedding='auto' or pass an embedding")
        return pacmap_embedding(coherent_hemisphere(self.unit_vectors_), "angular", self.pacmap_params)

    def _select_k(self, pipe: PipelineResult) -> int:
        sel = self.selection
        if isinstance(sel, str):
            if sel == "auto":
                sel = "elbow" if self.bandwidth == "local" else "max"
            return {"max": pipe.max_k, "first_gap": pipe.first_gap_k, "elbow": pipe.elbow_k}[sel]
        return int(min(int(sel), pipe.max_k))

    @staticmethod
    def _separability_table(pipe: PipelineResult) -> pd.DataFrame:
        ws = pipe.well_sep
        k = pipe.max_k
        coords = [pipe.peak_center_coords[int(p)] for p in pipe.ind_selection]
        return pd.DataFrame(
            {
                "contour": [int(v) for v in ws["index"].values[:k]],
                "peak_density": ws["density"].values[:k].astype(float),
                "separability": ws["separability"].values[:k].astype(float),
                "gap_to_next": ws["gap"].values[1 : k + 1].astype(float),
                "peak_x": [float(c[0]) for c in coords],
                "peak_y": [float(c[1]) for c in coords],
            },
            index=pd.RangeIndex(1, k + 1, name="k"),
        )

    # ── fitted results ──────────────────────────────────────────────────────

    def _require_fit(self) -> PipelineResult:
        pipe = self.__dict__.get("_pipe")
        if pipe is None:
            raise NotFittedError("call fit() first")
        return pipe

    def _k(self, k: Optional[int]) -> int:
        pipe = self._require_fit()
        k = self.n_clusters_ if k is None else int(k)
        if not 1 <= k <= pipe.max_k:
            raise ValueError(f"k must be between 1 and {pipe.max_k}")
        return k

    def labels_for(self, k: Optional[int] = None) -> np.ndarray:
        """Hard labels of the k-cluster solution (default: selected k)."""
        k = self._k(k)
        return self._pipe.assignments[k - 1].copy()

    def membership_for(self, k: Optional[int] = None) -> np.ndarray:
        """(n, k) fuzzy membership of the k-cluster solution (default: selected k)."""
        k = self._k(k)
        return self._pipe.membership(k).copy()

    def peaks_for(self, k: Optional[int] = None) -> np.ndarray:
        """(k, 2) embedding coordinates of the cluster peaks (density-weighted peak-contour centroids)."""
        k = self._k(k)
        return np.array([self._pipe.peak_center_coords[int(p)] for p in self._pipe.ind_selection[:k]])

    def _default_uncertainty_method(self) -> str:
        return "stereonet" if self.data_type == "spherical" else "embedding"

    def _uncertainty_inputs(self, k: Optional[int], method: str):
        k = self._k(k)
        method = self._default_uncertainty_method() if method == "auto" else method
        uv = self.__dict__.get("unit_vectors_")
        return k, method, self.membership_for(k), self.labels_for(k), uv

    def uncertain_labels(self, fraction: float, k: Optional[int] = None, method: str = "auto") -> np.ndarray:
        """Labels with the most uncertain ``fraction`` (0–1) of samples set to -1.

        ``method``: ``"auto"`` (``"embedding"`` for Euclidean, ``"stereonet"`` for
        spherical data), or any of :data:`clusterdc.uncertainty.METHODS`.
        """
        k, method, memb, hard, uv = self._uncertainty_inputs(k, method)
        return _unc.filter_uncertain(memb, hard, fraction, method, self.embedding_, uv)

    def uncertainty_summary(self, fraction: float, k: Optional[int] = None, method: str = "auto") -> dict:
        """Entropy percentiles, mean certainty, count greyed and cutoff for ``fraction``."""
        k, method, memb, hard, uv = self._uncertainty_inputs(k, method)
        return _unc.uncertainty_summary(memb, hard, fraction, method, self.embedding_, uv)

    def entropy(self, k: Optional[int] = None) -> np.ndarray:
        """Normalised membership entropy of each sample (0 crisp … 1 uniform)."""
        return _unc.normalized_entropy(self.membership_for(k))

    def cluster_centers(self, k: Optional[int] = None, labels: Optional[np.ndarray] = None) -> pd.DataFrame:
        """Representative centre of each cluster.

        Spherical data: peak, membership-weighted and density-weighted mean
        orientations (dip, dip direction). Euclidean data: the same three
        centres in embedding coordinates. ``labels`` (e.g. from
        :meth:`uncertain_labels`) restricts the samples used.
        """
        k = self._k(k)
        lab = self.labels_for(k) if labels is None else np.asarray(labels)
        memb = self.membership_for(k)
        peaks = self.peaks_for(k)
        if self.data_type == "spherical":
            return _stats.orientation_centers(
                self.dip_, self.dip_direction_, lab, k, memb, self.kde_.point_density, self.embedding_, peaks
            )
        return _stats.embedding_centers(self.embedding_, lab, k, peaks, memb, self.kde_.point_density)

    def summary(self, X, k: Optional[int] = None, labels: Optional[np.ndarray] = None, names=None) -> pd.DataFrame:
        """Per-cluster count, mean, std, min, max and median of the columns of ``X``."""
        lab = self.labels_for(k) if labels is None else np.asarray(labels)
        return _stats.variable_summary(X, lab, names)

    def __repr__(self) -> str:
        params = []
        defaults = ClusterDC().__dict__
        for key, value in self.__dict__.items():
            if key.endswith("_") or key.startswith("_"):
                continue
            if key == "data_type" or value != defaults.get(key):
                params.append(f"{key}={value!r}")
        return f"ClusterDC({', '.join(params)})"

    # Convenience accessors
    @property
    def pipeline_(self) -> PipelineResult:
        """Low-level pipeline output (contours, tree, separability table)."""
        return self._require_fit()

    @property
    def kde_result_(self) -> KDEResult:
        self._require_fit()
        return self.kde_
