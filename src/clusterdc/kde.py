"""Two-dimensional kernel density estimation on regular grids.

Two engines are available:

``"improved"`` (default)
    The redesigned estimator. The global (Scott / robust) bandwidth evaluates the
    density by linear binning followed by FFT convolution with a truncated
    Gaussian stencil; the padding is widened to the kernel support so the
    density is not clipped at the domain edge, and bandwidth matrices have their
    eigenvalues floored for numerical safety. The local estimator uses exact
    k-nearest-neighbour anisotropic kernels. When the grid size is not given it
    is derived from the bandwidth (6 cells per bandwidth, clamped to 50–300).

``"exact"``
    The estimator used by the original ClusterDC applications: direct summation
    of every truncated kernel at every grid node.

Both engines share the bandwidth rules: Scott's rule ``H = n^(-1/3) Σ``, a robust
diagonal variant using ``min(σ, IQR/1.34)``, and the local rule
``H_i = σ_i² Σ̃_i`` where ``σ_i`` is the distance to the k-th neighbour and
``Σ̃_i`` the unit-determinant covariance of those neighbours blended with 5 % of
the global covariance.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional, Union

import numpy as np
from scipy.interpolate import RegularGridInterpolator
from scipy.signal import fftconvolve

from . import _geometry as geo

GridSize = Union[int, tuple[int, int], None]

BANDWIDTHS = ("scott", "robust", "local")
ENGINES = ("improved", "exact")

_CUTOFF = 9.0
_EPS = 1e-10
_TINY = 1e-300
_MIN_SPAN = 1e-6


@dataclass
class KDEResult:
    """Density evaluated on a regular grid and at the samples.

    Attributes
    ----------
    x, y : ndarray
        Grid node coordinates, shapes ``(nx,)`` and ``(ny,)``.
    density : ndarray
        Density on the grid, shape ``(ny, nx)`` (row = y).
    point_density : ndarray
        Density interpolated at each sample, shape ``(n,)``.
    bandwidth, engine : str
        Bandwidth rule and engine used.
    bandwidth_scale : float
        Characteristic kernel width (``det(H)^(1/4)`` globally, median k-NN
        distance locally).
    recommended_grid : int
        Grid resolution giving about six nodes per ``bandwidth_scale``.
    H : ndarray or None
        Global bandwidth matrix (``None`` for the local rule).
    k : int or None
        Number of neighbours used by the local rule.
    """

    x: np.ndarray
    y: np.ndarray
    density: np.ndarray
    point_density: np.ndarray
    bandwidth: str
    engine: str
    bandwidth_scale: float
    recommended_grid: int
    H: Optional[np.ndarray] = None
    k: Optional[int] = None
    knn_sigma: Optional[np.ndarray] = field(default=None, repr=False)

    @property
    def xx(self) -> np.ndarray:
        """Meshgrid x coordinates, shape ``(ny, nx)``."""
        return np.meshgrid(self.x, self.y)[0]

    @property
    def yy(self) -> np.ndarray:
        """Meshgrid y coordinates, shape ``(ny, nx)``."""
        return np.meshgrid(self.x, self.y)[1]

    @property
    def shape(self) -> tuple[int, int]:
        """``(ny, nx)``."""
        ny, nx = self.density.shape
        return int(ny), int(nx)

    @property
    def geometric_mean_density(self) -> float:
        """``exp(mean(log f_i))`` — higher means the KDE fits the samples better."""
        return float(np.exp(np.mean(np.log(np.maximum(self.point_density, _TINY)))))

    def __repr__(self) -> str:
        ny, nx = self.density.shape
        return (
            f"KDEResult(bandwidth={self.bandwidth!r}, engine={self.engine!r}, grid={nx}x{ny}, "
            f"n={len(self.point_density)}, bandwidth_scale={self.bandwidth_scale:.4g})"
        )


# ── shared helpers ───────────────────────────────────────────────────────────


def recommend_grid_size(span: float, bandwidth_scale: float, min_size: int = 50, max_size: int = 300) -> int:
    """Grid resolution giving six nodes per bandwidth over ``span``, clamped to ``[min_size, max_size]``."""
    raw = np.ceil(span / max(bandwidth_scale, 1e-10) * 6.0)
    return int(max(min_size, min(raw, max_size)))


def estimate_smart_grid(points: np.ndarray, pad_fraction: float = 0.12) -> int:
    """Grid resolution recommended by Scott's rule, without evaluating any KDE."""
    pts = _as_points(points)
    n, x, y = len(pts), pts[:, 0], pts[:, 1]
    pad_x = max((x.max() - x.min()) * pad_fraction, 1e-6)
    pad_y = max((y.max() - y.min()) * pad_fraction, 1e-6)
    x_span = float(x.max() - x.min()) + 2.0 * pad_x
    y_span = float(y.max() - y.min()) + 2.0 * pad_y
    sigma = np.cov(pts.T) + 1e-10 * np.eye(2)
    H = n ** (-1.0 / 3.0) * sigma
    bw_std = max(float(np.linalg.det(H)), 1e-300) ** 0.25
    return int(np.clip(np.ceil(max(x_span, y_span) / bw_std * 6), 50, 300))


def downsample_grid(
    x: np.ndarray, y: np.ndarray, density: np.ndarray, target: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Bilinearly resample a ``(ny, nx)`` grid to ``target × target`` when it is larger.

    Returns ``(x, y, density)`` unchanged when both axes are already ``<= target``.
    """
    ny, nx = density.shape
    if nx > target or ny > target:
        interp = RegularGridInterpolator((y, x), density, method="linear", bounds_error=False, fill_value=0.0)
        x_new = np.linspace(x[0], x[-1], target)
        y_new = np.linspace(y[0], y[-1], target)
        xx, yy = np.meshgrid(x_new, y_new)
        f = interp(np.column_stack((yy.ravel(), xx.ravel()))).reshape(xx.shape)
        return x_new, y_new, f
    return x, y, density


def select_k(k: Optional[int], n: int) -> int:
    """Neighbour count for the local bandwidth: ``clip(⌊√n⌋, 10, 50)`` when ``k`` is None,
    otherwise ``k`` clamped to ``[5, min(100, n-1)]``."""
    if k is None:
        return int(np.clip(int(np.sqrt(n)), 10, 50))
    return int(np.clip(int(k), 5, min(100, n - 1)))


def _as_points(points) -> np.ndarray:
    pts = np.asarray(points, dtype=np.float64)
    if pts.ndim != 2 or pts.shape[1] != 2:
        raise ValueError(f"points must have shape (n, 2); got {pts.shape}")
    if len(pts) < 2:
        raise ValueError("at least 2 points are required")
    if not np.all(np.isfinite(pts)):
        raise ValueError("points contain NaN or infinite values")
    return np.ascontiguousarray(pts)


def _grid_dims(grid_size: GridSize) -> Optional[tuple[int, int]]:
    if grid_size is None:
        return None
    if isinstance(grid_size, (tuple, list)):
        nx, ny = (int(v) for v in grid_size)
    else:
        nx = ny = int(grid_size)
    if nx < 2 or ny < 2:
        raise ValueError("grid_size must be at least 2 in each direction")
    return nx, ny


def _point_density(xg, yg, grid, pts) -> np.ndarray:
    return np.maximum(geo.bilinear_interp(xg, yg, grid, pts[:, 0], pts[:, 1]), _TINY)


# ── symmetric 2×2 helpers (improved engine) ─────────────────────────────────


def _floor_eigenvalues(h00, h01, h11, floor: float = 1e-10):
    """Raise both eigenvalues of symmetric 2×2 matrices to at least ``floor``, keeping orientation."""
    h00, h01, h11 = (np.asarray(v, dtype=np.float64) for v in (h00, h01, h11))
    tr = h00 + h11
    disc = np.sqrt((h00 - h11) * (h00 - h11) + 4.0 * h01 * h01)
    l1 = 0.5 * (tr + disc)
    l2 = 0.5 * (tr - disc)
    big = np.maximum(l1, floor)
    small = np.maximum(l2, floor)
    unchanged = (big == l1) & (small == l2)
    iso = (~unchanged) & (l1 < floor)
    scale = np.maximum(1.0, np.maximum(np.abs(h00), np.abs(h11)))
    diag = (~unchanged) & (~iso) & (np.abs(h01) <= _TINY * scale)

    ex = h01.copy()
    ey = l1 - h00
    n2 = ex * ex + ey * ey
    alt = n2 <= _TINY * scale * scale
    ex = np.where(alt, l1 - h11, ex)
    ey = np.where(alt, h01, ey)
    n2 = ex * ex + ey * ey
    # Rows that take the iso/diag/unchanged branches may divide by zero here; their g values are discarded.
    with np.errstate(divide="ignore", invalid="ignore"):
        invn = 1.0 / np.sqrt(n2)
        ex = ex * invn
        ey = ey * invn
        g00 = big * ex * ex + small * ey * ey
        g01 = (big - small) * ex * ey
        g11 = big * ey * ey + small * ex * ex

    o00 = np.where(unchanged, h00, np.where(iso, floor, np.where(diag, np.maximum(h00, floor), g00)))
    o01 = np.where(unchanged, h01, np.where(iso | diag, 0.0, g01))
    o11 = np.where(unchanged, h11, np.where(iso, floor, np.where(diag, np.maximum(h11, floor), g11)))
    return o00, o01, o11


def _sample_covariance(x: np.ndarray, y: np.ndarray) -> tuple[float, float, float]:
    n = len(x)
    dx = x - x.sum() / n
    dy = y - y.sum() / n
    inv = 1.0 / (n - 1)
    return (
        float((dx * dx).sum() * inv + _EPS),
        float((dx * dy).sum() * inv),
        float((dy * dy).sum() * inv + _EPS),
    )


def _linspace(low: float, high: float, count: int) -> np.ndarray:
    if count == 1:
        return np.array([low])
    step = (high - low) / (count - 1)
    out = low + step * np.arange(count, dtype=np.float64)
    out[0] = low
    return out


def _knn_excluding_self(pts: np.ndarray, k: int) -> tuple[np.ndarray, np.ndarray]:
    """Exact k nearest neighbours of every point, excluding the point itself."""
    from scipy.spatial import cKDTree

    n = len(pts)
    dist, idx = cKDTree(pts).query(pts, k=k + 1)
    is_self = idx == np.arange(n)[:, None]
    drop = np.where(is_self.any(axis=1), is_self.argmax(axis=1), k)
    keep = np.ones_like(is_self)
    keep[np.arange(n), drop] = False
    return dist[keep].reshape(n, k), idx[keep].reshape(n, k)


# ── improved engine ─────────────────────────────────────────────────────────


def _improved_global(pts, dims, robust: bool, pad_fraction: float, cutoff: float) -> KDEResult:
    x, y = pts[:, 0], pts[:, 1]
    n = len(pts)
    xmin, xmax, ymin, ymax = x.min(), x.max(), y.min(), y.max()
    span_x, span_y = xmax - xmin, ymax - ymin
    pad_x = max(span_x * pad_fraction, _MIN_SPAN)
    pad_y = max(span_y * pad_fraction, _MIN_SPAN)

    scott = n ** (-1.0 / 6.0)
    s2 = scott * scott
    if robust:

        def std_iqr(v):
            dv = v - v.sum() / n
            std = np.sqrt((dv * dv).sum() / (n - 1))
            q75, q25 = np.percentile(v, [75, 25])
            return std, q75 - q25

        stdx, iqrx = std_iqr(x)
        stdy, iqry = std_iqr(y)
        bx = max(min(stdx, iqrx / 1.34), _MIN_SPAN)
        by = max(min(stdy, iqry / 1.34), _MIN_SPAN)
        h00, h01, h11 = s2 * bx * bx, 0.0, s2 * by * by
    else:
        c00, c01, c11 = _sample_covariance(x, y)
        h00, h01, h11 = c00 * s2, c01 * s2, c11 * s2
    h00, h01, h11 = (float(v) for v in _floor_eigenvalues(h00, h01, h11))
    det = h00 * h11 - h01 * h01
    bw_scale = max(det, _TINY) ** 0.25
    norm = 2.0 * np.pi * np.sqrt(max(det, _EPS))

    x_rad, y_rad = np.sqrt(cutoff * h00), np.sqrt(cutoff * h11)
    pad_x, pad_y = max(pad_x, x_rad), max(pad_y, y_rad)
    padded_span = max(span_x + 2.0 * pad_x, span_y + 2.0 * pad_y)
    rec = recommend_grid_size(padded_span, bw_scale)
    nx, ny = dims if dims is not None else (rec, rec)

    xg = _linspace(xmin - pad_x, xmax + pad_x, nx)
    yg = _linspace(ymin - pad_y, ymax + pad_y, ny)
    dx, dy = xg[1] - xg[0], yg[1] - yg[0]

    inv_det = 1.0 / det
    a, b, c = h11 * inv_det, -h01 * inv_det, h00 * inv_det
    lx = min(max(1, int(np.ceil(x_rad / max(dx, _TINY)))), nx)
    ly = min(max(1, int(np.ceil(y_rad / max(dy, _TINY)))), ny)
    kx_off = (np.arange(2 * lx + 1) - lx) * dx
    ky_off = (np.arange(2 * ly + 1) - ly) * dy
    xx_k = kx_off[None, :]
    yy_k = ky_off[:, None]
    m2 = a * xx_k * xx_k + 2.0 * b * xx_k * yy_k + c * yy_k * yy_k
    kernel = np.where(m2 <= cutoff, np.exp(-0.5 * m2) * (1.0 / norm), 0.0)

    bins = geo.bin_linear(x, y, xg[0], yg[0], dx, dy, nx, ny, 1.0 / n)
    density = fftconvolve(bins, kernel, mode="same")
    density = np.maximum(density, 0.0)

    return KDEResult(
        x=xg,
        y=yg,
        density=density,
        point_density=_point_density(xg, yg, density, pts),
        bandwidth="robust" if robust else "scott",
        engine="improved",
        bandwidth_scale=float(bw_scale),
        recommended_grid=rec,
        H=np.array([[h00, h01], [h01, h11]]),
    )


def _improved_local(pts, dims, k, pad_fraction: float, blend: float, cutoff: float) -> KDEResult:
    if not 0.0 <= blend <= 1.0:
        raise ValueError("blend must be in [0, 1]")
    x, y = pts[:, 0], pts[:, 1]
    n = len(pts)
    xmin, xmax, ymin, ymax = x.min(), x.max(), y.min(), y.max()
    span_x, span_y = xmax - xmin, ymax - ymin
    pad_x = max(span_x * pad_fraction, _MIN_SPAN)
    pad_y = max(span_y * pad_fraction, _MIN_SPAN)

    k = select_k(k, n)
    if k > n - 1:
        raise ValueError(f"the local bandwidth with k={k} neighbours needs at least {k + 1} points")
    dist, idx = _knn_excluding_self(pts, k)
    sigma = np.maximum(dist[:, -1], _EPS)
    bw_scale = float(np.median(sigma))

    padded_span = max(span_x + 2.0 * pad_x, span_y + 2.0 * pad_y)
    rec = recommend_grid_size(padded_span, bw_scale)
    nx, ny = dims if dims is not None else (rec, rec)
    xg = _linspace(xmin - pad_x, xmax + pad_x, nx)
    yg = _linspace(ymin - pad_y, ymax + pad_y, ny)

    g00, g01, g11 = _sample_covariance(x, y)
    s00, s01, s11 = geo.local_covariance(x, y, idx)
    h00 = s00 + blend * g00
    h01 = s01 + blend * g01
    h11 = s11 + blend * g11
    scale = sigma * sigma / np.sqrt(np.maximum(h00 * h11 - h01 * h01, _TINY))
    h00, h01, h11 = _floor_eigenvalues(h00 * scale, h01 * scale, h11 * scale)
    det = h00 * h11 - h01 * h01
    a, b, c = h11 / det, -h01 / det, h00 / det
    norm = 2.0 * np.pi * np.sqrt(np.maximum(det, _TINY))

    density = geo.kde_grid(x, y, xg, yg, a, b, c, norm, 1.0 / n, cutoff)
    return KDEResult(
        x=xg,
        y=yg,
        density=density,
        point_density=_point_density(xg, yg, density, pts),
        bandwidth="local",
        engine="improved",
        bandwidth_scale=bw_scale,
        recommended_grid=rec,
        k=k,
        knn_sigma=sigma,
    )


# ── exact engine (original applications) ─────────────────────────────────────


def _exact_global(pts, nx: int, ny: int, robust: bool) -> KDEResult:
    from scipy.stats import iqr

    n = len(pts)
    x, y = pts[:, 0], pts[:, 1]
    pad_x = max((x.max() - x.min()) * 0.12, 1e-6)
    pad_y = max((y.max() - y.min()) * 0.12, 1e-6)
    xg = np.linspace(x.min() - pad_x, x.max() + pad_x, nx)
    yg = np.linspace(y.min() - pad_y, y.max() + pad_y, ny)

    h_scott = n ** (-1.0 / 6.0)
    if robust:
        sx = max(min(float(np.std(x)), float(iqr(x)) / 1.34), 1e-6)
        sy = max(min(float(np.std(y)), float(iqr(y)) / 1.34), 1e-6)
        H = h_scott**2 * np.diag([sx**2, sy**2])
    else:
        H = h_scott**2 * (np.cov(pts.T) + 1e-10 * np.eye(2))
    H_inv = np.linalg.inv(H)
    det_H = float(np.linalg.det(H))
    norm = 2.0 * np.pi * np.sqrt(det_H)

    density = geo.kde_grid(x, y, xg, yg, H_inv[0, 0], H_inv[0, 1], H_inv[1, 1], norm, 1.0 / (n * norm), _CUTOFF)
    bw_std = float(max(det_H, 1e-300) ** 0.25)
    span = max(float(x.max() - x.min()) + 2.0 * pad_x, float(y.max() - y.min()) + 2.0 * pad_y)
    rec = int(np.clip(np.ceil(span / bw_std * 6), 50, 300))
    return KDEResult(
        x=xg,
        y=yg,
        density=density,
        point_density=_point_density(xg, yg, density, pts),
        bandwidth="robust" if robust else "scott",
        engine="exact",
        bandwidth_scale=bw_std,
        recommended_grid=rec,
        H=H,
    )


def _exact_local(pts, nx: int, ny: int, k: Optional[int]) -> KDEResult:
    from sklearn.neighbors import KDTree

    n = len(pts)
    x, y = pts[:, 0], pts[:, 1]
    k = select_k(k, n)
    pad_x = max((x.max() - x.min()) * 0.20, 1e-6)
    pad_y = max((y.max() - y.min()) * 0.20, 1e-6)
    xg = np.linspace(x.min() - pad_x, x.max() + pad_x, nx)
    yg = np.linspace(y.min() - pad_y, y.max() + pad_y, ny)

    dist, idx = KDTree(pts).query(pts, k=k + 1)
    sigma = np.maximum(dist[:, k], 1e-10)
    sigma_global = np.cov(pts.T) + 1e-10 * np.eye(2)
    s00, s01, s11 = geo.local_covariance(x, y, idx[:, 1 : k + 1])
    s00 = s00 + 0.05 * sigma_global[0, 0]
    s01 = s01 + 0.05 * sigma_global[0, 1]
    s11 = s11 + 0.05 * sigma_global[1, 1]
    det_sigma = np.maximum(s00 * s11 - s01**2, 1e-300)
    root = np.sqrt(det_sigma)
    sig2 = sigma**2
    A = sig2 * (s00 / root)
    B = sig2 * (s01 / root)
    D = sig2 * (s11 / root)
    det_i = np.maximum(A * D - B**2, 1e-300)
    a_i, b_i, c_i = D / det_i, -B / det_i, A / det_i
    norm_i = 2.0 * np.pi * np.sqrt(det_i)

    density = geo.kde_grid(x, y, xg, yg, a_i, b_i, c_i, norm_i, 1.0 / n, _CUTOFF)
    bw_std = float(np.median(sigma))
    span = max(float(x.max() - x.min()) + 2.0 * pad_x, float(y.max() - y.min()) + 2.0 * pad_y)
    rec = int(np.clip(np.ceil(span / max(bw_std, 1e-10) * 6), 50, 300))
    return KDEResult(
        x=xg,
        y=yg,
        density=density,
        point_density=_point_density(xg, yg, density, pts),
        bandwidth="local",
        engine="exact",
        bandwidth_scale=bw_std,
        recommended_grid=rec,
        k=k,
        knn_sigma=sigma,
    )


# ── public entry point ───────────────────────────────────────────────────────


def estimate_density(
    points,
    bandwidth: str = "scott",
    engine: str = "improved",
    grid_size: GridSize = None,
    k: Optional[int] = None,
    refine_grid: bool = False,
    pad_fraction: Optional[float] = None,
    global_blend: float = 0.05,
    cutoff: float = _CUTOFF,
) -> KDEResult:
    """Kernel density estimate of 2-D points on a regular grid.

    Parameters
    ----------
    points : array-like, shape (n, 2)
        Sample coordinates.
    bandwidth : {"scott", "robust", "local"}
        Scott's rule with the full covariance, its robust diagonal variant, or
        per-point anisotropic k-NN bandwidths.
    engine : {"improved", "exact"}
        See the module documentation.
    grid_size : int or (nx, ny), optional
        Grid resolution. ``None`` picks it automatically: from the bandwidth for
        the improved engine, from Scott's rule (:func:`estimate_smart_grid`) for
        the exact engine.
    k : int, optional
        Neighbours for the local bandwidth (default ``clip(⌊√n⌋, 10, 50)``).
    refine_grid : bool
        Exact engine only: evaluate once more at ``recommended_grid`` when it
        differs from the grid used.
    pad_fraction, global_blend, cutoff
        Improved engine only: domain padding (default 0.12 global, 0.20 local),
        share of the global covariance blended into local kernels, and squared
        Mahalanobis truncation radius.
    """
    if bandwidth not in BANDWIDTHS:
        raise ValueError(f"bandwidth must be one of {BANDWIDTHS}")
    if engine not in ENGINES:
        raise ValueError(f"engine must be one of {ENGINES}")
    pts = _as_points(points)
    dims = _grid_dims(grid_size)

    if engine == "improved":
        if bandwidth == "local":
            pad = 0.20 if pad_fraction is None else pad_fraction
            return _improved_local(pts, dims, k, pad, global_blend, cutoff)
        pad = 0.12 if pad_fraction is None else pad_fraction
        return _improved_global(pts, dims, bandwidth == "robust", pad, cutoff)

    if dims is None:
        n0 = estimate_smart_grid(pts)
        dims = (n0, n0)

    def run(nx: int, ny: int) -> KDEResult:
        if bandwidth == "local":
            return _exact_local(pts, nx, ny, k)
        return _exact_global(pts, nx, ny, bandwidth == "robust")

    result = run(*dims)
    if refine_grid and result.recommended_grid != dims[0]:
        result = run(result.recommended_grid, result.recommended_grid)
    return result
