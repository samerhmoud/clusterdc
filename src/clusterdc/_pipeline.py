"""Hierarchical ClusterDC: peak selection by separability, nested assignment and fuzzy membership."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any, Optional

import numpy as np
import pandas as pd

from . import _geometry as geo
from . import _tree as tree


class PolygonMasks:
    """Inside-masks of contours over all samples, computed once per contour."""

    def __init__(self, xy: np.ndarray, polygon: tree.PolygonList):
        self.xy = xy
        self.polygon = polygon
        self._masks: dict[Any, np.ndarray] = {}

    def get(self, poly_indices: Sequence[Any]) -> np.ndarray:
        """(N, K) bool mask for the given contour indices."""
        missing = [p for p in dict.fromkeys(poly_indices) if p not in self._masks]
        if missing:
            polys = [(self.polygon[p][0], self.polygon[p][1]) for p in missing]
            batch = geo.points_in_polygons(self.xy, polys)
            for j, p in enumerate(missing):
                self._masks[p] = batch[:, j]
        if not poly_indices:
            return np.zeros((len(self.xy), 0), dtype=bool)
        return np.column_stack([self._masks[p] for p in poly_indices])


def hybrid_assign(
    xy: np.ndarray,
    in_poly: np.ndarray,
    ind_sel: Sequence[Any],
    peak_center_coords: dict[int, np.ndarray],
    global_mean_xy: np.ndarray,
) -> np.ndarray:
    """Assign samples inside exactly one separating contour to it, others by Mahalanobis distance.

    ``in_poly`` is the (N, k) inside-mask of the k separating contours for the
    rows of ``xy``. Each cluster's metric is the inverse covariance of all
    samples inside its contour (identity when fewer than 2).
    """
    n = xy.shape[0]
    k = len(ind_sel)
    centers = np.vstack([peak_center_coords.get(int(sel), global_mean_xy) for sel in ind_sel])
    assigned_by_contour = in_poly.sum(axis=1) == 1
    which_contour = in_poly.argmax(axis=1)
    need_fallback = ~assigned_by_contour

    reg = 1e-8
    a_arr = np.ones(k, dtype=float)
    b_arr = np.zeros(k, dtype=float)
    c_arr = np.ones(k, dtype=float)
    for j in range(k):
        pts_j = xy[in_poly[:, j]]
        if len(pts_j) >= 2:
            sigma = np.cov(pts_j.T) + reg * np.eye(2)
            A, B, D = sigma[0, 0], sigma[0, 1], sigma[1, 1]
            det = np.maximum(A * D - B * B, 1e-300)
            a_arr[j] = D / det
            b_arr[j] = -B / det
            c_arr[j] = A / det

    asgn = np.zeros(n, dtype=np.intp)
    asgn[assigned_by_contour] = which_contour[assigned_by_contour]
    if need_fallback.any():
        asgn[need_fallback] = geo.mahalanobis_assign(xy[need_fallback], centers, a_arr, b_arr, c_arr)
    return asgn


def _weighted_mean_cov_2d(X: np.ndarray, w: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    X = np.asarray(X, dtype=np.float64)
    w = np.asarray(w, dtype=np.float64).ravel()
    sw = float(w.sum())
    if X.shape[0] == 0 or sw < 1e-300:
        raise ValueError("empty or zero weight")
    if len(w) != len(X):
        w = np.ones(len(X), dtype=np.float64) / max(len(X), 1)
        sw = float(w.sum())
    mu = (w @ X) / sw
    Xc = X - mu
    cov = (Xc.T * w) @ Xc / sw
    cov = 0.5 * (cov + cov.T)
    return mu, cov


class AnisotropicMembership:
    """Fuzzy membership from KDE inside contours and Gaussian extrapolation outside.

    For cluster c with separating contour P_c and peak density p_c the score of
    sample i is ``f_i`` when i is inside P_c, otherwise
    ``p_c · exp(-½ (x_i-μ_c)ᵀ Σ_c⁻¹ (x_i-μ_c))`` with ``μ_c, Σ_c`` the
    density-weighted mean and covariance of the samples inside P_c. Scores are
    divided by ``p_c`` and normalised per sample. A cluster's score column only
    depends on its contour and peak density, so columns are cached.
    """

    def __init__(self, xy: np.ndarray, point_densities: np.ndarray, polygon: tree.PolygonList, masks: PolygonMasks):
        self.xy = np.asarray(xy, dtype=np.float64)
        n = len(self.xy)
        f = np.asarray(point_densities, dtype=np.float64).ravel()
        self.f = f if len(f) == n else np.ones(n, dtype=np.float64)
        self.polygon = polygon
        self.masks = masks
        self.g_mu = self.xy.mean(axis=0)
        g_cov = np.cov(self.xy.T) if n > 1 else np.eye(2, dtype=np.float64) * 1e-4
        if not np.all(np.isfinite(g_cov)):
            g_cov = np.eye(2, dtype=np.float64) * 1e-4
        self.g_cov = 0.5 * (g_cov + g_cov.T)
        self.trace_g = float(np.trace(self.g_cov)) + 1e-12
        self._columns: dict[tuple[Any, float], np.ndarray] = {}

    def _column(self, pidx: Any, peak: float) -> np.ndarray:
        key = (pidx, peak)
        col = self._columns.get(key)
        if col is not None:
            return col
        xy, f = self.xy, self.f
        inside = self.masks.get([pidx])[:, 0]
        idx = np.nonzero(inside)[0]
        Pc = max(float(peak), 1e-300)
        if idx.size >= 2:
            try:
                mu, sigma = _weighted_mean_cov_2d(xy[idx], f[idx])
            except ValueError:
                mu = xy[idx].mean(axis=0)
                sigma = np.eye(2, dtype=np.float64) * max(1e-8, self.trace_g * 0.01)
        elif idx.size == 1:
            mu = xy[idx[0]].copy()
            sigma = np.eye(2, dtype=np.float64) * max(1e-8, self.trace_g * 0.005)
        else:
            xs = np.asarray(self.polygon[pidx][0], dtype=np.float64)
            ys = np.asarray(self.polygon[pidx][1], dtype=np.float64)
            mu = np.array([float(xs.mean()), float(ys.mean())]) if len(xs) > 0 else self.g_mu.copy()
            sigma = self.g_cov + np.eye(2, dtype=np.float64) * max(1e-6, self.trace_g * 0.01)

        eps_tik = 1e-8 + 1e-4 * float(max(np.trace(sigma) * 0.5, 1e-12))
        sigma = sigma + np.eye(2, dtype=np.float64) * eps_tik
        sigma = 0.5 * (sigma + sigma.T)
        try:
            inv_s = np.linalg.inv(sigma)
        except np.linalg.LinAlgError:
            inv_s = np.linalg.pinv(sigma)
        diff = xy - mu
        quad = (diff * (diff @ inv_s)).sum(axis=1)
        quad = np.clip(quad, 0.0, 1e12)
        col = np.where(inside, f, Pc * np.exp(-0.5 * quad))
        self._columns[key] = col
        return col

    def __call__(self, asgn_idx: np.ndarray, poly_indices: Sequence[Any], peak_per_cluster: np.ndarray) -> np.ndarray:
        n, k = self.xy.shape[0], len(poly_indices)
        if k == 0:
            return np.zeros((n, 0), dtype=np.float32)
        peak_c = np.asarray(peak_per_cluster, dtype=np.float64).ravel()
        if peak_c.size != k:
            peak_c = np.zeros(k, dtype=np.float64)
        asgn = np.clip(np.asarray(asgn_idx, dtype=np.intp), 0, k - 1)
        g_ic = np.column_stack([self._column(p, float(peak_c[c])) for c, p in enumerate(poly_indices)])
        ratios = g_ic / np.maximum(peak_c[None, :], 1e-300)
        row_sum = ratios.sum(axis=1, keepdims=True)
        membership = np.zeros((n, k), dtype=np.float64)
        has_sum = row_sum.ravel() > 0
        membership[has_sum] = ratios[has_sum] / row_sum[has_sum]
        if not np.all(has_sum):
            no_sum = ~has_sum
            membership[no_sum] = 0.0
            membership[np.arange(n)[no_sum], asgn[no_sum]] = 1.0
        bad = ~np.isfinite(membership).all(axis=1)
        if bad.any():
            membership[bad] = 0.0
            membership[bad, asgn[bad]] = 1.0
        return membership.astype(np.float32)


def contour_membership(
    xy: np.ndarray, polygon: tree.PolygonList, poly_indices: Sequence[Any], asgn_idx: np.ndarray
) -> np.ndarray:
    """Membership ∝ exp(signed boundary distance / σ), σ = 25th percentile of positive depths."""
    n, k = xy.shape[0], len(poly_indices)
    if k == 0:
        return np.zeros((n, 0), dtype=np.float32)
    depth = geo.distance_to_boundaries(xy, [(polygon[p][0], polygon[p][1]) for p in poly_indices])
    positive = depth[depth > 0]
    sigma = float(np.percentile(positive, 25)) if len(positive) > 0 else 0.05
    sigma = max(sigma, 1e-10)
    raw = np.exp(np.clip(depth / sigma, -50.0, None))
    row_sum = raw.sum(axis=1, keepdims=True)
    membership = np.zeros((n, k), dtype=np.float64)
    has_sum = row_sum.ravel() > 0
    membership[has_sum] = raw[has_sum] / row_sum[has_sum]
    if not np.all(has_sum):
        no_sum = ~has_sum
        membership[no_sum] = 0.0
        membership[np.arange(n)[no_sum], np.asarray(asgn_idx)[no_sum]] = 1.0
    return membership.astype(np.float32)


@dataclass
class PipelineResult:
    """Everything the hierarchical pipeline produces for k = 1 … max_k."""

    xy: np.ndarray
    polygon: tree.PolygonList
    density_values: list
    dic_node: tree.Tree
    ind_peak: list
    peak_center_density: list
    peak_center_coords: dict
    well_sep: pd.DataFrame
    max_k: int
    first_gap_k: int
    elbow_k: int
    ind_selection: list
    assignments: list = field(default_factory=list)
    separating: list = field(default_factory=list)
    _membership_fn: Any = field(default=None, repr=False)
    _membership_cache: dict = field(default_factory=dict, repr=False)

    def membership(self, k: int) -> np.ndarray:
        """(N, k) float32 fuzzy membership for the k-cluster solution."""
        if not 1 <= k <= len(self.assignments):
            raise ValueError(f"k must be between 1 and {len(self.assignments)}")
        m = self._membership_cache.get(k)
        if m is None:
            m = self._membership_fn(k)
            self._membership_cache[k] = m
        return m


def run_hierarchical(
    xy: np.ndarray,
    x_grid: np.ndarray,
    y_grid: np.ndarray,
    f_grid: np.ndarray,
    point_densities: Optional[np.ndarray],
    levels: int = 80,
    min_point: int = 1,
) -> Optional[PipelineResult]:
    """Run ClusterDC on 2-D samples given a density grid.

    The k-cluster solution keeps the (k-1)-cluster labels and splits only the
    cluster whose separating contour contains the new peak. Returns ``None``
    when no separable peak is found.
    """
    xy = np.ascontiguousarray(xy, dtype=np.float64)
    polygon, density_values, density_contours = tree.create_contours(x_grid, y_grid, f_grid, levels)
    if not polygon:
        return None
    dic_node = tree.make_node_dic(polygon, density_values, density_contours)
    dic_node = tree.trim_invalid_leaves(xy, dic_node, polygon, min_point)
    dic_node = tree.trim_chain_nodes(dic_node)
    ind_peak = tree.find_leaves(dic_node)
    if not ind_peak:
        return None

    have_density = point_densities is not None and len(point_densities) == len(xy)
    f_i = np.asarray(point_densities, dtype=float) if have_density else np.zeros(len(xy))
    peak_center, peak_center_density = tree.compute_density_centroid(xy, polygon, ind_peak, f_i)
    adj = tree.create_graph(density_values, dic_node)
    max_flow, dens_list, dens_df = tree.calculate_max_flow(adj, peak_center_density, ind_peak)

    sep_vals = []
    for i in range(len(max_flow)):
        d = dens_list[i][0]
        sep_vals.append(1.0 - max_flow[i] / d if d > 0 and np.isfinite(d) else 0.0)
    dens_df = dens_df.copy()
    dens_df["separability"] = np.array(sep_vals, dtype=float)
    dens_df = dens_df.sort_values(by=["separability"], ascending=False)
    well_sep = dens_df[dens_df["separability"] > 0].copy()
    if well_sep.empty:
        return None
    well_sep.loc["*", :] = 0
    well_sep["gap"] = -well_sep["separability"].diff()
    well_sep = well_sep.reset_index(drop=False)
    max_k = len(well_sep) - 1
    if max_k >= 1:
        gap_arr = well_sep["gap"].values[1:].astype(float)
        first_gap_k = max(1, min(int(np.argmax(gap_arr)) + 1, max_k))
    else:
        first_gap_k = 1
    elbow_k = tree.compute_elbow_k(well_sep["separability"].values[:-1].astype(float), max_k)
    ind_selection = [sel for sel in well_sep.iloc[:max_k]["index"].tolist() if sel != "*"]

    peak_center_coords = {int(pk): np.array(pc, dtype=float) for pk, pc in zip(ind_peak, peak_center)}
    global_mean_xy = xy.mean(axis=0)
    containment = tree.PeakContainment(polygon, peak_center_coords, global_mean_xy)
    masks = PolygonMasks(xy, polygon)

    def separating_for(sel: Sequence[Any]) -> list:
        return tree.biggest_separating_contours(dic_node, polygon, sel, containment)

    assignments: list[np.ndarray] = []
    separating: list[list] = []
    prev_asgn: Optional[np.ndarray] = None
    prev_sep: list = []
    prev_sel: list = []
    for j in range(len(ind_selection)):
        ind_sel = ind_selection[: j + 1]
        k = j + 1
        if k == 1:
            asgn = np.zeros(len(xy), dtype=np.intp)
            sep_idx = separating_for(ind_sel)
        elif k == 2:
            sep_idx = separating_for(ind_sel)
            asgn = hybrid_assign(xy, masks.get(sep_idx), ind_sel, peak_center_coords, global_mean_xy)
        else:
            new_peak = ind_sel[-1]
            c_new = peak_center_coords.get(int(new_peak), global_mean_xy)
            parent_idx = tree.point_in_any_polygon(float(c_new[0]), float(c_new[1]), polygon, prev_sep)
            if parent_idx < 0:
                sep_idx = separating_for(ind_sel)
                asgn = hybrid_assign(xy, masks.get(sep_idx), ind_sel, peak_center_coords, global_mean_xy)
            else:
                assert prev_asgn is not None
                split_sel = [prev_sel[parent_idx], new_peak]
                split_sep = separating_for(split_sel)
                rows = np.nonzero(prev_asgn == parent_idx)[0]
                asgn = prev_asgn.copy()
                if len(rows) > 0:
                    sub = hybrid_assign(
                        xy[rows], masks.get(split_sep)[rows], split_sel, peak_center_coords, global_mean_xy
                    )
                    asgn[rows] = np.where(sub == 0, parent_idx, k - 1)
                sep_idx = list(prev_sep)
                sep_idx[parent_idx] = split_sep[0]
                sep_idx.append(split_sep[1])
        prev_asgn = np.asarray(asgn, dtype=np.intp)
        prev_sep = sep_idx
        prev_sel = ind_sel
        assignments.append(prev_asgn.astype(np.int64))
        separating.append(list(sep_idx))

    aniso = AnisotropicMembership(xy, f_i, polygon, masks) if have_density else None

    def membership_fn(k: int) -> np.ndarray:
        asgn_k = assignments[k - 1]
        sep_k = separating[k - 1]
        if aniso is not None:
            peaks = tree.peak_densities_for_selection(ind_peak, peak_center_density, ind_selection[:k])
            return aniso(asgn_k, sep_k, peaks)
        return contour_membership(xy, polygon, sep_k, asgn_k)

    return PipelineResult(
        xy=xy,
        polygon=polygon,
        density_values=list(density_values),
        dic_node=dic_node,
        ind_peak=list(ind_peak),
        peak_center_density=list(peak_center_density),
        peak_center_coords=peak_center_coords,
        well_sep=well_sep,
        max_k=max_k,
        first_gap_k=first_gap_k,
        elbow_k=elbow_k,
        ind_selection=list(ind_selection),
        assignments=assignments,
        separating=separating,
        _membership_fn=membership_fn,
    )
