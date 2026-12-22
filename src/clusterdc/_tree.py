"""Contour extraction and the density-contour containment tree.

Nodes are contour polygons keyed by their index; the virtual root is ``'*'``
(whose parent is ``'**'``). Each node stores ``level`` (index of its contour
level), ``density`` (level value), ``childrens`` and ``parent``.
"""

from __future__ import annotations

from collections import deque
from collections.abc import Sequence
from typing import Any

import numpy as np
import pandas as pd
from scipy.ndimage import maximum_filter

from . import _geometry as geo

Node = Any  # int contour index, or '*' / '**'
Tree = dict[Node, dict[str, Any]]
PolygonList = list[list[np.ndarray]]


def create_contours(
    x: np.ndarray, y: np.ndarray, f: np.ndarray, levels: int
) -> tuple[PolygonList, list[float], list[int]]:
    """Closed contour lines of the density grid ``f`` (shape ``(len(y), len(x))``).

    Levels blend ``levels`` linearly and geometrically spaced values between
    ``max(min f>0, 1e-4·max f)`` and ``max f`` with 12 levels in
    ``[0.02·p, p]`` for every local maximum ``p`` of the grid.
    """
    import contourpy

    f = np.asarray(f, dtype=float)
    f_max = float(f.max())
    if not np.isfinite(f_max) or f_max <= 0.0:
        return [], [], []
    f_min_abs = float(f[f > 0].min()) if np.any(f > 0) else 1e-10
    f_min = max(f_min_abs, f_max * 1e-4)

    half = levels // 2
    base = np.concatenate([np.linspace(f_min, f_max, half), np.geomspace(f_min, f_max, levels - half)])
    fp = max(3, f.shape[0] // 20)
    local_max = maximum_filter(f, size=fp)
    peak_mask = (f == local_max) & (f > f_min * 5)
    peak_vals = np.unique(f[peak_mask])
    per_peak = [np.linspace(p * 0.02, p, 12) for p in peak_vals]
    level_arr = np.unique(np.concatenate([base, *per_peak]))

    polygon: PolygonList = []
    density_values: list[float] = []
    density_contours: list[int] = []
    cgen = contourpy.contour_generator(
        np.asarray(x, dtype=float), np.asarray(y, dtype=float), f, name="serial", line_type="Separate"
    )
    for j, level in enumerate(level_arr):
        for seg in cgen.lines(level):
            seg = np.asarray(seg, dtype=float)
            if len(seg) < 3:
                continue
            polygon.append([seg[:, 0].copy(), seg[:, 1].copy()])
            density_values.append(float(level))
            density_contours.append(j)
    return polygon, density_values, density_contours


def _is_valid_ring(xs: np.ndarray, ys: np.ndarray) -> bool:
    import shapely

    if len(xs) < 4 or xs[0] != xs[-1] or ys[0] != ys[-1]:
        return False
    try:
        return bool(shapely.Polygon(np.column_stack([xs, ys])).is_valid)
    except Exception:
        return False


def make_node_dic(polygon: PolygonList, density_values: Sequence[float], density_contours: Sequence[int]) -> Tree:
    """Contour hierarchy: parent/child links between consecutive levels.

    Rings that are open, have fewer than 4 vertices or are invalid polygons
    are dropped, as is every contour nested inside another contour of the
    same level. Level-1 contours become children of the root ``'*'``.
    """
    dic_node: Tree = {
        ind: {
            "level": density_contours[ind],
            "density": density_values[ind],
            "childrens": [],
            "parent": [],
            "token": [],
        }
        for ind in range(len(polygon))
    }
    for ind in range(len(polygon)):
        if not _is_valid_ring(polygon[ind][0], polygon[ind][1]):
            dic_node.pop(ind, None)
    valid = [ind for ind in range(len(polygon)) if ind in dic_node]

    if len(valid) > 1:
        polys = [(polygon[ind][0], polygon[ind][1]) for ind in valid]
        levels = np.array([density_contours[ind] for ind in valid], dtype=np.int32)
        dens = np.array([density_values[ind] for ind in valid], dtype=np.float64)
        parents, children, nested = geo.build_containment(polys, levels, dens)
        for p, c in zip(parents, children):
            outer, inner = valid[p], valid[c]
            dic_node[outer]["childrens"].append(inner)
            dic_node[inner]["parent"].append(outer)
        for pos in nested:
            dic_node.pop(valid[pos], None)

    children_of_root = [ind for ind in dic_node if dic_node[ind]["level"] == 1]
    for ind in children_of_root:
        dic_node[ind]["parent"] = "*"
    dic_node["*"] = {"level": 0, "density": 0, "childrens": children_of_root, "parent": ["**"], "token": []}
    return dic_node


def _parent_of(dic_node: Tree, node: Node, default: Node) -> Node:
    par = dic_node[node]["parent"]
    if isinstance(par, list) and par:
        return par[0]
    return par if par else default


def _nodes_by_level(dic_node: Tree) -> dict[int, list[Node]]:
    by_level: dict[int, list[Node]] = {}
    for n, d in dic_node.items():
        by_level.setdefault(d["level"], []).append(n)
    return by_level


def find_leaves(dic_node: Tree) -> list[Node]:
    """Nodes without children, excluding the root."""
    return [ind for ind in dic_node if ind != "*" and len(dic_node[ind]["childrens"]) == 0]


def check_node_invalid(xy: np.ndarray, polygon: PolygonList, ind_node: Node, min_point: int) -> bool:
    """True when fewer than ``min_point`` samples lie inside the node's contour."""
    if ind_node == "*":
        return False
    xs, ys = polygon[ind_node][0], polygon[ind_node][1]
    if len(xs) < 4:
        return True
    return geo.count_points_in_polygon(xy, xs, ys, min_point) < min_point


def trim_invalid_leaves(xy: np.ndarray, dic_node: Tree, polygon: PolygonList, min_point: int) -> Tree:
    """Remove contours holding fewer than ``min_point`` samples, from the top level down."""
    by_level = _nodes_by_level(dic_node)
    max_level = max(by_level, default=-1)
    for level in range(max_level, 0, -1):
        for ind_node in by_level.get(level, []):
            if ind_node not in dic_node:
                continue
            ind_parent = _parent_of(dic_node, ind_node, "*")
            if check_node_invalid(xy, polygon, ind_node, min_point):
                if ind_parent in dic_node:
                    dic_node[ind_parent]["childrens"] = [c for c in dic_node[ind_parent]["childrens"] if c != ind_node]
                dic_node.pop(ind_node, None)
    return dic_node


def trim_chain_nodes(dic_node: Tree) -> Tree:
    """Collapse single-child chains so only branching contours remain."""
    by_level = _nodes_by_level(dic_node)
    max_level = max(by_level, default=-1)
    for level in range(max_level, 0, -1):
        for ind_node in by_level.get(level, []):
            if ind_node not in dic_node:
                continue
            ind_parent = _parent_of(dic_node, ind_node, "*")
            if ind_parent not in dic_node:
                continue
            if len(dic_node[ind_node]["childrens"]) <= 1 and len(dic_node[ind_parent]["childrens"]) == 1:
                dic_node[ind_parent]["childrens"] = [c for c in dic_node[ind_parent]["childrens"] if c != ind_node]
                if len(dic_node[ind_node]["childrens"]) == 1:
                    child = dic_node[ind_node]["childrens"][0]
                    dic_node[ind_parent]["childrens"] = [child]
                    dic_node[child]["parent"] = [ind_parent]
                dic_node.pop(ind_node, None)
    return dic_node


def create_graph(density_values: Sequence[float], dic_node: Tree) -> dict[Node, list[tuple[Node, float]]]:
    """Undirected tree edges node–parent weighted by the parent's level density (0 at the root)."""
    adj: dict[Node, list[tuple[Node, float]]] = {}
    for node in dic_node:
        par = _parent_of(dic_node, node, "*")
        w = 0.0 if par in ("**", "*") else float(density_values[par])
        adj.setdefault(node, []).append((par, w))
        adj.setdefault(par, []).append((node, w))
    return adj


def _bottlenecks_from(adj: dict[Node, list[tuple[Node, float]]], source: Node) -> dict[Node, float]:
    """Smallest edge weight on the path from ``source`` to every reachable node."""
    bt = {source: float("inf")}
    queue = deque([source])
    while queue:
        node = queue.popleft()
        for nbr, w in adj.get(node, ()):
            if nbr not in bt:
                bt[nbr] = min(bt[node], w)
                queue.append(nbr)
    return bt


def calculate_max_flow(
    adj: dict[Node, list[tuple[Node, float]]], peak_center_density: Sequence[float], ind_peak: Sequence[Node]
) -> tuple[list[float], np.ndarray, pd.DataFrame]:
    """For each peak (by decreasing density) the best bottleneck to any denser peak."""
    dens_df = pd.DataFrame(peak_center_density, columns=["density"])
    dens_df.index = ind_peak
    dens_df = dens_df.sort_values(by=["density"], ascending=False)
    dens_list = dens_df.to_numpy()
    peaks = list(dens_df.index)
    max_flow: list[float] = []
    for idx, i in enumerate(peaks):
        if idx == 0:
            max_flow.append(0.0)
            continue
        bt = _bottlenecks_from(adj, i)
        best = -float("inf")
        for j in peaks[:idx]:
            w0 = bt.get(j, 0.0)
            if w0 > best:
                best = w0
        max_flow.append(best if best > -float("inf") else float("inf"))
    return max_flow, dens_list, dens_df


def compute_density_centroid(
    xy: np.ndarray, polygon: PolygonList, ind_peak: Sequence[Node], density: np.ndarray
) -> tuple[list[list[float]], list[float]]:
    """Density-weighted centroid and maximum sample density inside each peak contour."""
    density = np.asarray(density, dtype=float)
    centers: list[list[float]] = []
    peak_center_density: list[float] = []
    for ind in ind_peak:
        if ind == "*":
            continue
        cx, cy, best = geo.density_weighted_centroid(xy, density, polygon[ind][0], polygon[ind][1])
        centers.append([cx, cy])
        peak_center_density.append(float(max(best, 0.0)))
    return centers, peak_center_density


def peak_densities_for_selection(
    ind_peak: Sequence[Node], peak_center_density: Sequence[float], ind_sel: Sequence[Node]
) -> np.ndarray:
    """Peak density of each selected peak, in selection order."""
    by_id: dict[int, float] = {}
    j = 0
    for ind in ind_peak:
        if ind == "*":
            continue
        by_id[int(ind)] = float(peak_center_density[j])
        j += 1
    return np.array([by_id.get(int(pk), 0.0) for pk in ind_sel], dtype=np.float64)


def compute_elbow_k(sep_vals: np.ndarray, max_k: int) -> int:
    """Elbow of the separability curve by the largest second difference."""
    if max_k <= 2:
        return max(1, max_k)
    slopes = np.diff(sep_vals)
    second_diff = np.diff(slopes)
    if len(second_diff) == 0 or float(second_diff.max()) < 1e-6:
        return max_k
    return max(1, min(int(np.argmax(second_diff)) + 2, max_k))


class PeakContainment:
    """Caches which peak centres each contour contains (one batched test per contour)."""

    def __init__(self, polygon: PolygonList, peak_center_coords: dict[int, np.ndarray], fallback_xy: np.ndarray):
        self._polygon = polygon
        self._ids = list(peak_center_coords)
        self._pos = {pk: i for i, pk in enumerate(self._ids)}
        self._centers = (
            np.array([peak_center_coords[pk] for pk in self._ids], dtype=np.float64) if self._ids else np.zeros((0, 2))
        )
        self._fallback = np.asarray(fallback_xy, dtype=np.float64)
        self._cache: dict[Node, np.ndarray] = {}
        self._fallback_cache: dict[Node, bool] = {}

    def contains(self, poly_idx: Node, peak: Node) -> bool:
        xs, ys = self._polygon[poly_idx][0], self._polygon[poly_idx][1]
        pos = self._pos.get(int(peak))
        if pos is None:
            if poly_idx not in self._fallback_cache:
                self._fallback_cache[poly_idx] = bool(geo.points_in_polygon(self._fallback[None, :], xs, ys)[0])
            return self._fallback_cache[poly_idx]
        mask = self._cache.get(poly_idx)
        if mask is None:
            mask = geo.points_in_polygon(self._centers, xs, ys)
            self._cache[poly_idx] = mask
        return bool(mask[pos])


def biggest_separating_contours(
    dic_node: Tree, polygon: PolygonList, ind_sel: Sequence[Node], containment: PeakContainment
) -> list[Node]:
    """For each selected peak, the largest ancestor contour containing no other selected peak centre."""
    result: list[Node] = []
    for sel in ind_sel:
        current = sel
        while current in dic_node:
            ind_parent = _parent_of(dic_node, current, None)
            if ind_parent is None or ind_parent in ("*", "**") or ind_parent not in dic_node:
                result.append(current)
                break
            if len(polygon[ind_parent][0]) < 4:
                result.append(current)
                break
            if any(containment.contains(ind_parent, o) for o in ind_sel if o != sel):
                result.append(current)
                break
            current = ind_parent
        else:
            result.append(current)
    return result


def point_in_any_polygon(x: float, y: float, polygon: PolygonList, poly_indices: Sequence[Node]) -> int:
    """Position in ``poly_indices`` of the first contour containing ``(x, y)``, or -1."""
    pt = np.array([[x, y]], dtype=np.float64)
    for j, pidx in enumerate(poly_indices):
        xs, ys = polygon[pidx][0], polygon[pidx][1]
        if len(xs) < 4:
            continue
        if geo.points_in_polygon(pt, xs, ys)[0]:
            return j
    return -1
