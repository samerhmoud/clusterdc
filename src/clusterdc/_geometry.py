"""Geometry and grid kernels with a C++ implementation and an equivalent NumPy fallback.

Polygons are closed contour rings given as ``(xs, ys)`` vertex arrays. All
point-in-polygon decisions use the same ray-casting rule in both backends:
a point exactly on an edge counts as outside.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np

from ._backend import cpp

Polygon = tuple[np.ndarray, np.ndarray]


def _f64(a) -> np.ndarray:
    return np.ascontiguousarray(a, dtype=np.float64)


def _bbox_mask(px: np.ndarray, py: np.ndarray, xs: np.ndarray, ys: np.ndarray) -> np.ndarray:
    return (px >= xs.min()) & (px <= xs.max()) & (py >= ys.min()) & (py <= ys.max())


def _pip_numpy(px: np.ndarray, py: np.ndarray, xs: np.ndarray, ys: np.ndarray) -> np.ndarray:
    """Ray casting with the exact arithmetic of the C++ ``pip`` kernel."""
    n = len(xs)
    inside = np.zeros(len(px), dtype=bool)
    if n < 3 or len(px) == 0:
        return inside
    if len(px) <= n:
        xi, yi = xs, ys
        xj, yj = np.roll(xs, 1), np.roll(ys, 1)
        for p in range(len(px)):
            straddle = (yi > py[p]) != (yj > py[p])
            if not straddle.any():
                continue
            a_x, a_y, b_x, b_y = xi[straddle], yi[straddle], xj[straddle], yj[straddle]
            x_cross = (b_x - a_x) * (py[p] - a_y) / (b_y - a_y) + a_x
            inside[p] = bool(int(np.count_nonzero(px[p] < x_cross)) & 1)
        return inside
    j = n - 1
    for i in range(n):
        y_i, y_j = ys[i], ys[j]
        straddle = (y_i > py) != (y_j > py)
        if straddle.any():
            sel = np.nonzero(straddle)[0]
            x_cross = (xs[j] - xs[i]) * (py[sel] - y_i) / (y_j - y_i) + xs[i]
            hit = sel[px[sel] < x_cross]
            inside[hit] = ~inside[hit]
        j = i
    return inside


def points_in_polygon(xy: np.ndarray, xs, ys) -> np.ndarray:
    """(N,) bool mask of points strictly inside the polygon."""
    xs, ys = _f64(xs), _f64(ys)
    px, py = _f64(xy[:, 0]), _f64(xy[:, 1])
    core = cpp()
    if core is not None:
        return core.points_in_polygon(px, py, xs, ys).astype(bool)
    out = np.zeros(len(px), dtype=bool)
    if len(xs) < 3:
        return out
    cand = np.nonzero(_bbox_mask(px, py, xs, ys))[0]
    out[cand] = _pip_numpy(px[cand], py[cand], xs, ys)
    return out


def _flatten(polys: Sequence[Polygon]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    offsets = np.zeros(len(polys) + 1, dtype=np.int32)
    for j, (xs, _) in enumerate(polys):
        offsets[j + 1] = offsets[j] + len(xs)
    if polys:
        xs_flat = _f64(np.concatenate([p[0] for p in polys]))
        ys_flat = _f64(np.concatenate([p[1] for p in polys]))
    else:
        xs_flat = ys_flat = np.zeros(0, dtype=np.float64)
    return offsets, xs_flat, ys_flat


def points_in_polygons(xy: np.ndarray, polys: Sequence[Polygon]) -> np.ndarray:
    """(N, K) bool mask: point i strictly inside polygon k."""
    core = cpp()
    if core is not None:
        offsets, xs_flat, ys_flat = _flatten(polys)
        return core.points_in_polygon_batch(_f64(xy[:, 0]), _f64(xy[:, 1]), offsets, xs_flat, ys_flat).astype(bool)
    out = np.zeros((len(xy), len(polys)), dtype=bool)
    for j, (xs, ys) in enumerate(polys):
        out[:, j] = points_in_polygon(xy, xs, ys)
    return out


def count_points_in_polygon(xy: np.ndarray, xs, ys, max_count: int) -> int:
    """Number of points inside the polygon, stopping once ``max_count`` is reached."""
    xs, ys = _f64(xs), _f64(ys)
    core = cpp()
    if core is not None:
        return int(core.count_points_in_polygon(_f64(xy[:, 0]), _f64(xy[:, 1]), xs, ys, int(max_count)))
    if len(xs) < 3:
        return 0
    return min(int(points_in_polygon(xy, xs, ys).sum()), int(max_count))


def polygon_contains_polygon(outer: Polygon, inner: Polygon) -> bool:
    """Bounding box of inner within outer and every inner vertex (except the closing one) inside."""
    ox, oy = _f64(outer[0]), _f64(outer[1])
    ix, iy = _f64(inner[0]), _f64(inner[1])
    core = cpp()
    if core is not None:
        return bool(core.polygon_contains_polygon(ox, oy, ix, iy))
    return _contains_numpy(ox, oy, ix, iy)


def _contains_numpy(ox, oy, ix, iy) -> bool:
    if len(ox) < 4 or len(ix) < 4:
        return False
    if ix.min() < ox.min() or ix.max() > ox.max() or iy.min() < oy.min() or iy.max() > oy.max():
        return False
    return bool(_pip_numpy(ix[:-1], iy[:-1], ox, oy).all())


def density_weighted_centroid(xy: np.ndarray, density: np.ndarray, xs, ys) -> tuple[float, float, float]:
    """Density-weighted centroid and max density of samples inside the polygon.

    Falls back to the vertex mean with density 0 when no sample is inside.
    """
    xs, ys = _f64(xs), _f64(ys)
    core = cpp()
    if core is not None:
        cx, cy, best = core.density_weighted_centroid(_f64(xy[:, 0]), _f64(xy[:, 1]), _f64(density), xs, ys)
        return float(cx), float(cy), float(best)
    if len(xs) < 4:
        return 0.0, 0.0, 0.0
    inside = points_in_polygon(xy, xs, ys)
    if not inside.any():
        return float(xs.sum() / len(xs)), float(ys.sum() / len(ys)), 0.0
    pts = np.asarray(xy, dtype=np.float64)[inside]
    dens = np.asarray(density, dtype=np.float64)[inside]
    w_sum = float(dens.sum())
    if w_sum > 1e-300:
        c = (pts * dens[:, None]).sum(axis=0) / w_sum
    else:
        c = pts.mean(axis=0)
    return float(c[0]), float(c[1]), float(dens.max())


def distance_to_boundaries(xy: np.ndarray, polys: Sequence[Polygon]) -> np.ndarray:
    """(N, K) signed distance to each polygon boundary (+ inside, − outside)."""
    core = cpp()
    if core is not None:
        offsets, xs_flat, ys_flat = _flatten(polys)
        return np.asarray(
            core.distance_to_polygon_boundary_batch(_f64(xy[:, 0]), _f64(xy[:, 1]), offsets, xs_flat, ys_flat)
        )
    n = len(xy)
    px, py = _f64(xy[:, 0]), _f64(xy[:, 1])
    out = np.zeros((n, len(polys)), dtype=np.float64)
    for k, (xs, ys) in enumerate(polys):
        xs, ys = _f64(xs), _f64(ys)
        if len(xs) < 3:
            continue
        x0, y0 = np.roll(xs, 1), np.roll(ys, 1)
        vx, vy = xs - x0, ys - y0
        c2 = vx * vx + vy * vy
        d_min = np.full(n, np.inf)
        for s in range(0, n, 2048):
            e = min(n, s + 2048)
            wx = px[s:e, None] - x0[None, :]
            wy = py[s:e, None] - y0[None, :]
            c1 = wx * vx[None, :] + wy * vy[None, :]
            with np.errstate(divide="ignore", invalid="ignore"):
                t = np.where(c2[None, :] > 1e-300, c1 / c2[None, :], 0.0)
            t = np.where((c2[None, :] <= 1e-300) | (c1 <= 0.0), 0.0, np.where(c1 >= c2[None, :], 1.0, t))
            cx = np.where(t == 1.0, xs[None, :], x0[None, :] + t * vx[None, :])
            cy = np.where(t == 1.0, ys[None, :], y0[None, :] + t * vy[None, :])
            dx, dy = px[s:e, None] - cx, py[s:e, None] - cy
            d_min[s:e] = np.sqrt(dx * dx + dy * dy).min(axis=1)
        inside = points_in_polygon(xy, xs, ys)
        out[:, k] = np.where(inside, d_min, -d_min)
    return out


def mahalanobis_assign(xy: np.ndarray, centers: np.ndarray, a, b, c) -> np.ndarray:
    """Index of the closest centre by Mahalanobis² = a·dx² + 2b·dx·dy + c·dy² (first on ties)."""
    a, b, c = _f64(a), _f64(b), _f64(c)
    centers = np.asarray(centers, dtype=np.float64)
    core = cpp()
    if core is not None:
        return np.asarray(
            core.mahalanobis_assign(_f64(xy[:, 0]), _f64(xy[:, 1]), _f64(centers[:, 0]), _f64(centers[:, 1]), a, b, c),
            dtype=np.intp,
        )
    diff = np.asarray(xy, dtype=np.float64)[:, None, :] - centers[None, :, :]
    dx, dy = diff[:, :, 0], diff[:, :, 1]
    maha2 = a[None, :] * (dx * dx) + 2.0 * b[None, :] * (dx * dy) + c[None, :] * (dy * dy)
    return np.argmin(maha2, axis=1).astype(np.intp)


def bilinear_interp(xg: np.ndarray, yg: np.ndarray, grid: np.ndarray, qx, qy) -> np.ndarray:
    """Bilinear interpolation of a ``(ny, nx)`` grid at query points, clamped to the grid."""
    xg, yg, qx, qy = _f64(xg), _f64(yg), _f64(qx), _f64(qy)
    grid = _f64(grid)
    core = cpp()
    if core is not None:
        return np.asarray(core.bilinear_interp_regular(xg, yg, grid, qx, qy))
    nx, ny = len(xg), len(yg)
    ix = np.clip(np.searchsorted(xg, qx, side="right") - 1, 0, nx - 2)
    iy = np.clip(np.searchsorted(yg, qy, side="right") - 1, 0, ny - 2)
    dxc = xg[ix + 1] - xg[ix]
    dyc = yg[iy + 1] - yg[iy]
    with np.errstate(divide="ignore", invalid="ignore"):
        tx = np.where(dxc > 1e-300, (qx - xg[ix]) / dxc, 0.0)
        ty = np.where(dyc > 1e-300, (qy - yg[iy]) / dyc, 0.0)
    tx = np.clip(tx, 0.0, 1.0)
    ty = np.clip(ty, 0.0, 1.0)
    v00 = grid[iy, ix]
    v01 = grid[iy, ix + 1]
    v10 = grid[iy + 1, ix]
    v11 = grid[iy + 1, ix + 1]
    return v00 * (1 - tx) * (1 - ty) + v01 * tx * (1 - ty) + v10 * (1 - tx) * ty + v11 * tx * ty


def build_containment(
    polys: Sequence[Polygon], levels: np.ndarray, densities: np.ndarray
) -> tuple[list[int], list[int], list[int]]:
    """Contour containment relations, as positions into ``polys``.

    Returns ``(parents, children, nested)``: pairs ``(parents[i], children[i])``
    where the child is one level up, denser, and inside the parent (ordered by
    parent level, parent position, child position); and the positions of
    polygons nested inside another polygon of the same level.
    """
    levels = np.ascontiguousarray(levels, dtype=np.int32)
    densities = _f64(densities)
    core = cpp()
    if core is not None:
        offsets, xs_flat, ys_flat = _flatten(polys)
        p, c, d = core.build_containment(xs_flat, ys_flat, offsets, levels, densities)
        return list(p), list(c), list(d)

    m = len(polys)
    arrs = [(_f64(p[0]), _f64(p[1])) for p in polys]
    boxes = [(xs.min(), xs.max(), ys.min(), ys.max()) if len(xs) >= 4 else None for xs, ys in arrs]

    def contains(a: int, b: int) -> bool:
        ba, bb = boxes[a], boxes[b]
        if ba is None or bb is None:
            return False
        if bb[0] < ba[0] or bb[1] > ba[1] or bb[2] < ba[2] or bb[3] > ba[3]:
            return False
        ox, oy = arrs[a]
        ix, iy = arrs[b]
        return bool(_pip_numpy(ix[:-1], iy[:-1], ox, oy).all())

    by_level: dict[int, list[int]] = {}
    for i in range(m):
        by_level.setdefault(int(levels[i]), []).append(i)
    parents: list[int] = []
    children: list[int] = []
    for lev in sorted(by_level):
        upper = by_level.get(lev + 1)
        if not upper:
            continue
        for i in by_level[lev]:
            for j in upper:
                if densities[j] > densities[i] and contains(i, j):
                    parents.append(i)
                    children.append(j)
    nested: set[int] = set()
    for lev in sorted(by_level):
        nodes = by_level[lev]
        for b in nodes:
            for a in nodes:
                if a != b and contains(a, b):
                    nested.add(b)
                    break
    return parents, children, sorted(nested)


def local_covariance(x: np.ndarray, y: np.ndarray, idx: np.ndarray) -> tuple[np.ndarray, ...]:
    """Per-point covariance (ddof 1, +1e-10 diagonal) of the neighbours in ``idx`` (N, k)."""
    x, y = _f64(x), _f64(y)
    idx = np.ascontiguousarray(idx, dtype=np.int32)
    core = cpp()
    if core is not None:
        s00, s01, s11 = core.local_covariance_batch(x, y, idx)
        return np.asarray(s00), np.asarray(s01), np.asarray(s11)
    k = idx.shape[1]
    nx_, ny_ = x[idx], y[idx]
    dx = nx_ - nx_.mean(axis=1, keepdims=True)
    dy = ny_ - ny_.mean(axis=1, keepdims=True)
    denom = max(k - 1, 1)
    return (
        (dx * dx).sum(axis=1) / denom + 1e-10,
        (dx * dy).sum(axis=1) / denom,
        (dy * dy).sum(axis=1) / denom + 1e-10,
    )


def kde_grid(
    x: np.ndarray,
    y: np.ndarray,
    xg: np.ndarray,
    yg: np.ndarray,
    a,
    b,
    c,
    norm,
    scale: float,
    cutoff: float,
) -> np.ndarray:
    """Truncated Gaussian kernel sums on the ``(len(yg), len(xg))`` grid.

    With scalar ``a, b, c`` (inverse bandwidth entries) every sample shares one
    kernel and node values are ``scale · Σ exp(-m²/2)``. With per-sample arrays
    they are ``scale · Σ exp(-m²/2) / norm_i``. Terms with m² > ``cutoff`` are dropped.
    """
    x, y, xg, yg = _f64(x), _f64(y), _f64(xg), _f64(yg)
    a, b, c, norm = (np.atleast_1d(_f64(v)) for v in (a, b, c, norm))
    core = cpp()
    if core is not None:
        return np.asarray(core.kde_grid(x, y, xg, yg, a, b, c, norm, float(scale), float(cutoff)))

    per_point = len(a) == len(x) and len(x) != 1
    nx, ny = len(xg), len(yg)
    out = np.zeros((ny, nx), dtype=np.float64)
    if len(x) == 0:
        return out
    if per_point:
        det = a * c - b * b
        y_rad = np.where(
            det > 1e-300,
            np.sqrt(cutoff * np.maximum(a, 1e-300) / np.where(det > 1e-300, det, 1.0)),
            np.sqrt(cutoff / np.maximum(c, 1e-300)),
        )
    else:
        det0 = float(a[0] * c[0] - b[0] * b[0])
        y_rad = np.full(
            len(x),
            np.sqrt(cutoff * max(a[0], 1e-300) / det0) if det0 > 1e-300 else np.sqrt(cutoff / max(c[0], 1e-300)),
        )
    order = np.argsort(y, kind="stable")
    ys_sorted = y[order]
    max_rad = float(y_rad.max())
    for iy in range(ny):
        gyv = yg[iy]
        lo = np.searchsorted(ys_sorted, gyv - max_rad - 1e-12 * abs(gyv), side="left")
        hi = np.searchsorted(ys_sorted, gyv + max_rad + 1e-12 * abs(gyv), side="right")
        if hi <= lo:
            continue
        sel = order[lo:hi]
        dx = xg[:, None] - x[None, sel]
        dy = gyv - y[sel]
        if per_point:
            m2 = a[None, sel] * dx * dx + 2.0 * b[None, sel] * dx * dy[None, :] + c[None, sel] * dy[None, :] ** 2
            contrib = np.where(m2 <= cutoff, np.exp(-0.5 * m2) / norm[None, sel], 0.0)
        else:
            m2 = a[0] * dx * dx + 2.0 * b[0] * dx * dy[None, :] + c[0] * dy[None, :] ** 2
            contrib = np.where(m2 <= cutoff, np.exp(-0.5 * m2), 0.0)
        out[iy, :] = contrib.sum(axis=1)
    return out * scale


def bin_linear(
    x: np.ndarray, y: np.ndarray, x0: float, y0: float, dx: float, dy: float, nx: int, ny: int, weight: float
) -> np.ndarray:
    """Linear binning of samples onto an ``(ny, nx)`` grid (indices and fractions clamped)."""
    x, y = _f64(x), _f64(y)
    core = cpp()
    if core is not None:
        return np.asarray(
            core.bin_linear(x, y, float(x0), float(y0), float(dx), float(dy), int(nx), int(ny), float(weight))
        )
    if nx < 2 or ny < 2:
        raise ValueError("grid needs at least 2 nodes per axis")
    fx = (x - x0) * (1.0 / dx)
    fy = (y - y0) * (1.0 / dy)
    ix = np.clip(np.floor(fx).astype(np.int64), 0, nx - 2)
    iy = np.clip(np.floor(fy).astype(np.int64), 0, ny - 2)
    tx = np.clip(fx - ix, 0.0, 1.0)
    ty = np.clip(fy - iy, 0.0, 1.0)
    flat = np.zeros(nx * ny, dtype=np.float64)
    r0 = iy * nx
    r1 = (iy + 1) * nx
    np.add.at(flat, r0 + ix, (1.0 - tx) * (1.0 - ty) * weight)
    np.add.at(flat, r0 + ix + 1, tx * (1.0 - ty) * weight)
    np.add.at(flat, r1 + ix, (1.0 - tx) * ty * weight)
    np.add.at(flat, r1 + ix + 1, tx * ty * weight)
    return flat.reshape(ny, nx)
