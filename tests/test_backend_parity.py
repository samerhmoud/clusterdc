"""The C++ kernels and their NumPy fallbacks give the same results."""

from __future__ import annotations

import numpy as np
import pytest

from clusterdc import _geometry as geo
from clusterdc._backend import backend

from .conftest import requires_cpp, star_polygon

pytestmark = requires_cpp


def both(fn, *args, **kwargs):
    with backend("cpp"):
        a = fn(*args, **kwargs)
    with backend("python"):
        b = fn(*args, **kwargs)
    return a, b


@pytest.fixture
def polys(rng):
    out = [
        star_polygon(rng, *rng.uniform(-2, 2, 2), rng.uniform(0.5, 2.0), int(rng.integers(5, 60))) for _ in range(12)
    ]
    out.append((np.array([0.0, 1.0, 0.0]), np.array([0.0, 0.0, 1.0])))  # too few vertices
    return out


@pytest.fixture
def pts(rng):
    xy = rng.uniform(-4, 4, (3000, 2))
    xy[:5] = [[0, 0], [1, 1], [-1, 0.5], [2, -2], [0.25, 0.25]]
    return xy


def test_points_in_polygon(pts, polys):
    for xs, ys in polys:
        a, b = both(geo.points_in_polygon, pts, xs, ys)
        np.testing.assert_array_equal(a, b)
    a, b = both(geo.points_in_polygons, pts, polys)
    np.testing.assert_array_equal(a, b)


def test_points_on_vertices_and_edges(polys):
    xs, ys = polys[0]
    on_vertex = np.column_stack([xs, ys])
    mid = np.column_stack([(xs[:-1] + xs[1:]) / 2, (ys[:-1] + ys[1:]) / 2])
    for q in (on_vertex, mid):
        a, b = both(geo.points_in_polygon, q, xs, ys)
        np.testing.assert_array_equal(a, b)


def test_count_points(pts, polys):
    for xs, ys in polys:
        for cap in (1, 10, 10**9):
            a, b = both(geo.count_points_in_polygon, pts, xs, ys, cap)
            assert a == b


def test_polygon_contains_polygon(polys):
    for p in polys:
        for q in polys:
            a, b = both(geo.polygon_contains_polygon, p, q)
            assert a == b


def test_density_weighted_centroid(pts, polys, rng):
    dens = rng.uniform(0, 1, len(pts))
    for xs, ys in polys:
        a, b = both(geo.density_weighted_centroid, pts, dens, xs, ys)
        np.testing.assert_allclose(a, b, rtol=1e-12, atol=1e-15)


def test_distance_to_boundaries(pts, polys):
    a, b = both(geo.distance_to_boundaries, pts, polys[:-1])
    np.testing.assert_allclose(a, b, rtol=1e-12, atol=1e-14)


def test_mahalanobis_assign(pts, rng):
    centers = rng.uniform(-2, 2, (5, 2))
    a_, c_ = rng.uniform(0.5, 2, 5), rng.uniform(0.5, 2, 5)
    b_ = rng.uniform(-0.3, 0.3, 5)
    a, b = both(geo.mahalanobis_assign, pts, centers, a_, b_, c_)
    np.testing.assert_array_equal(a, b)


def test_bilinear_interp(rng):
    xg, yg = np.linspace(-1, 2, 31), np.linspace(0, 1, 17)
    grid = rng.uniform(0, 1, (17, 31))
    q = rng.uniform(-1.5, 2.5, (500, 2))
    a, b = both(geo.bilinear_interp, xg, yg, grid, q[:, 0], q[:, 1])
    np.testing.assert_allclose(a, b, rtol=1e-13, atol=1e-15)


def test_build_containment(rng):
    polys, levels, dens = [], [], []
    for lev in range(5):
        for _ in range(3):
            cx, cy = rng.uniform(-0.5, 0.5, 2)
            polys.append(star_polygon(rng, cx, cy, 3.0 - 0.5 * lev, 30))
            levels.append(lev)
            dens.append(0.1 * (lev + 1))
    a, b = both(geo.build_containment, polys, np.array(levels), np.array(dens))
    assert a == b


def test_local_covariance(rng):
    x, y = rng.normal(size=400), rng.normal(size=400)
    idx = rng.integers(0, 400, (400, 12))
    a, b = both(geo.local_covariance, x, y, idx)
    for u, v in zip(a, b):
        np.testing.assert_allclose(u, v, rtol=1e-12, atol=1e-15)


@pytest.mark.parametrize("per_point", [False, True])
def test_kde_grid(rng, per_point):
    n = 300
    x, y = rng.normal(size=n), rng.normal(size=n)
    xg, yg = np.linspace(-4, 4, 41), np.linspace(-3, 3, 33)
    if per_point:
        a_, c_ = rng.uniform(1, 4, n), rng.uniform(1, 4, n)
        b_ = rng.uniform(-0.5, 0.5, n)
        norm = rng.uniform(1, 2, n)
    else:
        a_, b_, c_, norm = 2.0, 0.3, 1.5, 1.0
    a, b = both(geo.kde_grid, x, y, xg, yg, a_, b_, c_, norm, 0.37, 9.0)
    np.testing.assert_allclose(a, b, rtol=1e-12, atol=1e-15)


def test_bin_linear(rng):
    x, y = rng.uniform(-1, 1, 1000), rng.uniform(-1, 1, 1000)
    a, b = both(geo.bin_linear, x, y, -1.2, -1.1, 0.05, 0.07, 49, 33, 1e-3)
    np.testing.assert_allclose(a, b, rtol=1e-12, atol=1e-17)
    assert a.sum() == pytest.approx(1.0)
