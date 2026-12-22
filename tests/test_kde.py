from __future__ import annotations

import numpy as np
import pytest

from clusterdc import estimate_density
from clusterdc.kde import downsample_grid, estimate_smart_grid, recommend_grid_size, select_k


@pytest.fixture
def pts(rng):
    return np.vstack([rng.normal([0, 0], 0.5, (300, 2)), rng.normal([3, 1], [0.8, 0.3], (300, 2))])


@pytest.mark.parametrize("engine", ["improved", "exact"])
@pytest.mark.parametrize("bandwidth", ["scott", "robust", "local"])
def test_density_is_normalised(pts, engine, bandwidth, any_backend):
    res = estimate_density(pts, bandwidth=bandwidth, engine=engine)
    dx, dy = res.x[1] - res.x[0], res.y[1] - res.y[0]
    assert res.density.min() >= 0
    assert res.density.sum() * dx * dy == pytest.approx(1.0, abs=0.03)
    assert res.point_density.shape == (len(pts),)
    assert np.all(res.point_density > 0)
    assert res.density.shape == (len(res.y), len(res.x))
    assert res.x.min() < pts[:, 0].min() and res.x.max() > pts[:, 0].max()
    assert res.y.min() < pts[:, 1].min() and res.y.max() > pts[:, 1].max()


def test_engines_agree_roughly(pts):
    a = estimate_density(pts, engine="improved", grid_size=120)
    b = estimate_density(pts, engine="exact", grid_size=120)
    fa = a.point_density / a.point_density.mean()
    fb = b.point_density / b.point_density.mean()
    assert np.corrcoef(fa, fb)[0, 1] > 0.99


def test_grid_size_and_tuple(pts):
    res = estimate_density(pts, grid_size=(40, 30))
    assert res.density.shape == (30, 40)
    with pytest.raises(ValueError):
        estimate_density(pts, grid_size=1)


def test_local_k_and_metadata(pts):
    res = estimate_density(pts, bandwidth="local", k=15)
    assert res.k == 15
    assert res.H is None
    g = estimate_density(pts)
    assert g.H.shape == (2, 2)
    assert "KDEResult" in repr(g)
    assert g.xx.shape == g.shape and g.yy.shape == g.shape
    assert g.geometric_mean_density > 0


def test_translation_and_scale_equivariance(pts):
    a = estimate_density(pts, grid_size=60)
    b = estimate_density(pts * 10 + 100, grid_size=60)
    np.testing.assert_allclose(b.x, a.x * 10 + 100, rtol=1e-10)
    np.testing.assert_allclose(b.density * 100, a.density, rtol=1e-8, atol=1e-12 * a.density.max())


def test_invalid_inputs(pts):
    with pytest.raises(ValueError):
        estimate_density(pts, bandwidth="silverman")
    with pytest.raises(ValueError):
        estimate_density(pts, engine="fast")
    with pytest.raises(ValueError):
        estimate_density(pts[:, :1])
    bad = pts.copy()
    bad[0, 0] = np.nan
    with pytest.raises(ValueError):
        estimate_density(bad)
    with pytest.raises(ValueError):
        estimate_density(pts[:1])


@pytest.mark.parametrize("bandwidth", ["scott", "local"])
def test_degenerate_inputs(bandwidth):
    same = np.zeros((20, 2))
    res = estimate_density(same, bandwidth=bandwidth)
    assert np.all(np.isfinite(res.density))
    line = np.column_stack([np.linspace(0, 1, 50), np.zeros(50)])
    res = estimate_density(line, bandwidth=bandwidth)
    assert np.all(np.isfinite(res.density))
    few = np.array([[0.0, 0.0], [1.0, 0.0], [0.0, 1.0], [1.0, 1.0], [0.5, 0.4]])
    if bandwidth == "local":
        with pytest.raises(ValueError, match="at least 11 points"):
            estimate_density(few, bandwidth=bandwidth)
        res = estimate_density(few, bandwidth=bandwidth, k=4)
    else:
        res = estimate_density(few, bandwidth=bandwidth)
    assert np.all(np.isfinite(res.density))


def test_helpers():
    assert recommend_grid_size(10.0, 1.0) == 60
    assert recommend_grid_size(1.0, 1.0) == 50
    assert recommend_grid_size(1000.0, 1.0) == 300
    assert select_k(None, 100) == 10
    assert select_k(None, 10000) == 50
    assert select_k(3, 100) == 5
    assert 50 <= estimate_smart_grid(np.random.default_rng(0).normal(size=(500, 2))) <= 300


def test_downsample_grid():
    x, y = np.linspace(0, 1, 101), np.linspace(0, 2, 151)
    f = np.add.outer(y, x)
    x2, y2, f2 = downsample_grid(x, y, f, 40)
    assert f2.shape == (40, 40)
    np.testing.assert_allclose(f2, np.add.outer(y2, x2), atol=1e-12)
    _x3, _y3, f3 = downsample_grid(x2, y2, f2, 80)
    assert f3 is f2
