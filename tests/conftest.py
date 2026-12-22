from __future__ import annotations

import numpy as np
import pytest

import clusterdc
from clusterdc._backend import backend


def star_polygon(rng: np.random.Generator, cx: float, cy: float, r: float, n: int = 40):
    """Closed star-shaped ring (last vertex repeats the first, like contour lines)."""
    t = np.sort(rng.uniform(0, 2 * np.pi, n))
    rad = r * rng.uniform(0.5, 1.0, n)
    xs = cx + rad * np.cos(t)
    ys = cy + rad * np.sin(t)
    return np.append(xs, xs[0]), np.append(ys, ys[0])


@pytest.fixture
def rng():
    return np.random.default_rng(12345)


@pytest.fixture(params=["cpp", "python"])
def any_backend(request):
    if request.param == "cpp" and not clusterdc.has_cpp():
        pytest.skip("C++ extension not built")
    with backend(request.param):
        yield request.param


requires_cpp = pytest.mark.skipif(not clusterdc.has_cpp(), reason="C++ extension not built")
