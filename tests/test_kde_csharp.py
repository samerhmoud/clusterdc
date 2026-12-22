"""The improved KDE engine reproduces the original C# implementation.

Fixtures were produced by ``tools/make_csharp_reference.py`` from the C#
``KdeEstimator`` (global FFT and local k-NN) with automatic grid sizing.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

import clusterdc
from clusterdc import estimate_density

DATA = Path(__file__).parent / "data"
CASES = sorted(p.stem for p in DATA.glob("csharp_*.npz"))
BACKENDS = ["cpp", "python"] if clusterdc.has_cpp() else ["python"]


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("case", CASES)
def test_matches_csharp(case, backend):
    ref = np.load(DATA / f"{case}.npz")
    with clusterdc._backend.backend(backend):
        res = estimate_density(ref["points"], bandwidth=str(ref["bandwidth"]), engine="improved")
    scale = ref["density"].max()
    np.testing.assert_allclose(res.x, ref["x"], rtol=0, atol=1e-12 * np.ptp(ref["x"]))
    np.testing.assert_allclose(res.y, ref["y"], rtol=0, atol=1e-12 * np.ptp(ref["y"]))
    assert res.density.shape == ref["density"].shape
    np.testing.assert_allclose(res.density, ref["density"], rtol=0, atol=1e-11 * scale)
    np.testing.assert_allclose(res.point_density, ref["point_density"], rtol=1e-9, atol=1e-12 * scale)
    assert res.bandwidth_scale == pytest.approx(float(ref["bandwidth_scale"]), rel=1e-12)
