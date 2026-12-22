"""Regression against the original applications.

Fixtures in ``tests/data`` were produced by ``tools/make_reference.py``, which
runs the original Euclidean and stereonet applications' own code on fixed
embeddings. With the exact KDE engine the library must reproduce their density
grids, separability ranking, hard labels for every k, fuzzy memberships and
uncertainty grey masks.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

import clusterdc
from clusterdc import ClusterDC

DATA = Path(__file__).parent / "data"
CASES = sorted(p.stem[4:] for p in DATA.glob("ref_*.npz"))
BACKENDS = ["cpp", "python"] if clusterdc.has_cpp() else ["python"]


def _fit(ref) -> ClusterDC:
    dtype = str(ref["data_type"])
    model = ClusterDC(dtype, bandwidth=str(ref["bandwidth"]), kde_engine="exact", orientation="strike")
    if dtype == "spherical":
        X = np.column_stack([ref["dip"], ref["strike"]])
        return model.fit(X, embedding=ref["embedding"])
    return model.fit(ref["embedding"], embedding=ref["embedding"])


@pytest.fixture(scope="module", params=BACKENDS)
def backend(request):
    with clusterdc._backend.backend(request.param):
        yield request.param


@pytest.mark.parametrize("case", CASES)
def test_matches_original_application(case, backend):
    ref = np.load(DATA / f"ref_{case}.npz")
    with clusterdc._backend.backend(backend):
        model = _fit(ref)

    assert model.kde_.density.shape == ref["density"].shape
    np.testing.assert_allclose(model.kde_.density, ref["density"], rtol=1e-9, atol=1e-14)
    np.testing.assert_allclose(model.kde_.point_density, ref["point_density"], rtol=1e-9, atol=1e-14)

    assert model.max_k_ == int(ref["max_k"])
    assert model.first_gap_k_ == int(ref["first_gap_k"])
    assert model.elbow_k_ == int(ref["elbow_k"])
    np.testing.assert_allclose(model.separability_["separability"].to_numpy(), ref["separability"], rtol=1e-9)

    for k in range(1, model.max_k_ + 1):
        np.testing.assert_array_equal(model.labels_for(k), ref["labels"][k - 1], err_msg=f"labels k={k}")
        np.testing.assert_allclose(
            model.membership_for(k), ref[f"membership_{k}"], atol=2e-6, err_msg=f"membership k={k}"
        )
        if k < 2:
            continue
        for s in (5, 10, 25, 50):
            grey = model.uncertain_labels(s / 100.0, k) == -1
            np.testing.assert_array_equal(grey, ref[f"grey_{k}_{s}"], err_msg=f"grey mask k={k} {s}%")


@pytest.mark.parametrize("case", CASES)
def test_original_trimming_variants_agree(case):
    """The two applications' pipelines give the same result on the same inputs (min_point=1)."""
    ref = np.load(DATA / f"ref_{case}.npz")
    assert int(ref["other_max_k"]) == int(ref["max_k"])
    np.testing.assert_array_equal(ref["other_labels"], ref["labels"])
