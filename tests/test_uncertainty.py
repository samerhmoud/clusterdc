from __future__ import annotations

import numpy as np
import pytest

from clusterdc import uncertainty as unc


def _membership(rng, n=200, k=3):
    m = rng.dirichlet(np.ones(k) * 0.5, n)
    return m, m.argmax(axis=1)


def test_normalized_entropy_bounds(rng):
    m, _ = _membership(rng)
    h = unc.normalized_entropy(m)
    assert h.min() >= 0 and h.max() <= 1
    assert unc.normalized_entropy(np.eye(3))[0] == pytest.approx(0.0, abs=1e-9)
    assert unc.normalized_entropy(np.full((1, 4), 0.25))[0] == pytest.approx(1.0)


@pytest.mark.parametrize("method", ["entropy", "embedding", "stereonet"])
@pytest.mark.parametrize("fraction", [0.0, 0.05, 0.5, 1.0])
def test_mask_sizes(rng, method, fraction):
    m, hard = _membership(rng)
    emb = rng.normal(size=(len(m), 2)) + hard[:, None] * 3
    uv = rng.normal(size=(len(m), 3))
    uv /= np.linalg.norm(uv, axis=1, keepdims=True)
    mask, _cutoff, used = unc.uncertainty_mask(m, hard, fraction, method, emb, uv)
    assert used == method
    n_grey = int(mask.sum())
    if method == "stereonet":
        assert n_grey >= round(fraction * len(m))  # threshold rule keeps ties together
    else:
        assert n_grey == round(fraction * len(m))


def test_falls_back_to_entropy_for_single_cluster(rng):
    m = np.ones((50, 1))
    hard = np.zeros(50, dtype=int)
    mask, _, used = unc.uncertainty_mask(m, hard, 0.2, "embedding", rng.normal(size=(50, 2)))
    assert used == "entropy"
    assert mask.sum() == 10


def test_greys_least_certain_first(rng):
    m = np.array([[0.99, 0.01], [0.5, 0.5], [0.9, 0.1], [0.6, 0.4]])
    mask, _, _ = unc.uncertainty_mask(m, m.argmax(1), 0.5, "entropy")
    np.testing.assert_array_equal(mask, [False, True, False, True])


def test_filter_and_summary(rng):
    m, hard = _membership(rng)
    lab = unc.filter_uncertain(m, hard, 0.1)
    assert (lab == -1).sum() == 20
    s = unc.uncertainty_summary(m, hard, 0.1)
    assert s["n_uncertain"] == 20 and s["n_total"] == 200
    assert 0 <= s["certainty_mean"] <= 1
    with pytest.raises(ValueError):
        unc.uncertainty_mask(m, hard, 0.1, "magic")
