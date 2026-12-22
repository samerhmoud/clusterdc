from __future__ import annotations

import numpy as np
import pytest

from clusterdc.orientation import (
    angular_distance,
    coherent_hemisphere,
    dip_direction_from_strike,
    from_unit_vectors,
    mean_orientation,
    strike_from_dip_direction,
    to_unit_vectors,
)


def test_strike_conversions():
    dd = np.array([0.0, 45.0, 90.0, 359.0])
    np.testing.assert_allclose(dip_direction_from_strike(strike_from_dip_direction(dd)), dd)
    assert strike_from_dip_direction(90.0) == 0.0
    assert dip_direction_from_strike(270.0) == 0.0


def test_unit_vectors_geometry():
    v = to_unit_vectors([0.0, 90.0, 30.0], [0.0, 90.0, 180.0])
    np.testing.assert_allclose(np.linalg.norm(v, axis=1), 1.0)
    np.testing.assert_allclose(v[0], [0, 0, 1], atol=1e-15)
    np.testing.assert_allclose(v[1], [1, 0, 0], atol=1e-15)
    assert np.all(v[:, 2] >= 0)
    # a plane dipping south has its upward normal tilted south
    assert v[2, 1] < 0


def test_round_trip(rng):
    dip = rng.uniform(0.5, 89.5, 500)
    dd = rng.uniform(0, 360, 500)
    d2, dd2 = from_unit_vectors(to_unit_vectors(dip, dd))
    np.testing.assert_allclose(d2, dip, atol=1e-9)
    np.testing.assert_allclose(np.cos(np.radians(dd2 - dd)), 1.0, atol=1e-12)
    # opposite normals describe the same plane
    d3, dd3 = from_unit_vectors(-to_unit_vectors(dip, dd))
    np.testing.assert_allclose(d3, dip, atol=1e-9)
    np.testing.assert_allclose(np.cos(np.radians(dd3 - dd)), 1.0, atol=1e-12)


def test_coherent_hemisphere_steep_set():
    dip = np.array([88.0, 89.0, 89.5, 88.5])
    dd = np.array([90.0, 270.0, 91.0, 269.0])  # near-vertical N-S striking planes, both dip senses
    v = coherent_hemisphere(to_unit_vectors(dip, dd))
    mean = v.sum(axis=0)
    assert np.all(v @ mean > 0)
    lab = coherent_hemisphere(to_unit_vectors(dip, dd), np.zeros(4, dtype=int), 1)
    np.testing.assert_allclose(np.abs(lab @ lab[0]), np.abs(v @ v[0]))


def test_mean_and_angular_distance():
    d, dd = mean_orientation([30.0, 30.0], [100.0, 120.0])
    assert dd == pytest.approx(110.0, abs=1e-6)
    assert 29.0 < d < 30.0
    np.testing.assert_allclose(angular_distance([30.0], [100.0], [30.0], [100.0]), 0.0, atol=1e-6)
    np.testing.assert_allclose(angular_distance([90.0], [0.0], [90.0], [180.0]), 0.0, atol=1e-6)
    np.testing.assert_allclose(angular_distance([0.0], [0.0], [90.0], [0.0]), 90.0, atol=1e-9)
