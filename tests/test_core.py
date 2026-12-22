from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import adjusted_rand_score

from clusterdc import ClusterDC, NotFittedError, synthetic


@pytest.fixture(scope="module")
def blobs():
    return synthetic.make_blobs(600, n_clusters=4, random_state=3)


@pytest.fixture(scope="module")
def blob_model(blobs):
    return ClusterDC().fit(blobs[0])


def test_recovers_blobs(blobs, blob_model):
    _X, y = blobs
    assert blob_model.n_clusters_ == blob_model.max_k_ >= 4
    assert adjusted_rand_score(y, blob_model.labels_for(4)) > 0.95


def test_fitted_attributes(blob_model):
    m = blob_model
    n = len(m.embedding_)
    assert m.labels_.shape == (n,)
    assert m.labels_.dtype == np.int64
    assert set(np.unique(m.labels_)) <= set(range(m.n_clusters_))
    assert m.membership_.shape == (n, m.n_clusters_)
    np.testing.assert_allclose(m.membership_.sum(axis=1), 1.0, atol=1e-5)
    assert np.all(m.membership_ >= 0)
    sep = m.separability_
    assert list(sep.index) == list(range(1, m.max_k_ + 1))
    assert np.all(np.diff(sep["separability"].to_numpy()) <= 0)
    assert sep["separability"].iloc[0] == pytest.approx(1.0)
    assert 1 <= m.first_gap_k_ <= m.max_k_ and 1 <= m.elbow_k_ <= m.max_k_
    assert m.peaks_for().shape == (m.n_clusters_, 2)
    assert m.entropy().shape == (n,)
    assert m.pipeline_.max_k == m.max_k_
    assert m.kde_result_ is m.kde_


def test_hierarchy_is_nested(blob_model):
    m = blob_model
    assert np.all(m.labels_for(1) == 0)
    for k in range(2, m.max_k_ + 1):
        prev, cur = m.labels_for(k - 1), m.labels_for(k)
        # every k-cluster lies inside one (k-1)-cluster
        for c in range(k):
            assert len(np.unique(prev[cur == c])) <= 1
        assert len(np.unique(cur)) <= k


def test_selection_rules(blobs):
    X = blobs[0]
    ref = ClusterDC().fit(X)
    assert ClusterDC(selection="first_gap").fit(X).n_clusters_ == ref.first_gap_k_
    assert ClusterDC(selection="elbow").fit(X).n_clusters_ == ref.elbow_k_
    assert ClusterDC(selection=2).fit(X).n_clusters_ == 2
    assert ClusterDC(selection=999).fit(X).n_clusters_ == ref.max_k_
    local = ClusterDC(bandwidth="local").fit(X)
    assert local.n_clusters_ == local.elbow_k_


def test_reproducible(blobs):
    a = ClusterDC().fit(blobs[0])
    b = ClusterDC().fit(blobs[0])
    np.testing.assert_array_equal(a.labels_, b.labels_)
    np.testing.assert_array_equal(a.membership_, b.membership_)


def test_dataframe_input(blobs):
    df = pd.DataFrame(blobs[0], columns=["a", "b"])
    a = ClusterDC().fit(df)
    b = ClusterDC().fit(blobs[0])
    np.testing.assert_array_equal(a.labels_, b.labels_)
    np.testing.assert_array_equal(ClusterDC().fit_predict(df), a.labels_)


def test_precomputed_embedding(blobs):
    X = np.hstack([blobs[0], np.zeros((len(blobs[0]), 3))])
    m = ClusterDC().fit(X, embedding=blobs[0])
    np.testing.assert_array_equal(m.embedding_, blobs[0])
    with pytest.raises(ValueError):
        ClusterDC().fit(X, embedding=blobs[0][:10])


def test_options(blobs):
    X = blobs[0]
    for kw in (
        {"bandwidth": "robust"},
        {"kde_engine": "exact"},
        {"grid_size": 64, "cluster_grid": None},
        {"levels": 40},
        {"min_points": 5},
        {"bandwidth": "local", "kde_neighbors": 20},
    ):
        m = ClusterDC(**kw).fit(X)
        assert m.max_k_ >= 1


def test_errors(blobs):
    X = blobs[0]
    with pytest.raises(ValueError):
        ClusterDC("hyperbolic").fit(X)
    with pytest.raises(ValueError):
        ClusterDC(bandwidth="x").fit(X)
    with pytest.raises(ValueError):
        ClusterDC(selection="best").fit(X)
    with pytest.raises(ValueError):
        ClusterDC(selection=0).fit(X)
    with pytest.raises(ValueError):
        ClusterDC(min_points=0).fit(X)
    with pytest.raises(ValueError):
        ClusterDC(embedding="none").fit(np.zeros((10, 3)))
    bad = X.copy()
    bad[3, 1] = np.nan
    with pytest.raises(ValueError, match="NaN"):
        ClusterDC().fit(bad)
    with pytest.raises(ValueError):
        ClusterDC().fit(X[:2])
    with pytest.raises(NotFittedError):
        ClusterDC().labels_for(1)
    m = ClusterDC().fit(X)
    with pytest.raises(ValueError):
        m.labels_for(m.max_k_ + 1)
    with pytest.raises(ValueError):
        m.labels_for(0)


def test_refit_clears_state(blobs):
    m = ClusterDC()
    m.fit(blobs[0])
    k1 = m.max_k_
    m.fit(blobs[0][:300])
    assert len(m.labels_) == 300
    assert m.max_k_ >= 1 and k1 >= 1


def test_uncertain_labels(blob_model):
    m = blob_model
    n = len(m.labels_)
    for frac in (0.0, 0.1, 0.33):
        lab = m.uncertain_labels(frac)
        assert int((lab == -1).sum()) == round(frac * n)
        keep = lab >= 0
        np.testing.assert_array_equal(lab[keep], m.labels_[keep])
    ent = m.uncertain_labels(0.2, method="entropy")
    assert int((ent == -1).sum()) == round(0.2 * n)
    summary = m.uncertainty_summary(0.1)
    assert summary["method"] == "embedding" and summary["n_uncertain"] == round(0.1 * n)
    assert (m.uncertain_labels(0.5, k=1) == -1).sum() == round(0.5 * n)


def test_centers_and_summary(blobs, blob_model):
    X, _ = blobs
    centers = blob_model.cluster_centers()
    assert len(centers) == blob_model.n_clusters_
    assert centers["n"].sum() == len(X)
    for col in ("peak_x", "membership_x", "density_x"):
        assert centers[col].notna().all()
    summ = blob_model.summary(pd.DataFrame(X, columns=["u", "v"]))
    assert summ.loc[(0, "count"), "u"] == (blob_model.labels_ == 0).sum()
    assert set(summ.index.get_level_values("statistic")) == {"count", "mean", "std", "min", "max", "median"}


def test_version_matches_metadata():
    from importlib.metadata import version

    import clusterdc

    assert clusterdc.__version__ == version("clusterdc")


def test_repr():
    assert repr(ClusterDC()) == "ClusterDC(data_type='euclidean')"
    assert "bandwidth='local'" in repr(ClusterDC("spherical", bandwidth="local"))


@pytest.fixture(scope="module")
def joint_sets():
    X, y, centers = synthetic.make_orientations(
        n_clusters=3, points_per_cluster=120, kappa=60, noise=0.0, random_state=7, return_centers=True
    )
    return X, y, centers


@pytest.mark.slow
def test_spherical_with_pacmap(joint_sets):
    pytest.importorskip("pacmap")
    X, y, centers = joint_sets
    m = ClusterDC("spherical").fit(X)
    assert m.embedding_.shape == (len(X), 2)
    # Two of the sets are ~30° apart, and the global hemisphere flip before PaCMAP
    # separates 10 poles of the third set from the rest of it.
    assert adjusted_rand_score(y, m.labels_for(3)) > 0.85
    c = m.cluster_centers(3)
    from clusterdc.orientation import angular_distance

    for dip, dd in centers:
        dist = angular_distance(np.full(3, dip), np.full(3, dd), c["membership_dip"], c["membership_dip_direction"])
        assert dist.min() < 6.0


def test_spherical_inputs(joint_sets):
    X, _, _ = joint_sets
    rng = np.random.default_rng(0)
    emb = rng.normal(size=(len(X), 2))
    a = ClusterDC("spherical").fit(X, embedding=emb)
    b = ClusterDC("spherical").fit(dip=X[:, 0], dip_direction=X[:, 1], embedding=emb)
    strike = (X[:, 1] - 90.0) % 360.0
    c = ClusterDC("spherical", orientation="strike").fit(np.column_stack([X[:, 0], strike]), embedding=emb)
    np.testing.assert_array_equal(a.labels_, b.labels_)
    np.testing.assert_array_equal(a.labels_, c.labels_)
    np.testing.assert_allclose(c.dip_direction_ % 360, X[:, 1] % 360, atol=1e-9)
    assert a.unit_vectors_.shape == (len(X), 3)
    assert a.uncertainty_summary(0.1, k=max(2, a.n_clusters_) if a.max_k_ >= 2 else 1)["method"] in (
        "stereonet",
        "entropy",
    )
    with pytest.raises(ValueError):
        ClusterDC("spherical").fit(np.column_stack([X[:, 0] + 100, X[:, 1]]), embedding=emb)
    with pytest.raises(ValueError):
        ClusterDC("spherical").fit(X[:, :1], embedding=emb)
    with pytest.raises(ValueError):
        ClusterDC("spherical", embedding="none").fit(X)


@pytest.mark.slow
def test_euclidean_high_dimensional():
    pytest.importorskip("pacmap")
    rng = np.random.default_rng(1)
    centers = rng.normal(0, 6, (3, 6))
    X = np.vstack([rng.normal(c, 1.0, (150, 6)) for c in centers])
    y = np.repeat(np.arange(3), 150)
    m = ClusterDC().fit(X)
    assert m.embedding_.shape == (450, 2)
    assert adjusted_rand_score(y, m.labels_for(3)) > 0.95
