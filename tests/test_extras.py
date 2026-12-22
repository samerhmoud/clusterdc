"""Datasets, IO, preprocessing, synthetic generators, statistics and plotting."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from clusterdc import ClusterDC, datasets, io, preprocessing, stats, synthetic


def test_datasets():
    assert set(datasets.list_datasets()) == {"joints_1000", "joints_5000", "pacmap_training", "bimodal"}
    j = datasets.load_joints(1000)
    assert list(j.columns) == ["dip", "dip_direction"] and len(j) == 1000
    assert len(datasets.load_joints(5000)) == 5000
    assert list(datasets.load_pacmap_training().columns) == ["x", "y"]
    assert datasets.load_bimodal().shape == (240, 2)
    with pytest.raises(ValueError):
        datasets.load_joints(10)


def test_read_orientations(tmp_path):
    df = pd.DataFrame({"ID": [1, 2, 3, 4], "Dip": [10, "x", 30, 40], "Dip Direction": [370, 20, 30, None]})
    path = tmp_path / "o.csv"
    df.to_csv(path, index=False)
    out = io.read_orientations(path)
    assert list(out.columns[:2]) == ["dip", "dip_direction"]
    assert len(out) == 2 and "ID" in out.columns
    assert out["dip_direction"].iloc[0] == 10.0
    s = io.read_orientations(pd.DataFrame({"dip": [20.0], "strike": [0.0]}))
    assert s["dip_direction"].iloc[0] == 90.0
    with pytest.raises(KeyError):
        io.read_orientations(pd.DataFrame({"a": [1]}))
    with pytest.raises(KeyError):
        io.read_orientations(pd.DataFrame({"dip": [1]}))


def test_read_table(tmp_path):
    df = pd.DataFrame({"name": list("abcd"), "u": [1, 2, None, 4], "v": [1.0, 2.0, 3.0, 4.0]})
    path = tmp_path / "t.csv"
    df.to_csv(path, index=False)
    X, names, rows = io.read_table(path)
    assert names == ["u", "v"] and X.shape == (3, 2)
    assert list(rows["name"]) == ["a", "b", "d"]
    X2, names2, _ = io.read_table(df, columns=["v"])
    assert names2 == ["v"] and X2.shape == (4, 1)
    with pytest.raises(KeyError):
        io.read_table(df, columns=["w"])


def test_preprocessing():
    X = np.array([[1.0, 5.0], [3.0, 5.0], [5.0, 5.0]])
    z = preprocessing.standardize(X)
    np.testing.assert_allclose(z[:, 0], [-1.224744871391589, 0, 1.224744871391589])
    np.testing.assert_allclose(z[:, 1], 0)
    lg = preprocessing.log_transform(X)
    np.testing.assert_allclose(lg[:, 0], np.log([1, 3, 5]))
    np.testing.assert_allclose(preprocessing.transform(X, "none"), X)
    with pytest.raises(ValueError):
        preprocessing.transform(X, "boxcox")
    kind, _, valid = preprocessing.classify_column(pd.Series(np.arange(100.0)))
    assert kind == "continuous" and valid.all()
    assert preprocessing.classify_column(pd.Series(["a", "b", None]))[0] == "categorical"


def test_synthetic_generators():
    for fn in (synthetic.make_blobs, synthetic.make_moons, synthetic.make_spirals):
        X, y = fn(300, random_state=1)
        assert X.shape == (300, 2) and y.shape == (300,)
        X2, _ = fn(300, random_state=1)
        np.testing.assert_array_equal(X, X2)
    for shape in synthetic.SHAPES:
        X, y, c = synthetic.make_orientations(shape=shape, noise=0.2, size_ratio=3.0, return_centers=True)
        assert X.shape[1] == 2 and len(X) == len(y)
        assert np.all((X[:, 0] >= 0) & (X[:, 0] <= 90))
        assert np.all((X[:, 1] >= 0) & (X[:, 1] < 360))
        assert (y == -1).sum() > 0 and c.shape == (3, 2)
    with pytest.raises(ValueError):
        synthetic.make_orientations(shape="cube")


def test_synthetic_orientation_centres():
    from clusterdc.orientation import mean_orientation

    X, y, centers = synthetic.make_orientations(kappa=200, noise=0.0, return_centers=True, random_state=3)
    for c in range(3):
        d, dd = mean_orientation(X[y == c, 0], X[y == c, 1])
        assert d == pytest.approx(centers[c, 0], abs=3)
        assert np.cos(np.radians(dd - centers[c, 1])) > np.cos(np.radians(5))


def test_variable_summary():
    X = np.array([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]])
    s = stats.variable_summary(X, [0, 0, 1], names=["a", "b"])
    assert s.loc[(0, "mean"), "a"] == 2.0
    assert s.loc[(1, "count"), "b"] == 1.0
    with pytest.raises(ValueError):
        stats.variable_summary(X, [0, 1])


def test_plotting(tmp_path):
    mpl = pytest.importorskip("matplotlib")
    mpl.use("Agg")
    import matplotlib.pyplot as plt

    from clusterdc import plotting

    X, _ = synthetic.make_blobs(300, random_state=0)
    m = ClusterDC().fit(X)
    for fn, kw in (
        (plotting.plot_density, {}),
        (plotting.plot_clusters, {"uncertain_fraction": 0.1}),
        (plotting.plot_membership, {"cluster": 0}),
        (plotting.plot_separability, {}),
    ):
        ax = fn(m, **kw)
        ax.figure.savefig(tmp_path / f"{fn.__name__}.png")
        plt.close(ax.figure)
    with pytest.raises(ValueError):
        plotting.plot_stereonet(m)
    assert len(plotting.cluster_colors(25)) == 25


def test_stereonet_plot(tmp_path):
    mpl = pytest.importorskip("matplotlib")
    pytest.importorskip("mplstereonet")
    mpl.use("Agg")
    import matplotlib.pyplot as plt

    from clusterdc import plotting

    X, _ = synthetic.make_orientations(points_per_cluster=60, noise=0.0, random_state=2)
    emb = np.random.default_rng(0).normal(size=(len(X), 2))
    m = ClusterDC("spherical").fit(X, embedding=emb)
    ax = plotting.plot_stereonet(m, uncertain_fraction=0.1)
    ax.figure.savefig(tmp_path / "stereonet.png")
    plt.close(ax.figure)
