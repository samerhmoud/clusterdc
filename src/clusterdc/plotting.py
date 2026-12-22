"""Plots of fitted :class:`~clusterdc.ClusterDC` models.

Requires the ``plot`` extra: ``pip install "clusterdc[plot]"``. Importing this
module registers mplstereonet's ``"stereonet"`` projection when it is installed.
"""

from __future__ import annotations

import contextlib
from typing import TYPE_CHECKING, Any, Optional

import numpy as np

from .orientation import strike_from_dip_direction

with contextlib.suppress(ImportError):
    import mplstereonet  # noqa: F401

if TYPE_CHECKING:
    from .core import ClusterDC

UNCERTAIN_COLOR = "#b0b0b0"


def _plt():
    try:
        import matplotlib.pyplot as plt
    except ImportError as exc:  # pragma: no cover - depends on environment
        raise ImportError('plotting needs matplotlib: pip install "clusterdc[plot]"') from exc
    return plt


def cluster_colors(k: int) -> list:
    """``k`` distinct colours (tab10, then tab20, then evenly spaced hues)."""
    plt = _plt()
    if k <= 10:
        cmap = plt.get_cmap("tab10")
        return [cmap(i) for i in range(k)]
    if k <= 20:
        cmap = plt.get_cmap("tab20")
        return [cmap(i) for i in range(k)]
    cmap = plt.get_cmap("hsv")
    return [cmap(i / k) for i in range(k)]


def _ax(ax, **subplot_kw):
    if ax is not None:
        return ax
    plt = _plt()
    _, ax = plt.subplots(subplot_kw=subplot_kw or None)
    return ax


def _labels(model: ClusterDC, k: Optional[int], fraction: float) -> tuple[np.ndarray, int]:
    k = model._k(k)
    lab = model.uncertain_labels(fraction, k) if fraction > 0 else model.labels_for(k)
    return lab, k


def plot_density(model: ClusterDC, ax=None, show_points: bool = True, cmap: str = "viridis", **scatter_kw: Any):
    """KDE of the embedding with the samples on top."""
    model._require_fit()
    ax = _ax(ax)
    kde = model.kde_
    mesh = ax.pcolormesh(kde.x, kde.y, kde.density, shading="auto", cmap=cmap)
    ax.figure.colorbar(mesh, ax=ax, label="density")
    if show_points:
        kw = {"s": 3, "c": "white", "alpha": 0.5, "linewidths": 0}
        kw.update(scatter_kw)
        ax.scatter(model.embedding_[:, 0], model.embedding_[:, 1], **kw)
    ax.set_xlabel("embedding 1")
    ax.set_ylabel("embedding 2")
    return ax


def plot_clusters(
    model: ClusterDC,
    k: Optional[int] = None,
    ax=None,
    uncertain_fraction: float = 0.0,
    show_peaks: bool = True,
    show_contours: bool = True,
    **scatter_kw: Any,
):
    """Samples in the embedding coloured by cluster.

    ``uncertain_fraction`` greys out that fraction of the least certain samples;
    ``show_contours`` draws each cluster's separating density contour.
    """
    lab, k = _labels(model, k, uncertain_fraction)
    ax = _ax(ax)
    colors = cluster_colors(k)
    emb = model.embedding_
    kw = {"s": 6, "linewidths": 0}
    kw.update(scatter_kw)
    grey = lab < 0
    if grey.any():
        ax.scatter(emb[grey, 0], emb[grey, 1], color=UNCERTAIN_COLOR, label="uncertain", **kw)
    for c in range(k):
        m = lab == c
        if m.any():
            ax.scatter(emb[m, 0], emb[m, 1], color=colors[c], label=f"cluster {c}", **kw)
    pipe = model.pipeline_
    if show_contours:
        for c, idx in enumerate(pipe.separating[k - 1]):
            if not isinstance(idx, (int, np.integer)):
                continue
            xs, ys = pipe.polygon[int(idx)]
            ax.plot(np.append(xs, xs[0]), np.append(ys, ys[0]), color=colors[c], lw=1.2)
    if show_peaks:
        peaks = model.peaks_for(k)
        ax.scatter(peaks[:, 0], peaks[:, 1], marker="X", s=80, c="black", edgecolors="white", zorder=5)
    ax.set_xlabel("embedding 1")
    ax.set_ylabel("embedding 2")
    ax.legend(markerscale=2, fontsize="small")
    return ax


def plot_membership(model: ClusterDC, cluster: int, k: Optional[int] = None, ax=None, cmap: str = "magma", **kw):
    """Samples coloured by their fuzzy membership in ``cluster``."""
    k = model._k(k)
    if not 0 <= cluster < k:
        raise ValueError(f"cluster must be between 0 and {k - 1}")
    memb = model.membership_for(k)[:, cluster]
    ax = _ax(ax)
    sc = ax.scatter(model.embedding_[:, 0], model.embedding_[:, 1], c=memb, cmap=cmap, vmin=0, vmax=1, s=6, **kw)
    ax.figure.colorbar(sc, ax=ax, label=f"membership in cluster {cluster}")
    ax.set_xlabel("embedding 1")
    ax.set_ylabel("embedding 2")
    return ax


def plot_separability(model: ClusterDC, ax=None):
    """Separability of each candidate peak, with the k chosen by each rule marked."""
    model._require_fit()
    ax = _ax(ax)
    table = model.separability_
    ks = table.index.to_numpy()
    ax.plot(ks, table["separability"].to_numpy(), "o-", color="black")
    marks = {"max": model.max_k_, "first gap": model.first_gap_k_, "elbow": model.elbow_k_}
    styles = {"max": "tab:blue", "first gap": "tab:orange", "elbow": "tab:green"}
    for name, kk in marks.items():
        ax.axvline(kk, color=styles[name], ls="--", lw=1, label=f"{name} (k={kk})")
    ax.set_xticks(ks)
    ax.set_xlabel("k (peaks ranked by separability)")
    ax.set_ylabel("separability")
    ax.set_ylim(0, 1.05)
    ax.legend(fontsize="small")
    return ax


def plot_stereonet(
    model: ClusterDC,
    k: Optional[int] = None,
    ax=None,
    uncertain_fraction: float = 0.0,
    show_centers: bool = True,
    center: str = "membership",
    **pole_kw: Any,
):
    """Poles on a lower-hemisphere equal-area stereonet, coloured by cluster.

    Needs ``mplstereonet``. ``center`` picks which cluster centre to draw as a
    great circle: ``"peak"``, ``"membership"`` or ``"density"``.
    """
    if model.data_type != "spherical":
        raise ValueError("plot_stereonet needs a model fitted on spherical data")
    try:
        import mplstereonet  # noqa: F401
    except ImportError as exc:  # pragma: no cover - depends on environment
        raise ImportError('stereonet plots need mplstereonet: pip install "clusterdc[plot]"') from exc
    lab, k = _labels(model, k, uncertain_fraction)
    ax = _ax(ax, projection="stereonet")
    colors = cluster_colors(k)
    strike = strike_from_dip_direction(model.dip_direction_)
    dip = model.dip_
    kw = {"markersize": 3}
    kw.update(pole_kw)
    grey = lab < 0
    if grey.any():
        ax.pole(strike[grey], dip[grey], "o", color=UNCERTAIN_COLOR, label="uncertain", **kw)
    for c in range(k):
        m = lab == c
        if m.any():
            ax.pole(strike[m], dip[m], "o", color=colors[c], label=f"cluster {c}", **kw)
    if show_centers:
        centers = model.cluster_centers(k, labels=lab)
        dcol, ddcol = f"{center}_dip", f"{center}_dip_direction"
        if dcol not in centers.columns:
            raise ValueError("center must be 'peak', 'membership' or 'density'")
        for c in range(k):
            d, dd = centers[dcol].iloc[c], centers[ddcol].iloc[c]
            if np.isfinite(d) and np.isfinite(dd):
                ax.plane(float(strike_from_dip_direction(dd)), d, color=colors[c], lw=1.5)
    ax.grid(True)
    ax.legend(fontsize="small", loc="upper left", bbox_to_anchor=(1.05, 1.0))
    return ax
