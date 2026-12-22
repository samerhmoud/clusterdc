"""ClusterDC: density-based fuzzy clustering for Euclidean and spherical data.

Quick start::

    from clusterdc import ClusterDC
    model = ClusterDC().fit(X)                       # Euclidean (PaCMAP if d > 2)
    model = ClusterDC("spherical").fit(dip=d, dip_direction=dd)   # joint sets
    model.labels_, model.membership_, model.separability_
"""

from . import datasets, embedding, io, orientation, preprocessing, stats, synthetic, uncertainty
from ._backend import get_backend, get_num_threads, has_cpp, set_backend, set_num_threads
from ._version import __version__
from .core import ClusterDC, NotFittedError
from .kde import KDEResult, estimate_density

__all__ = [
    "ClusterDC",
    "NotFittedError",
    "KDEResult",
    "estimate_density",
    "datasets",
    "embedding",
    "io",
    "orientation",
    "preprocessing",
    "stats",
    "synthetic",
    "uncertainty",
    "has_cpp",
    "get_backend",
    "set_backend",
    "get_num_threads",
    "set_num_threads",
    "__version__",
]
