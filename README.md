# ClusterDC

Density-based fuzzy clustering for **Euclidean** and **spherical** (orientation)
data.

ClusterDC reduces samples to two dimensions with
[PaCMAP](https://github.com/YingfanWang/PaCMAP), estimates their density with a
kernel density estimate (KDE) and contours it. Each density peak separated from
denser peaks by a low saddle becomes a cluster candidate. Candidates are ranked by
**separability**:

```text
separability = 1 − saddle density / peak density
```

The k-cluster solution for every k is nested in the (k−1)-cluster one. Every
sample gets a hard label and a fuzzy membership in each cluster.

- **Euclidean data**: any table of numeric variables. Two-dimensional data are
  clustered directly; higher-dimensional data are embedded with PaCMAP first.
- **Spherical data**: planes given as dip / dip direction, such as joint sets
  plotted on a stereonet. Plane normals are embedded with angular distance.

## Installation

```bash
pip install clusterdc            # core
pip install "clusterdc[plot]"    # + matplotlib and mplstereonet for plots
```

Pre-built wheels are available for Python 3.9 to 3.15 on Windows, macOS (Intel
and Apple Silicon) and Linux (x86-64 and ARM64). They include a compiled C++
extension, so nothing needs to be installed by hand. On other platforms, pip
builds the extension from source.

PaCMAP is not installed automatically in two cases, because its dependencies
have no pre-built wheels there yet:

- Python 3.15 on any platform (`faiss-cpu`);
- Python 3.14 and later on Intel Macs (`numba`).

Everything else works in those cases, including clustering 2-D data and
pre-computed embeddings. Once the dependencies catch up, add PaCMAP with
`pip install "clusterdc[pacmap]"`.

## Quick start

```python
from clusterdc import ClusterDC, datasets, synthetic

# Euclidean: 2-D data are clustered directly, d > 2 is embedded with PaCMAP
X, _ = synthetic.make_blobs(600, n_clusters=3)
model = ClusterDC().fit(X)
model.n_clusters_        # selected number of clusters
model.labels_            # hard labels 0 … k−1
model.membership_        # (n, k) fuzzy membership, rows sum to 1
model.separability_      # ranked peaks with separability and gaps

# Spherical: joint orientations (dip, dip direction in degrees)
joints = datasets.load_joints(1000)
model = ClusterDC("spherical").fit(dip=joints["dip"], dip_direction=joints["dip_direction"])
model.cluster_centers()  # peak / membership- / density-weighted mean planes
```

The [tutorial notebook](examples/tutorial.ipynb) walks through every feature with
plots: choosing k, fuzzy membership and uncertain samples, KDE bandwidths and
engines, multivariate data, and joint sets on a stereonet.

### Choosing the number of clusters

Every k from 1 to `max_k_` is available after a single fit:

```python
model.max_k_, model.first_gap_k_, model.elbow_k_
labels4 = model.labels_for(4)
memb4 = model.membership_for(4)
```

`selection` sets which k fills `labels_`:

| `selection` | Meaning |
|---|---|
| `"max"` | All well-separated peaks. |
| `"first_gap"` | The largest drop in separability. |
| `"elbow"` | The elbow of the separability curve. |
| an integer | Exactly that many clusters. |

The default, `"auto"`, uses `"max"` for the global bandwidths and `"elbow"` for
the local one.

### Uncertain samples

```python
labels = model.uncertain_labels(0.10)   # the 10 % least certain samples → −1
model.uncertainty_summary(0.10)
model.entropy()                         # normalised membership entropy per sample
```

Uncertainty is measured with one of three methods:

- **Euclidean data**: the Mahalanobis margin between a sample's cluster and the
  runner-up cluster in the embedding.
- **Spherical data**: the angular margin between the two clusters on the sphere.
- **Either data type**: `method="entropy"`, the entropy of the membership.

### Statistics and plots

```python
model.summary(X_original)          # per-cluster count, mean, std, min, max, median
from clusterdc import plotting
plotting.plot_clusters(model)      # embedding coloured by cluster, separating contours
plotting.plot_separability(model)
plotting.plot_stereonet(model)     # spherical data (needs mplstereonet)
```

## Options

| Parameter | Default | Description |
|---|---|---|
| `data_type` | `"euclidean"` | `"euclidean"` or `"spherical"`. |
| `bandwidth` | `"scott"` | KDE bandwidth: `"scott"`, `"robust"` (robust Scott) or `"local"` (anisotropic k-NN). |
| `kde_engine` | `"improved"` | `"improved"`: binned FFT for global bandwidths, exact k-NN kernels and an automatic grid. `"exact"`: direct summation. |
| `grid_size` | automatic | KDE grid resolution. |
| `kde_neighbors` | `clip(⌊√n⌋, 10, 50)` | Neighbours for the local bandwidth. |
| `levels` | 80 (150 for spherical data with Scott's bandwidth) | Number of contour levels. |
| `cluster_grid` | `"auto"` | Resolution the density is resampled to before contouring. |
| `min_points` | 1 | Contours with fewer samples are ignored. |
| `selection` | `"auto"` | How the number of clusters is chosen (see above). |
| `embedding` | `"auto"` | `"pacmap"`, or `"none"` for 2-D data. |
| `pacmap_params` | see `clusterdc.embedding` | PaCMAP settings; `random_state=42` makes runs reproducible. |
| `orientation` | `"dip_direction"` | Use `"strike"` for right-hand-rule strike input. |

Pre-computed 2-D coordinates can be clustered directly:
`ClusterDC().fit(X, embedding=coords)`.

## Performance

The geometric kernels are written in C++ and run in parallel:

- KDE summation;
- point-in-polygon tests;
- contour containment;
- Mahalanobis assignment.

The global-bandwidth KDE uses FFT convolution. Two helpers control the backend:

- `clusterdc.set_num_threads(n)` sets the number of threads.
- `clusterdc.set_backend("python")` forces the NumPy fallback.

Setting the environment variable `CLUSTERDC_DISABLE_CPP=1` also forces the
fallback.

## Citation

Spherical ClusterDC, separability plot, and soft membership:

Hmoud, S. (2026). *Identification of rock discontinuity sets using ClusterDC with
soft membership*. Geodata and AI, 100105.
<https://doi.org/10.1016/j.geoai.2026.100105> (Open access:
<https://www.sciencedirect.com/science/article/pii/S3050483X26000547>)

Original ClusterDC algorithm:

Meyrieux, M., Hmoud, S., van Geffen, P., Kaeter, D. *CLUSTERDC: A New Density-Based
Clustering Algorithm and its Application in a Geological Material Characterization
Workflow*. Nat Resour Res (2024). <https://doi.org/10.1007/s11053-024-10379-5>

PaCMAP: Wang, Y., Huang, H., Rudin, C., Shaposhnik, Y. (2021). Understanding How
Dimension Reduction Tools Work. *JMLR* 22(201), 1–73.

## License

MIT
