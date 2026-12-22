# Changelog

## 1.0.0

A rewrite that merges the Euclidean and stereonet versions of ClusterDC into one
library. The API is new; version 0.0.7 remains available (`pip install clusterdc==0.0.7`).

- One estimator, `ClusterDC`, for Euclidean data (`data_type="euclidean"`) and
  plane orientations (`data_type="spherical"`, dip / dip direction or strike).
- PaCMAP embedding built in: Euclidean distance for tables, angular distance for
  hemisphere-coherent plane normals.
- Nested hierarchical clustering: the k-cluster solution splits one cluster of the
  (k−1)-cluster solution. All k up to the number of separable peaks come from one fit.
- Fuzzy membership: anisotropic Gaussian membership modulated by KDE density.
- Number of clusters by maximum k, first gap or elbow of the separability curve.
- Uncertainty filter: grey out the least certain fraction of samples (Mahalanobis
  margin in the embedding, angular margin on the sphere, or membership entropy).
- Improved KDE (default): binned FFT for global bandwidths, exact k-NN kernels for the
  local bandwidth, automatic grid size. The exact KDE of the applications is available
  with `kde_engine="exact"`.
- Compiled C++ kernels (KDE, point-in-polygon, contour containment, assignment) with an
  equivalent pure-Python fallback.
- Cluster centres (peak, membership- and density-weighted), per-cluster variable
  statistics, CSV readers, bundled example datasets, synthetic generators and plots.
