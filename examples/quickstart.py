"""ClusterDC quick start: Euclidean and spherical data.

Run with ``python examples/quickstart.py`` after ``pip install "clusterdc[plot]"``.
"""

import matplotlib.pyplot as plt

from clusterdc import ClusterDC, datasets, plotting, synthetic

# ── Euclidean data ──────────────────────────────────────────────────────────
X, truth = synthetic.make_moons(600, noise=0.08)
model = ClusterDC(bandwidth="local").fit(X)
print(f"moons: {model.max_k_} separable peaks, selected k = {model.n_clusters_} (elbow)")
print(model.separability_.round(3))

fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))
plotting.plot_density(model, ax=axes[0])
plotting.plot_clusters(model, k=2, ax=axes[1], uncertain_fraction=0.05)
plotting.plot_separability(model, ax=axes[2])
fig.tight_layout()

# Higher-dimensional data are embedded with PaCMAP automatically:
#   model = ClusterDC().fit(table_with_many_columns)
#   model.summary(table_with_many_columns)   # per-cluster statistics

# ── spherical data: joint sets ──────────────────────────────────────────────
joints = datasets.load_joints(1000)
sets = ClusterDC("spherical").fit(dip=joints["dip"], dip_direction=joints["dip_direction"])
print(f"\njoints: {sets.n_clusters_} sets")
print(sets.cluster_centers().round(1))
print(sets.uncertainty_summary(0.10))

fig = plt.figure(figsize=(12, 5))
ax1 = fig.add_subplot(1, 2, 1)
plotting.plot_clusters(sets, ax=ax1, show_contours=False)
ax2 = fig.add_subplot(1, 2, 2, projection="stereonet")
plotting.plot_stereonet(sets, ax=ax2, uncertain_fraction=0.10)
fig.tight_layout()
plt.show()
