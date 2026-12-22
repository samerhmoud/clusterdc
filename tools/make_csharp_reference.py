"""Generate improved-KDE fixtures from the original C# implementation.

Development tool. Build ``tools/csharp_reference`` first (see its Program.cs),
then::

    python tools/make_csharp_reference.py --exe <path to KdeRef(.exe)>

Writes ``tests/data/csharp_<case>_<mode>.npz`` with the points and the C# grid,
density, per-point density and bandwidth scale.
"""

from __future__ import annotations

import argparse
import subprocess
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
OUT = HERE.parent / "tests" / "data"
DATA = HERE.parent / "src" / "clusterdc" / "datasets"


def point_sets() -> dict[str, np.ndarray]:
    from sklearn.datasets import make_blobs, make_moons

    sets = {
        "bimodal": pd.read_csv(DATA / "bimodal.csv")[["x", "y"]].to_numpy(float),
        "blobs": make_blobs(n_samples=600, centers=3, cluster_std=0.5, random_state=42)[0],
        "moons": make_moons(n_samples=600, noise=0.1, random_state=42)[0],
        "joints_embedding": np.load(OUT / "ref_joints_scott.npz")["embedding"],
    }
    training = pd.read_csv(DATA / "pacmap_training.csv").to_numpy(float)
    sets["pacmap_training"] = training[np.random.default_rng(0).choice(len(training), 4000, replace=False)]
    sets["anisotropic"] = np.random.default_rng(1).multivariate_normal([0, 0], [[4.0, 1.9], [1.9, 1.0]], 500) * 1e3
    return sets


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--exe", required=True)
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as tmp:
        for name, pts in point_sets().items():
            csv = Path(tmp) / f"{name}.csv"
            np.savetxt(csv, pts, delimiter=",", header="x,y", comments="", fmt="%.17g")
            for mode in ("scott", "robust", "local"):
                prefix = Path(tmp) / f"{name}_{mode}"
                subprocess.run([args.exe, str(csv), mode, str(prefix)], check=True)
                with open(f"{prefix}_grid.csv") as fh:
                    gx, gy, bw = fh.read().strip().splitlines()
                np.savez_compressed(
                    OUT / f"csharp_{name}_{mode}.npz",
                    points=pts,
                    bandwidth=mode,
                    x=np.array(gx.split(","), dtype=float),
                    y=np.array(gy.split(","), dtype=float),
                    bandwidth_scale=float(bw),
                    density=np.loadtxt(f"{prefix}_density.csv", delimiter=",", ndmin=2),
                    point_density=np.loadtxt(f"{prefix}_points.csv", ndmin=1),
                )
                print(name, mode, "ok")


if __name__ == "__main__":
    main()
