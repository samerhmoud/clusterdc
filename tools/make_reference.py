"""Generate regression fixtures from the original ClusterDC applications.

Development tool, not part of the package. It imports the two original GUI
applications (pure-Python code paths), runs their KDE → ClusterDC → fuzzy
membership → grey-mask flow on fixed inputs exactly as the apps do, and stores
the results in ``tests/data/ref_<case>.npz``. ``tests/test_reference.py``
checks that the library reproduces them.

Run with an interpreter that has the apps' dependencies (PyQt5, networkx, …)::

    python tools/make_reference.py --apps "<dir containing the two app folders>"
"""

from __future__ import annotations

import argparse
import importlib.util
import io
import os
import sys
import time
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
OUT = HERE.parent / "tests" / "data"
DATA = HERE.parent / "src" / "clusterdc" / "datasets"
EUCLID_APP = "02 Fuzzy ClusterDC on Scatter Plots V2 - Final/Fuzzy_ClusterDC_multivariate.py"
SPHERE_APP = "03 Fuzzy ClusterDC with Stereonets V6 - Final/Fuzzy_ClusterDC_cpp.py"
SLIDERS = (5, 10, 25, 50)


def load_app(path: Path, name: str):
    os.environ["STEREONET_SKIP_CPP"] = "1"
    os.environ["MULTIVARIATE_SKIP_CPP"] = "1"
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    with redirect_stdout(io.StringIO()):
        spec.loader.exec_module(mod)
    return mod


def run_pipeline(app, emb, x, y, f, f_i, levels):
    asg, memb, info = app.nb_clusterdc_pipeline_hierarchical(emb, x, y, f, f_i, levels=levels, min_point=1)
    return asg, memb, info


def pack(out: dict, prefix: str, asg, memb, info) -> None:
    out[f"{prefix}max_k"] = info["max_k"]
    out[f"{prefix}first_gap_k"] = info["first_gap_k"]
    out[f"{prefix}elbow_k"] = info["elbow_k"]
    out[f"{prefix}separability"] = info["well_sep"]["separability"].values[:-1].astype(float)
    out[f"{prefix}labels"] = np.array(asg, dtype=np.int64)
    for k, m in enumerate(memb, start=1):
        out[f"{prefix}membership_{k}"] = np.asarray(m, dtype=np.float64)


def euclid_case(eu, st, name: str, emb: np.ndarray, bandwidth: str) -> dict:
    emb = np.ascontiguousarray(emb, dtype=np.float64)
    n = eu._estimate_smart_grid(emb)
    if bandwidth == "local":
        cache = eu._kde_knn_aniso(emb, n, n, k=None)
        target = 70
    else:
        cache = eu._kde_pilot(emb, n, n, robust_bw=(bandwidth == "robust"))
        target = 80
    x, y, f = eu._downsample_kde_grid(cache["xx"], cache["yy"], cache["pilot_grid"], target)
    t = time.perf_counter()
    asg, memb, info = run_pipeline(eu, emb, x, y, f, cache["f_i"], 80)
    out = {
        "data_type": "euclidean",
        "bandwidth": bandwidth,
        "embedding": emb,
        "grid": n,
        "density": np.asarray(cache["pilot_grid"]),
        "point_density": np.asarray(cache["f_i"]),
    }
    pack(out, "", asg, memb, info)
    for k in range(2, len(asg) + 1):
        hard = np.asarray(asg[k - 1], dtype=int)
        for s in SLIDERS:
            mask, _, _mode = eu._grey_mask_for_fuzzy_slider(memb[k - 1], s, hard_assignment=hard, embedding_xy=emb)
            out[f"grey_{k}_{s}"] = np.asarray(mask, dtype=bool)
    # Same inputs through the stereonet application's pipeline (other trimming variant).
    asg2, memb2, info2 = run_pipeline(st, emb, x, y, f, cache["f_i"], 80)
    pack(out, "other_", asg2, memb2, info2)
    print(f"  {name}/{bandwidth}: grid {n}, max_k {info['max_k']}, {time.perf_counter() - t:.1f}s")
    return out


def sphere_case(st, eu, name: str, strike: np.ndarray, dip: np.ndarray, emb: np.ndarray, bandwidth: str) -> dict:
    emb = np.ascontiguousarray(emb, dtype=np.float64)
    n = st._estimate_smart_grid(emb)

    def kde(m):
        if bandwidth == "local":
            return st._kde_knn_aniso(emb, m, m, k=None)
        return st._kde_pilot(emb, m, m, robust_bw=(bandwidth == "robust"))

    cache = kde(n)
    rec = cache.get("recommended_grid", n)
    if rec != n:
        cache = kde(rec)
        n = rec
    if bandwidth == "local":
        x, y, f = st._downsample_kde_grid(cache["xx"], cache["yy"], cache["pilot_grid"], 70)
        levels = 80
    else:
        x, y, f = cache["xx"], cache["yy"], cache["pilot_grid"]
        levels = 150
    t = time.perf_counter()
    asg, memb, info = run_pipeline(st, emb, x, y, f, cache["f_i"], levels)
    out = {
        "data_type": "spherical",
        "bandwidth": bandwidth,
        "embedding": emb,
        "grid": n,
        "strike": strike,
        "dip": dip,
        "density": np.asarray(cache["pilot_grid"]),
        "point_density": np.asarray(cache["f_i"]),
    }
    pack(out, "", asg, memb, info)
    dip_dir = (strike + 90.0) % 360.0
    uv = np.asarray(st.normalize(st.dipdir_dip_to_unit_vector(dip_dir, dip)), dtype=np.float64)
    for k in range(2, len(asg) + 1):
        hard = np.asarray(asg[k - 1], dtype=int)
        for s in SLIDERS:
            mask, _, _mode = st._grey_mask_for_fuzzy_slider(memb[k - 1], s, uv, hard_assignment=hard)
            out[f"grey_{k}_{s}"] = np.asarray(mask, dtype=bool)
    asg2, memb2, info2 = run_pipeline(eu, emb, x, y, f, cache["f_i"], levels)
    pack(out, "other_", asg2, memb2, info2)
    print(f"  {name}/{bandwidth}: grid {n}, max_k {info['max_k']}, {time.perf_counter() - t:.1f}s")
    return out


def sphere_embedding(st, strike, dip):
    import pacmap

    dip_direction = (strike + 90.0) % 360.0
    uv = np.asarray(st.normalize(st.dipdir_dip_to_unit_vector(dip_direction, dip)), dtype=np.float64)
    uv = st._unit_vecs_coherent_hemisphere_3d(uv, np.full(len(uv), -1, dtype=int), 0)
    with redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
        reducer = pacmap.PaCMAP(
            n_components=2, n_neighbors=None, MN_ratio=0.5, FP_ratio=2.0, distance="angular", random_state=42
        )
        return reducer.fit_transform(np.ascontiguousarray(uv, dtype=np.float64))


def main() -> None:
    import pandas as pd

    ap = argparse.ArgumentParser()
    ap.add_argument("--apps", required=True, help="folder containing the two application folders")
    ap.add_argument("--only", default="", help="comma-separated case names")
    args = ap.parse_args()
    apps = Path(args.apps)
    eu = load_app(apps / EUCLID_APP, "ref_multivariate")
    st = load_app(apps / SPHERE_APP, "ref_stereonet")
    OUT.mkdir(parents=True, exist_ok=True)
    only = {s for s in args.only.split(",") if s}

    cases = []
    bimodal = pd.read_csv(DATA / "bimodal.csv")[["x", "y"]].to_numpy(float)
    blobs, _ = eu._gen_blob(600, 0.1, 42, centers=3)
    moons, _ = eu._gen_crescent(600, 0.1, 42)
    spiral, _ = eu._gen_spiral(200, 3, 0.1, 42)
    for name, emb, bws in (
        ("bimodal", bimodal, ("scott", "robust", "local")),
        ("blobs", blobs, ("scott", "local")),
        ("moons", moons, ("scott", "local")),
        ("spiral", spiral, ("scott",)),
    ):
        for bw in bws:
            cases.append((f"{name}_{bw}", lambda e=emb, n=name, b=bw: euclid_case(eu, st, n, e, b)))

    joints = pd.read_csv(DATA / "joints_1000.csv")
    dip = joints["dip"].to_numpy(float)
    strike = (joints["dip direction"].to_numpy(float) - 90.0) % 360.0
    emb_j = None

    def joints_case(bw):
        nonlocal emb_j
        if emb_j is None:
            emb_j = sphere_embedding(st, strike, dip)
        return sphere_case(st, eu, "joints", strike, dip, emb_j, bw)

    for bw in ("scott", "local"):
        cases.append((f"joints_{bw}", lambda b=bw: joints_case(b)))

    for name, fn in cases:
        if only and name not in only:
            continue
        out = fn()
        np.savez_compressed(OUT / f"ref_{name}.npz", **out)
    print("written to", OUT)


if __name__ == "__main__":
    sys.exit(main())
