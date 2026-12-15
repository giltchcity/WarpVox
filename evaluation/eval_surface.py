#!/usr/bin/env python3
"""Surface accuracy of a reconstruction against a ground-truth point cloud.

F-score at 10 / 25 / 50 cm from bidirectional nearest-neighbour tests, and the Chamfer distance (mean
nearest-neighbour distance in both directions). The reconstruction is sampled with a fixed seed, moved into the
ground-truth frame by ALIGNMENT (4x4, text) and compared with the reference cloud. With --gt-traj the reference
is the part of the ground-truth cloud within --range metres of the ground-truth trajectory between --start and
--end; without it the whole ground-truth cloud is the reference.

  eval_surface.py MESH GT_CLOUD ALIGNMENT [--gt-traj GT.csv --start T0 --end T1 --range 5.0] [--csv OUT.csv]

GT.csv: one pose per line, `timestamp_ns,x,y,z,...`.
"""
import argparse
import copy
import csv

import numpy as np
import open3d as o3d
from scipy.spatial import cKDTree

THRESHOLDS = (0.10, 0.25, 0.50)


def load_gt_csv(path):
    data = []
    with open(path) as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            p = line.split(",")
            if len(p) >= 4:
                data.append([float(p[0]) / 1e9, float(p[1]), float(p[2]), float(p[3])])
    return np.asarray(data, dtype=float)


def read_mesh_or_pcd(path):
    mesh = o3d.io.read_triangle_mesh(str(path))
    if len(mesh.triangles) > 0:
        return mesh, "mesh"
    return o3d.io.read_point_cloud(str(path)), "pointcloud"


def to_sampled_pcd(geom, kind, samples, seed):
    if kind == "mesh":
        return geom.sample_points_uniformly(number_of_points=samples)
    pcd = copy.deepcopy(geom)
    n = len(pcd.points)
    if n > samples:
        np.random.seed(seed)
        pcd = pcd.select_by_index(np.random.choice(n, samples, replace=False))
    return pcd


def crop_gt_by_time_roi(gt_pcd, gt_traj, start, end, sensor_range):
    traj = load_gt_csv(gt_traj)
    traj = traj[(traj[:, 0] >= start) & (traj[:, 0] <= end), 1:4]
    dists, _ = cKDTree(traj).query(np.asarray(gt_pcd.points), workers=-1)
    return gt_pcd.select_by_index(np.where(dists < sensor_range)[0])


def evaluate(mesh, gt_cloud, alignment, gt_traj=None, start=None, end=None, sensor_range=5.0,
             samples=2_000_000, seed=8296):
    reference = o3d.io.read_point_cloud(str(gt_cloud))
    if gt_traj:
        reference = crop_gt_by_time_roi(reference, gt_traj, start, end, sensor_range)
    geometry, kind = read_mesh_or_pcd(mesh)
    np.random.seed(seed)
    o3d.utility.random.seed(seed)
    pred = to_sampled_pcd(geometry, kind, samples, seed)
    pred.transform(np.loadtxt(alignment, comments="#"))
    d_p2g = np.asarray(pred.compute_point_cloud_distance(reference))
    d_g2p = np.asarray(reference.compute_point_cloud_distance(pred))
    out = {"mesh": str(mesh), "gt_points": len(reference.points)}
    for t in THRESHOLDS:
        p = float(np.mean(d_p2g < t) * 100.0)
        r = float(np.mean(d_g2p < t) * 100.0)
        cm = int(round(t * 100))
        out[f"P{cm}"], out[f"R{cm}"] = p, r
        out[f"F{cm}"] = 2 * p * r / (p + r) if p + r > 0 else 0.0
    out["chamfer_m"] = (float(d_p2g.mean()) + float(d_g2p.mean())) / 2
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("mesh")
    ap.add_argument("gt_cloud")
    ap.add_argument("alignment")
    ap.add_argument("--gt-traj")
    ap.add_argument("--start", type=float)
    ap.add_argument("--end", type=float)
    ap.add_argument("--range", type=float, default=5.0, dest="sensor_range")
    ap.add_argument("--samples", type=int, default=2_000_000)
    ap.add_argument("--seed", type=int, default=8296)
    ap.add_argument("--csv")
    a = ap.parse_args()
    if a.gt_traj and (a.start is None or a.end is None):
        ap.error("--gt-traj needs --start and --end")
    out = evaluate(a.mesh, a.gt_cloud, a.alignment, a.gt_traj, a.start, a.end, a.sensor_range, a.samples, a.seed)
    print("F@10 {F10:.3f}  F@25 {F25:.3f}  F@50 {F50:.3f}  Chamfer {cd:.2f} cm".format(cd=out["chamfer_m"] * 100, **out))
    if a.csv:
        with open(a.csv, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(out))
            w.writeheader()
            w.writerow(out)


if __name__ == "__main__":
    main()
