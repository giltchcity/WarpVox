#!/usr/bin/env python3
"""Transform from the map frame of a SLAM trajectory to the ground-truth frame.

The positions of the trajectory are matched in time with the ground-truth trajectory (within 0.05 s). RANSAC over
three-pose samples fits a similarity transform (Umeyama, scale within 15 % of 1) and keeps the one with the lowest
RMSE over all matched poses. The 4x4 transform is written as text and is the ALIGNMENT of eval_surface.py.

  align_to_gt.py TRAJECTORY GT.csv OUT.txt [--seed 0]

TRAJECTORY: TUM format, `t x y z qx qy qz qw`, t in seconds. GT.csv: one pose per line, `timestamp_ns,x,y,z,...`.
"""
import argparse

import numpy as np

MAX_DT = 0.05
ITERATIONS = 100000
INLIER_THRESHOLD = 0.3
MAX_SCALE_CHANGE = 0.15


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


def load_tum(path):
    data = []
    with open(path) as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            p = line.split()
            if len(p) >= 4:
                data.append([float(p[0]), float(p[1]), float(p[2]), float(p[3])])
    return np.asarray(data, dtype=float)


def umeyama(src, dst):
    """Similarity transform with dst ~ s * R * src + t, as a 4x4 matrix, and its scale."""
    n = src.shape[0]
    mu_s, mu_d = src.mean(0), dst.mean(0)
    sc, dc = src - mu_s, dst - mu_d
    var_s = np.sum(sc ** 2) / n
    U, S, Vt = np.linalg.svd(dc.T @ sc / n)
    D = np.diag([1, 1, np.sign(np.linalg.det(U) * np.linalg.det(Vt))])
    R = U @ D @ Vt
    s = np.trace(np.diag(S) @ D) / var_s
    T = np.eye(4)
    T[:3, :3] = s * R
    T[:3, 3] = mu_d - s * R @ mu_s
    return T, s


def align(trajectory, gt_csv, seed=0):
    slam, gt = load_tum(trajectory), load_gt_csv(gt_csv)
    idx = np.clip(np.searchsorted(gt[:, 0], slam[:, 0]), 1, len(gt) - 1)
    idx -= (slam[:, 0] - gt[idx - 1, 0]) < (gt[idx, 0] - slam[:, 0])
    keep = np.abs(gt[idx, 0] - slam[:, 0]) <= MAX_DT
    ms, mg = slam[keep, 1:4], gt[idx[keep], 1:4]
    n = len(ms)
    if n < 3:
        raise SystemExit("Fewer than three trajectory poses have a ground-truth pose within %.2f s" % MAX_DT)

    rng = np.random.RandomState(seed)
    best_rmse, best_T, best_s, inliers = np.inf, np.eye(4), 1.0, 0
    for _ in range(ITERATIONS):
        sample = rng.choice(n, 3, replace=False)
        T, s = umeyama(ms[sample], mg[sample])
        if not np.isfinite(s) or abs(s - 1.0) > MAX_SCALE_CHANGE:
            continue
        err = np.linalg.norm(ms @ T[:3, :3].T + T[:3, 3] - mg, axis=1)
        rmse = float(np.sqrt(np.mean(err ** 2)))
        if rmse < best_rmse:
            best_rmse, best_T, best_s, inliers = rmse, T, s, int((err < INLIER_THRESHOLD).sum())
    header = "RANSAC  inliers=%d/%d  th=%g  scale=%.6f  ATE-all-RMSE=%.4f" % (
        inliers, n, INLIER_THRESHOLD, best_s, best_rmse)
    return best_T, header


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("trajectory")
    ap.add_argument("gt_traj")
    ap.add_argument("out")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    T, header = align(a.trajectory, a.gt_traj, a.seed)
    np.savetxt(a.out, T, fmt="%.10f", header=header)
    print(header)


if __name__ == "__main__":
    main()
