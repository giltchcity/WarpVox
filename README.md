# WarpVox: Observation-Guided Deformable Voxel Maps for Efficient TSDF Correction after Loop Closure

Jixian Tang, Boyang Sun, Marc Pollefeys, Daniel Barath

IEEE Robotics and Automation Letters (RA-L), 2026.

[Paper (IEEE Xplore)](https://doi.org/10.1109/LRA.2026.3761684) | [arXiv](https://arxiv.org/abs/2612.16897) | [Video](https://github.com/user-attachments/assets/43c442e7-e55e-4e13-9d6f-f5f4b84a09af)

https://github.com/user-attachments/assets/43c442e7-e55e-4e13-9d6f-f5f4b84a09af

WarpVox corrects a fused TSDF map after a SLAM back end revises the trajectory
at a loop closure. Cached keyframe measurements are associated with the current
surface under the pre-correction poses, re-expressed with the corrected poses,
and used as targets for a proxy ARAP deformation; the result is written back
as a TSDF with the source signed distances, weights and observed free space.
Fusion then continues on the corrected map.

## Build

Inside a ROS Noetic environment (Stage 1 reads ROS bags):

```bash
scripts/build.sh            # builds into ./build
```

Dependencies: Eigen3, OpenCV, OpenMP, rosbag, Protobuf, Embree3, SuiteSparse
(optional). The parts of libigl used here, nanoflann and happly are vendored.

Continuous operation also needs Voxblox with the overlay of
`integrations/voxblox` (`apply_overlay.sh /path/to/voxblox`, then build Voxblox
as usual). If Voxblox and WarpVox live in different environments, for example
two Docker containers, say so once in `warpvox.env` in the repository root; the
variables are listed at the top of `scripts/run_continuous.sh`.

## Examples on Kimera-Multi

Download `campus_tunnels_1207_compressed/12_07_acl_jackal2.bag` from
<https://data.kimeramulti.com> (9.7 GB).

**1. With the provided trajectories.** `examples/kimera_12_07_acl_jackal2`
holds the ORB-SLAM3 keyframe trajectories before and after each of the three
loop closures of this sequence. Voxblox fuses the bag along them, WarpVox
corrects the map at every loop, and fusion continues on the corrected map:

```bash
scripts/run_continuous.sh --loops examples/kimera_12_07_acl_jackal2 \
    --bag /path/to/12_07_acl_jackal2.bag \
    --depth /acl_jackal2/forward/depth/image_rect_raw \
    --color /acl_jackal2/forward/color/image_raw/compressed \
    --sensor-frame acl_jackal2/forward_depth_optical_frame \
    --voxel 0.25 --out out/acl_jackal2
```

**2. With ORB-SLAM3 running on the bag.** Patch ORB-SLAM3 as described in
`integrations/orbslam3` and pass the command that runs it on the bag. Each loop
closure it reports is fused and corrected while it keeps running:

```bash
scripts/run_live.sh --slam "COMMAND THAT RUNS ORB-SLAM3 ON THE BAG" \
    --loop-root out/loops \
    --bag /path/to/12_07_acl_jackal2.bag \
    --depth /acl_jackal2/forward/depth/image_rect_raw \
    --color /acl_jackal2/forward/color/image_raw/compressed \
    --sensor-frame acl_jackal2/forward_depth_optical_frame \
    --voxel 0.25 --out out/acl_jackal2_live
```

**3. F-score.** With the Kimera-Multi ground-truth point cloud and the
ground-truth odometry of the robot, the corrected map of every loop is scored
(F-score at 10 / 25 / 50 cm, Chamfer distance) into `OUT/fscore.csv`:

```bash
scripts/run_eval.sh --out out/acl_jackal2 --loops examples/kimera_12_07_acl_jackal2 \
    --gt-cloud /path/to/gt_cloud.pcd --gt-traj /path/to/acl_jackal2_gt_odom.csv
```

Each map is first moved into the ground-truth frame. For the provided
trajectories this transform is shipped (`alignment_to_gt.txt`). Without
`--loops`, as for a live run, it is fitted from the corrected trajectory and the
ground-truth odometry (`evaluation/align_to_gt.py`).

## Input and Output

The input is one folder per loop closure with the keyframe trajectory before
and after the correction, in TUM format (`t x y z qx qy qz qw`, camera-to-world,
`t` in seconds):

```text
loop_<k>_<time>/pre/standard_trajectory_no_loop.txt
loop_<k>_<time>/post/standard_trajectory_with_loop.txt
```

A run writes to `OUT`:

```text
Work_Data/<name>/loop_<k>_<time>/pre/map.tsdf, mesh.ply     map before the correction
Work_Data/<name>/loop_<k>_<time>/Output/Warped_Results/     corrected TSDF and its mesh
final/                                                      final map
timing.tsv                                                  seconds per step
```

A single correction on an existing map (`pre/map.tsdf`, `pre/mesh.ply` and the
two trajectories), RGB-D or LiDAR:

```bash
scripts/run_warpvox.sh rgbd    DATASET BAG DEPTH_TOPIC [--kf-cache PATH]
scripts/run_warpvox.sh lidar   DATASET BAG [POINT_TOPIC]
scripts/run_warpvox.sh backend LOOP_DIR VOXEL_SIZE_M
```

The only runtime setting is the voxel size. RGB-D intrinsics are read from the
depth topic's `camera_info` (`--intrinsics FX FY CX CY WIDTH HEIGHT` sets them
directly). All options: `scripts/run_continuous.sh --help`.

## Evaluation

```bash
# F-score at 10 / 25 / 50 cm and Chamfer distance against a ground-truth cloud (Open3D, NumPy, SciPy)
python3 evaluation/eval_surface.py MESH GT_CLOUD ALIGNMENT \
    [--gt-traj GT.csv --start T0 --end T1 --range 5.0] [--csv OUT.csv]

# Transform from the map frame to the ground-truth frame (RANSAC similarity fit of the trajectory to GT.csv)
python3 evaluation/align_to_gt.py TRAJECTORY GT.csv ALIGNMENT

# Volumetric agreement of two TSDFs on the same grid, voxels matched within one voxel spacing
cmake -S evaluation -B build/evaluation && cmake --build build/evaluation
build/evaluation/tsdf_volume_eval REFERENCE.tsdf CANDIDATE.tsdf [OUT.csv]
```

`ALIGNMENT` is the 4x4 transform from the map frame to the ground-truth frame
(`alignment_to_gt.txt` in the example loops). `GT.csv` holds one pose per line,
`timestamp_ns,x,y,z,...`.

## Code

```text
src/                   Stages 1-4: association, corrected targets, proxy ARAP, TSDF
scripts/               build, single correction, continuous and live operation, evaluation
integrations/voxblox   Voxblox overlay (keyframe cache, map services)
integrations/orbslam3  ORB-SLAM3 patch (trajectory before and after every loop closure)
evaluation/            surface and volumetric metrics
examples/              loop trajectories of a Kimera-Multi sequence
docs/METHOD_MAP.md     Method section to code
```

## Citation

```bibtex
@article{tang2026warpvox,
  author  = {Tang, Jixian and Sun, Boyang and Pollefeys, Marc and Barath, Daniel},
  title   = {{WarpVox}: Observation-Guided Deformable Voxel Maps for Efficient {TSDF} Correction after Loop Closure},
  journal = {IEEE Robotics and Automation Letters},
  year    = {2026},
  doi     = {10.1109/LRA.2026.3761684}
}
```

## License

MIT (`LICENSE`). Vendored third-party code keeps its own license: libigl
(MPL-2.0), nanoflann (BSD), happly (MIT). The files in
`integrations/voxblox/overlay` are modified Voxblox sources under the Voxblox
BSD 3-Clause license.
