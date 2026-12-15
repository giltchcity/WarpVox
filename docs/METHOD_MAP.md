# Method To Code Map

| Method operation | Implementation |
| --- | --- |
| Conservative camera-centre candidate query and exact RGB-D projection tests | `src/Ray_Casting/main.cpp` |
| Depth-only reader for the persistent keyframe cache format | `src/common/persistent_kf_depth_cache.h` |
| Spherical projection and radial-range LiDAR association | `src/LiDAR_Ray_Casting/main.cpp` |
| Corrected observation target and robust inlier aggregation | `src/Corrected_Target/main.cpp`, `src/LiDAR_Corrected_Target/main.cpp` |
| Component-aware QEM proxy and hard-control ARAP | `src/ARAP_Deformation/main.cpp` |
| Robust local rigid completion for sparse proxy controls | `src/ARAP_Deformation/main.cpp` |
| Topology-local displacement transfer and harmonic repair | `src/ARAP_Deformation/main.cpp` |
| Warped-surface zero set with source TSDF sign/weight/support | `src/Mesh_to_TSDF/main.cpp` |
| Open-boundary clipping, crossing guard, and connected support | `src/Mesh_to_TSDF/main.cpp` |
| Transport of the observed source TSDF along the deformation, fusing voxels that land together; maximum-weight carried set that keeps the zero level set (minimum cut) | `src/Mesh_to_TSDF/main.cpp` |

## Fixed Method Constants

- RGB-D records per source vertex: at most 15, selected by association weight.
- Stage 2 robust threshold:
  `max(0.02 m, 2.5 * median observation residual)`.
- Stage 3 proxy target: 60K QEM representatives.
- Stage 3 local prediction: 20 neighbours, one robust pass, normalized MAD
  floor `0.05 m`, rejection multiplier `1.5`.
- ARAP: 20 local-global iterations with exact accepted controls.
- Harmonic validity repair: 3 passes, at most 80 Jacobi iterations per pass.
- Distortion limits: edge ratio 3, area ratio 6, aspect ratio 20, and
  long-edge threshold 0.5 m.
- Stage 4 truncation: `4s`; fallback support weight: 1; transferred weight
  cap: 10000.
- Source transport: every observed source voxel, in cells one truncation
  distance wide that follow the rigid motion of their nearest source surface
  point; voxels landing in one output voxel are fused (weighted mean distance,
  summed weight); no length threshold.

Sensor-specific association scales remain in the two Stage 1 adapters. The
shared Stage 2-4 implementation is the same for RGB-D and LiDAR.

There are no runtime algorithm switches. RGB-D Stage 1 takes the depth-camera
intrinsics from the bag CameraInfo (or `--intrinsics`) and optionally reads
keyframe depth from an already populated cache; bag and cache feed the same
association operator.
