#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
BUILD_ROOT="${WARPVOX_BUILD:-$ROOT/build}"

usage() {
  cat <<'EOF'
Usage:
  run_warpvox.sh rgbd <dataset-root> <bag> <depth-topic> [stage-1 options]
  run_warpvox.sh lidar <dataset-root> <bag> [point-topic]
  run_warpvox.sh backend <loop-dir> <voxel-size-m>

rgbd and lidar run Stages 1-2 for every loop in a dataset root; backend runs
the shared Stages 3-4 for one loop. RGB-D Stage 1 options:
  --kf-cache PATH                          read keyframe depth from a cache
  --camera-info-topic TOPIC                default: <depth-topic dir>/camera_info
  --intrinsics FX FY CX CY WIDTH HEIGHT    instead of the bag CameraInfo
EOF
}

require_executable() {
  [[ -x "$1" ]] || {
    printf 'Missing executable: %s\nRun %s/scripts/build.sh first.\n' "$1" "$ROOT" >&2
    exit 2
  }
}

mode="${1:-}"
[[ -n "$mode" ]] || { usage; exit 2; }
shift

case "$mode" in
  rgbd)
    [[ $# -ge 3 ]] || { usage; exit 2; }
    ray="$BUILD_ROOT/Ray_Casting/warpvox_stage1_rgbd"
    target="$BUILD_ROOT/Corrected_Target/warpvox_stage2_rgbd"
    require_executable "$ray"
    require_executable "$target"
    "$ray" "$@"
    "$target" "$1"
    ;;
  lidar)
    [[ $# -eq 2 || $# -eq 3 ]] || { usage; exit 2; }
    ray="$BUILD_ROOT/LiDAR_Ray_Casting/warpvox_stage1_lidar"
    target="$BUILD_ROOT/LiDAR_Corrected_Target/warpvox_stage2_lidar"
    require_executable "$ray"
    require_executable "$target"
    "$ray" "$1" "$2" "${3:-velodyne_points}"
    "$target" "$1"
    ;;
  backend)
    [[ $# -eq 2 ]] || { usage; exit 2; }
    arap="$BUILD_ROOT/ARAP_Deformation/warpvox_final_arap"
    tsdf="$BUILD_ROOT/Mesh_to_TSDF/warpvox_final_tsdf"
    require_executable "$arap"
    require_executable "$tsdf"
    [[ -s "$1/pre/mesh.ply" &&
       -s "$1/pre/map.tsdf" &&
       -s "$1/Output/optimized_points_final.txt" ]] || {
      printf 'Incomplete loop input: %s\n' "$1" >&2
      exit 2
    }
    "$arap" "$1"
    "$tsdf" "$1" "$2"
    ;;
  *)
    usage
    exit 2
    ;;
esac
