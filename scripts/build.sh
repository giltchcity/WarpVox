#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
BUILD_ROOT="${1:-$ROOT/build}"
JOBS="${JOBS:-2}"

stages=(
  Ray_Casting
  Corrected_Target
  LiDAR_Ray_Casting
  LiDAR_Corrected_Target
  ARAP_Deformation
  Mesh_to_TSDF
)

for stage in "${stages[@]}"; do
  # Extra CMake arguments, e.g. EMBREE_INCLUDE_DIR / EMBREE_LIBRARY: WARPVOX_CMAKE_ARGS="-D..."
  cmake -S "$ROOT/src/$stage" -B "$BUILD_ROOT/$stage" ${WARPVOX_CMAKE_ARGS:-}
  cmake --build "$BUILD_ROOT/$stage" -j"$JOBS"
done

printf 'WarpVox built in %s\n' "$BUILD_ROOT"
