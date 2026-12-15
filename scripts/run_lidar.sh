#!/usr/bin/env bash
# LiDAR correction.
#
# For every loop event, Voxblox fuses the scans of the bag along the pre-correction trajectory, and WarpVox
# corrects the fused TSDF with the corrected trajectory (Stages 1-4, LiDAR association).
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
[[ -f "$ROOT/warpvox.env" ]] && source "$ROOT/warpvox.env"   # machine settings (see scripts/run_continuous.sh)
BUILD_ROOT="${WARPVOX_BUILD:-$ROOT/build}"
LAUNCH="$ROOT/integrations/voxblox/overlay/voxblox_ros/launch/warpvox_lidar.launch"
VOXBLOX_EXEC="${WARPVOX_VOXBLOX_EXEC:-bash -lc}"; STAGE_EXEC="${WARPVOX_STAGE_EXEC:-bash -lc}"
VOXBLOX_SETUP="${WARPVOX_VOXBLOX_SETUP:-true}"; STAGE_SETUP="${WARPVOX_STAGE_SETUP:-true}"
PATH_MAP="${WARPVOX_PATH_MAP:-}"; OWNER="${WARPVOX_OWNER:-}"

usage() {
  cat <<'USAGE'
Usage:
  run_lidar.sh --loops DIR --bag BAG --voxel S --out DIR [--topic velodyne_points] [--max-ray 25] [--threads N]

DIR holds one folder per loop event, loop_<k>_<time>/pre/velo_trajectory_no_loop.txt and
loop_<k>_<time>/post/velo_trajectory_with_loop.txt: the pose of the LiDAR at every scan before and after the
correction, in TUM format (sensor-to-world, t in seconds). A scan is fused when a trajectory pose lies within
0.1 s of it.
USAGE
}

TOPIC=velodyne_points; MAX_RAY=25; THREADS=4
while [[ $# -gt 0 ]]; do
  case $1 in
    --loops) LOOPS=$2; shift 2;; --bag) BAG=$2; shift 2;; --voxel) VOXEL=$2; shift 2;; --out) OUT=$2; shift 2;;
    --topic) TOPIC=$2; shift 2;; --max-ray) MAX_RAY=$2; shift 2;; --threads) THREADS=$2; shift 2;;
    -h|--help) usage; exit 0;;
    *) usage; exit 2;;
  esac
done
for v in LOOPS BAG VOXEL OUT; do
  [[ -n "${!v:-}" ]] || { usage; exit 2; }
done

map() {  # host path -> path seen by the executors
  local p; p="$(readlink -m "$1")"
  if [[ -n "$PATH_MAP" && "$p" == "${PATH_MAP%%=*}"* ]]; then p="${PATH_MAP#*=}${p#"${PATH_MAP%%=*}"}"; fi
  printf '%s' "$p"
}
vox() { $VOXBLOX_EXEC "$VOXBLOX_SETUP; $1"; }
stage() { $STAGE_EXEC "$STAGE_SETUP; export OMP_NUM_THREADS=$THREADS; $1${OWNER:+; chown -R $OWNER $(map "$2")}"; }
call() { vox "rosservice call /voxblox_node/$1 $2" >/dev/null; }
seconds() { cut -d" " -f1 /proc/uptime; }   # monotonic

mkdir -p "$OUT/live"; OUT="$(readlink -f "$OUT")"; LIVE="$OUT/live/active_mesh.ply"; BAGX="$(map "$BAG")"
exec > >(tee -a "$OUT/run.log") 2>&1
printf 'step\tseconds\n' > "$OUT/timing.tsv"
timed() { local t0; t0=$(seconds); "${@:2}"; awk -v a="$t0" -v b="$(seconds)" -v s="$1" 'BEGIN{printf "%s\t%.3f\n", s, b-a}' >> "$OUT/timing.tsv"; }

WD="$OUT/Work_Data/$(basename "$LOOPS")"; L=()
while read -r s; do
  a="$s/pre/velo_trajectory_no_loop.txt"; b="$s/post/velo_trajectory_with_loop.txt"
  [[ -s "$a" && -s "$b" ]] || { echo "Missing $a or $b" >&2; exit 2; }
  l="$WD/$(basename "$s")"; mkdir -p "$l/pre" "$l/post"; cp -f "$a" "$l/pre/"; cp -f "$b" "$l/post/"; L+=("$l")
done < <(find "$LOOPS" -maxdepth 1 -type d -name 'loop_*' | sort -V)
[[ ${#L[@]} -ge 1 ]] || { echo "No loop_* folders in $LOOPS" >&2; exit 2; }
echo "loop events: ${#L[@]}; voxel ${VOXEL} m"

# Voxblox server.
stop() { vox "rosnode kill /voxblox_node >/dev/null 2>&1; pkill -f '[r]oslaunch .*$(basename "$LAUNCH")' >/dev/null 2>&1; printf 'y\n' | rosnode cleanup >/dev/null 2>&1" >/dev/null 2>&1 || true
         [[ -z "${SERVER:-}" ]] || kill "$SERVER" 2>/dev/null || true; }
stop; SERVER=""
vox "exec roslaunch $(map "$LAUNCH") voxel_size:=$VOXEL max_ray_length_m:=$MAX_RAY output_mesh_filename:=$(map "$LIVE")" \
  > "$OUT/live/voxblox.log" 2>&1 &
SERVER=$!; trap stop EXIT
for _ in $(seq 180); do vox "rosservice list 2>/dev/null" | grep -q /voxblox_node/build_from_trajectory && break; sleep 1; done

fuse() {  # $1 loop folder: fuses the bag along its pre-correction trajectory into pre/map.tsdf and pre/mesh.ply
  call clear_map "'{}'"
  call build_from_trajectory "\"file_path: '$(map "$1/pre/velo_trajectory_no_loop.txt")|$BAGX|$TOPIC'\""
  call save_map "\"file_path: '$(map "$1/pre/map.tsdf")'\""
  call generate_mesh "'{}'"; mv -f "$LIVE" "$1/pre/mesh.ply"
}

for l in "${L[@]}"; do
  echo "[$(basename "$l")] fusing $(grep -c . "$l/pre/velo_trajectory_no_loop.txt") scans"
  timed "$(basename "$l") fusion" fuse "$l"
done
stop; SERVER=""; trap - EXIT

B="$(map "$BUILD_ROOT")"; W="$(map "$WD")"
timed "stage1" stage "$B/LiDAR_Ray_Casting/warpvox_stage1_lidar $W $BAGX $TOPIC" "$WD"
timed "stage2" stage "$B/LiDAR_Corrected_Target/warpvox_stage2_lidar $W" "$WD"
for l in "${L[@]}"; do
  n="$(basename "$l")"; lx="$(map "$l")"
  timed "$n stage3" stage "$B/ARAP_Deformation/warpvox_final_arap $lx" "$l"
  timed "$n stage4" stage "$B/Mesh_to_TSDF/warpvox_final_tsdf $lx $VOXEL" "$l"
  [[ -s "$l/Output/Warped_Results/warped_map.tsdf" ]] || { echo "No corrected TSDF in $l" >&2; exit 1; }
  echo "[$n] corrected: $l/Output/Warped_Results/warped_map.tsdf"
done
[[ -z "$OWNER" ]] || vox "chown -R $OWNER $(map "$OUT")"
