#!/usr/bin/env bash
# Continuous RGB-D operation.
#
# The SLAM trajectory drives Voxblox, which fuses depth and colour from the raw bag and records the keyframe RGB-D
# cache. At every loop event WarpVox corrects the fused TSDF (Stages 1-4); Voxblox loads the corrected TSDF and
# fusion continues with the next frames. After the last loop, fusion continues to the end of the sequence with the
# final trajectory.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
[[ -f "$ROOT/warpvox.env" ]] && source "$ROOT/warpvox.env"   # machine settings (the WARPVOX_* variables below)
BUILD_ROOT="${WARPVOX_BUILD:-$ROOT/build}"
LAUNCH="${WARPVOX_VOXBLOX_LAUNCH:-$ROOT/integrations/voxblox/overlay/voxblox_ros/launch/warpvox_continuous.launch}"
VOXBLOX_EXEC="${WARPVOX_VOXBLOX_EXEC:-bash -lc}"   # runs a command where the Voxblox overlay is built
STAGE_EXEC="${WARPVOX_STAGE_EXEC:-bash -lc}"       # runs a command where the WarpVox build is available
VOXBLOX_SETUP="${WARPVOX_VOXBLOX_SETUP:-true}"     # shell setup before Voxblox commands (e.g. sourcing ROS)
STAGE_SETUP="${WARPVOX_STAGE_SETUP:-true}"
PATH_MAP="${WARPVOX_PATH_MAP:-}"                   # HOST_PREFIX=EXEC_PREFIX when the executors see another root
OWNER="${WARPVOX_OWNER:-}"                         # uid:gid for files written by the executors

usage() {
  cat <<'EOF'
Usage:
  run_continuous.sh --loops DIR --bag BAG --depth TOPIC --color TOPIC --sensor-frame FRAME --voxel S --out DIR
                    [--final-traj FILE] [--max-ray M] [--threads N] [--follow PID] [-- STAGE1_OPTIONS...]

DIR holds one folder per loop event, loop_<k>_<time>/pre/standard_trajectory_no_loop.txt and
loop_<k>_<time>/post/standard_trajectory_with_loop.txt (TUM format). The camera_info topics are the siblings of
the depth and colour topics. Options after -- are passed to Stage 1 (e.g. --intrinsics FX FY CX CY W H).
With --follow PID the loop folders are taken as they appear in DIR while process PID (the SLAM system) runs.
EOF
}

THREADS=4; MAX_RAY=0; FINAL=""; FOLLOW=""; STAGE1_OPTS=()
while [[ $# -gt 0 ]]; do
  case $1 in
    --loops) LOOPS=$2; shift 2;; --bag) BAG=$2; shift 2;; --depth) DEPTH=$2; shift 2;;
    --color) COLOR=$2; shift 2;; --sensor-frame) FRAME=$2; shift 2;; --voxel) VOXEL=$2; shift 2;;
    --out) OUT=$2; shift 2;; --final-traj) FINAL=$2; shift 2;;
    --max-ray) MAX_RAY=$2; shift 2;; --threads) THREADS=$2; shift 2;; --follow) FOLLOW=$2; shift 2;;
    --) shift; STAGE1_OPTS=("$@"); break;;
    -h|--help) usage; exit 0;;
    *) usage; exit 2;;
  esac
done
for v in LOOPS BAG DEPTH COLOR FRAME VOXEL OUT; do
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
max_t() { awk '!/^#/ && NF>=2 {if (!s || $1>m) m=$1; s=1} END {if (s) printf "%.9f", m}' "$1"; }
after() { awk -v t="$2" '!/^#/ && NF>=2 && $1>t' "$1"; }
seconds() { cut -d" " -f1 /proc/uptime; }   # monotonic

DEPTH_INFO="${DEPTH%/*}/camera_info"; COLOR_INFO="${COLOR%/*}/camera_info"
[[ $COLOR == */compressed ]] && COLOR_INFO="${COLOR%/*/*}/camera_info"
BAGX="$(map "$BAG")"
mkdir -p "$OUT/cache" "$OUT/live" "$OUT/final"
OUT="$(readlink -f "$OUT")"; CACHE="$(map "$OUT/cache/kf_rgbd.cache")"; LIVE="$OUT/live/active_mesh.ply"
exec > >(tee -a "$OUT/run.log") 2>&1
printf 'step\tseconds\n' > "$OUT/timing.tsv"
timed() { local t0; t0=$(seconds); "${@:2}"; awk -v a="$t0" -v b="$(seconds)" -v s="$1" 'BEGIN{printf "%s\t%.3f\n", s, b-a}' >> "$OUT/timing.tsv"; }

# One working folder per loop event, copied from DIR when both of its trajectories are written.
WD="$OUT/Work_Data/$(basename "$LOOPS")"; L=()
loops() { find "$LOOPS" -maxdepth 1 -type d -name 'loop_*' | sort -V; }
alive() { [[ -n "$FOLLOW" && "$(ps -o stat= -p "$FOLLOW" 2>/dev/null)" == [^Z]* ]]; }
take() {  # next loop event of DIR -> L; fails while it is not there or still being written
  local s a b n l; s="$(loops | sed -n "$(( ${#L[@]} + 1 ))p")"; [[ -n "$s" ]] || return 1
  a="$s/pre/standard_trajectory_no_loop.txt"; b="$s/post/standard_trajectory_with_loop.txt"
  [[ -s "$a" && -s "$b" ]] || return 1
  if [[ -n "$FOLLOW" ]]; then n=$(stat -c %s "$b"); sleep 1; [[ "$(stat -c %s "$b")" == "$n" ]] || return 1; fi
  l="$WD/$(basename "$s")"; mkdir -p "$l/pre" "$l/post"; L+=("$l"); cp -f "$a" "$l/pre/"; cp -f "$b" "$l/post/"
}
[[ -n "$FOLLOW" || -n "$(loops)" ]] || { echo "No loop_* folders in $LOOPS" >&2; exit 2; }
echo "loop events: $([[ -n "$FOLLOW" ]] && echo "as reported by process $FOLLOW" || loops | wc -l); voxel ${VOXEL} m; final trajectory: ${FINAL:-none}"

# Voxblox server.
stop() { vox "rosnode kill /voxblox_node >/dev/null 2>&1; pkill -f '[r]oslaunch .*$(basename "$LAUNCH")' >/dev/null 2>&1; printf 'y\n' | rosnode cleanup >/dev/null 2>&1" >/dev/null 2>&1 || true
         [[ -z "${SERVER:-}" ]] || kill "$SERVER" 2>/dev/null || true; rm -f "$OUT/cache/kf_rgbd.cache"; }
stop; SERVER=""
vox "exec roslaunch $(map "$LAUNCH") voxel_size:=$VOXEL sensor_frame:=$FRAME output_mesh_filename:=$(map "$LIVE") max_ray_length_m:=$MAX_RAY" \
  > "$OUT/live/voxblox.log" 2>&1 &
SERVER=$!; trap stop EXIT
for _ in $(seq 180); do vox "rosservice list 2>/dev/null" | grep -q /voxblox_node/build_on_map_depth_video && break; sleep 1; done

fuse() {  # $1 keyframe trajectory, $2 output TSDF, $3 output mesh; Voxblox interpolates the pose of every frame
  call build_on_map_depth_video "\"file_path: '$(map "$1")|$BAGX|$DEPTH|$DEPTH_INFO|$COLOR|$COLOR_INFO||$CACHE|$(map "$1")'\""
  call save_map "\"file_path: '$(map "$2")'\""
  call generate_mesh "'{}'"; mv -f "$LIVE" "$3"
}

correct() {  # WarpVox Stages 1-4 on loop folder $1, then Voxblox continues from the corrected TSDF
  local l=$1 lx n; lx="$(map "$1")"; n="$(basename "$1")"
  timed "$n stage1" stage "$(map "$BUILD_ROOT")/Ray_Casting/warpvox_stage1_rgbd $lx $BAGX $DEPTH --kf-cache $CACHE ${STAGE1_OPTS[*]:-}" "$l"
  timed "$n stage2" stage "$(map "$BUILD_ROOT")/Corrected_Target/warpvox_stage2_rgbd $lx" "$l"
  timed "$n stage3" stage "$(map "$BUILD_ROOT")/ARAP_Deformation/warpvox_final_arap $lx" "$l"
  timed "$n stage4" stage "$(map "$BUILD_ROOT")/Mesh_to_TSDF/warpvox_final_tsdf $lx $VOXEL" "$l"
  [[ -s "$l/Output/Warped_Results/warped_map.tsdf" ]] || { echo "No corrected TSDF in $l" >&2; exit 1; }
  call clear_map "'{}'"
  call load_map "\"file_path: '$lx/Output/Warped_Results/warped_map.tsdf'\""
  echo "[$n] corrected; fusion continues on the corrected TSDF"
}

call clear_map "'{}'"
while :; do
  alive && running=1 || running=0
  if ! take; then [[ $running -eq 1 ]] || break; sleep 2; continue; fi
  k=$(( ${#L[@]} - 1 )); l=${L[$k]}
  if [[ $k -eq 0 ]]; then
    seg="$l/pre/standard_trajectory_no_loop.txt"
  else
    seg="$l/pre/segment_since_previous_loop.txt"
    after "$l/pre/standard_trajectory_no_loop.txt" "$(max_t "${L[$((k-1))]}/post/standard_trajectory_with_loop.txt")" > "$seg"
  fi
  echo "[$(basename "$l")] fusing $(grep -c . "$seg") keyframes"
  timed "$(basename "$l") fusion" fuse "$seg" "$l/pre/map.tsdf" "$l/pre/mesh.ply"
  correct "$l"
done
[[ ${#L[@]} -ge 1 || -n "$FINAL" ]] || { echo "No loop event was reported" >&2; exit 1; }

if [[ -n "$FINAL" ]]; then
  if [[ ${#L[@]} -ge 1 ]]; then
    after "$FINAL" "$(max_t "${L[-1]}/post/standard_trajectory_with_loop.txt")" > "$OUT/final/segment_after_last_loop.txt"
  else
    cp -f "$FINAL" "$OUT/final/segment_after_last_loop.txt"
  fi
  echo "[final] fusing $(grep -c . "$OUT/final/segment_after_last_loop.txt") keyframes after the last loop"
  timed "final fusion" fuse "$OUT/final/segment_after_last_loop.txt" "$OUT/final/map.tsdf" "$OUT/final/mesh.ply"
else
  call save_map "\"file_path: '$(map "$OUT/final/map.tsdf")'\""
  call generate_mesh "'{}'"; mv -f "$LIVE" "$OUT/final/mesh.ply"
fi
[[ -z "$OWNER" ]] || vox "chown -R $OWNER $(map "$OUT")"
echo "Final map: $OUT/final/map.tsdf, mesh: $OUT/final/mesh.ply"
