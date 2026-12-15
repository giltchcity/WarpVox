#!/usr/bin/env bash
# Live operation.
#
# A SLAM system runs on the sequence and writes one folder per loop closure (integrations/orbslam3). Every loop event
# is taken as soon as it is reported: Voxblox fuses the frames since the previous event, WarpVox corrects the TSDF,
# Voxblox loads the corrected TSDF and fusion continues with the next event (scripts/run_continuous.sh --follow).
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

usage() {
  cat <<'USAGE'
Usage:
  run_live.sh --slam "COMMAND" --loop-root DIR --bag BAG --depth TOPIC --color TOPIC --sensor-frame FRAME
              --voxel S --out DIR [options of run_continuous.sh]

COMMAND starts the SLAM system on the sequence and returns when the sequence has ended. It is run with
WARPVOX_LOOP_DIR=DIR, where the patched ORB-SLAM3 creates a new folder and writes the loop_<k>_<time> folders.
USAGE
}

SLAM=""; LOOP_ROOT=""; ARGS=()
while [[ $# -gt 0 ]]; do
  case $1 in
    --slam) SLAM=$2; shift 2;; --loop-root) LOOP_ROOT=$2; shift 2;;
    -h|--help) usage; exit 0;;
    --) ARGS+=("$@"); break;;
    *) ARGS+=("$1"); shift;;
  esac
done
[[ -n "$SLAM" && -n "$LOOP_ROOT" ]] || { usage; exit 2; }

mkdir -p "$LOOP_ROOT"; LOOP_ROOT="$(readlink -f "$LOOP_ROOT")"
MARK="$(mktemp)"
WARPVOX_LOOP_DIR="$LOOP_ROOT" setsid bash -c "$SLAM" &
SLAM_PID=$!
trap 'kill -- -"$SLAM_PID" 2>/dev/null || true; rm -f "$MARK"' EXIT

# The loop folders appear in the folder that the SLAM system creates in DIR at start, or in DIR itself.
LOOPS="$LOOP_ROOT"
for _ in $(seq 60); do
  new="$(find "$LOOP_ROOT" -mindepth 1 -maxdepth 1 -type d ! -name 'loop_*' -newer "$MARK" | sort | tail -n 1)"
  [[ -n "$new" ]] && { LOOPS="$new"; break; }
  sleep 1
done
echo "SLAM process $SLAM_PID; loop events in $LOOPS"

"$ROOT/scripts/run_continuous.sh" --loops "$LOOPS" --follow "$SLAM_PID" "${ARGS[@]}"
