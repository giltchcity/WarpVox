#!/usr/bin/env bash
# F-score and Chamfer distance of the corrected map of every loop event of a run
# (scripts/run_continuous.sh or scripts/run_live.sh), against a ground-truth point cloud.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

usage() {
  cat <<'USAGE'
Usage:
  run_eval.sh --out DIR --gt-cloud CLOUD --gt-traj GT.csv [--loops DIR] [--range M]

--out is the output folder of the run. Each corrected map is moved into the ground-truth frame and compared with
the part of CLOUD within M metres (default 5) of the ground-truth trajectory GT.csv over the time span of its
trajectory. The transform of a loop event is DIR/loop_<k>_<time>/alignment_to_gt.txt when --loops provides it;
otherwise it is fitted from the corrected trajectory and GT.csv (evaluation/align_to_gt.py) and written next to
the loop's results. The table is written to OUT/fscore.csv.
USAGE
}

RANGE=5.0; LOOPS=""
while [[ $# -gt 0 ]]; do
  case $1 in
    --loops) LOOPS=$2; shift 2;; --out) OUT=$2; shift 2;; --gt-cloud) GT=$2; shift 2;;
    --gt-traj) GT_TRAJ=$2; shift 2;; --range) RANGE=$2; shift 2;;
    -h|--help) usage; exit 0;;
    *) usage; exit 2;;
  esac
done
for v in OUT GT GT_TRAJ; do
  [[ -n "${!v:-}" ]] || { usage; exit 2; }
done

mapfile -t L < <(find "$OUT/Work_Data" -mindepth 2 -maxdepth 2 -type d -name 'loop_*' | sort -V)
[[ ${#L[@]} -ge 1 ]] || { echo "No loop_* folders in $OUT/Work_Data" >&2; exit 2; }
TABLE="$OUT/fscore.csv"; ROW="$(mktemp)"; trap 'rm -f "$ROW"' EXIT
echo "loop,F10,F25,F50,chamfer_cm" > "$TABLE"
for l in "${L[@]}"; do
  n="$(basename "$l")"; mesh="$l/Output/Warped_Results/warped_tsdf_mesh.ply"; align="$LOOPS/$n/alignment_to_gt.txt"
  [[ -s "$mesh" ]] || { echo "[$n] missing $mesh" >&2; exit 1; }
  if [[ -z "$LOOPS" || ! -s "$align" ]]; then
    align="$l/alignment_to_gt.txt"
    python3 "$ROOT/evaluation/align_to_gt.py" "$l/post/standard_trajectory_with_loop.txt" "$GT_TRAJ" "$align" > /dev/null
  fi
  read -r t0 t1 < <(awk '!/^#/ && NF>=2 {if (!s || $1<a) a=$1; if (!s || $1>b) b=$1; s=1} END {printf "%.6f %.6f\n", a, b}' \
    "$l/post/standard_trajectory_with_loop.txt")
  python3 "$ROOT/evaluation/eval_surface.py" "$mesh" "$GT" "$align" \
    --gt-traj "$GT_TRAJ" --start "$t0" --end "$t1" --range "$RANGE" --csv "$ROW" > /dev/null
  python3 - "$ROW" "$n" >> "$TABLE" <<'PY'
import csv, sys
r = next(csv.DictReader(open(sys.argv[1])))
print("%s,%.3f,%.3f,%.3f,%.2f" % (sys.argv[2], float(r["F10"]), float(r["F25"]), float(r["F50"]), float(r["chamfer_m"]) * 100))
PY
  tail -n 1 "$TABLE"
done
echo "Table: $TABLE"
