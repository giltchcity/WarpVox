#!/usr/bin/env bash
set -euo pipefail

readonly EXPECTED_COMMIT="69bd4f8fc81b7a8029a6be8bbabe64ebda1126cf"
readonly SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
readonly OVERLAY_DIR="${SCRIPT_DIR}/overlay"

if [[ $# -ne 1 ]]; then
  echo "Usage: $0 /path/to/voxblox" >&2
  exit 2
fi

target="$(realpath "$1")"
if [[ ! -d "${target}/.git" && ! -f "${target}/.git" ]]; then
  echo "Not a Git checkout: ${target}" >&2
  exit 2
fi

actual_commit="$(git -C "${target}" rev-parse HEAD)"
if [[ "${actual_commit}" != "${EXPECTED_COMMIT}" ]]; then
  echo "Voxblox commit mismatch." >&2
  echo "  expected: ${EXPECTED_COMMIT}" >&2
  echo "  actual:   ${actual_commit}" >&2
  exit 1
fi

if [[ -n "$(git -C "${target}" status --porcelain)" &&
      "${WARPVOX_ALLOW_DIRTY_VOXBLOX:-0}" != "1" ]]; then
  echo "Target checkout is dirty; refusing to overwrite it." >&2
  echo "Set WARPVOX_ALLOW_DIRTY_VOXBLOX=1 only after reviewing its changes." >&2
  exit 1
fi

cp -a "${OVERLAY_DIR}/." "${target}/"
echo "Applied WarpVox Voxblox overlay to ${target}"
